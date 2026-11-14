"""Seven CPU controls for E206 failure evidence; no real Torch or Win32 calls."""
import ctypes
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

with mock.patch('ctypes.WinDLL',side_effect=AssertionError('Initial imports cannot invoke native APIs')):
    from assets import development_sampling_windows_debug_import_v2 as native
    from assets import development_sampling_torch_import_cpu_worker_v2 as worker
    from assets import probe_development_sampling_torch_import_cpu_v2 as driver

NONCE = '12345678-1234-1234-1234-123456789abc'


class TorchImportCPUFailureChecks(unittest.TestCase):
    def make_runtime(self):
        runtime = native.DebugRuntime.__new__(native.DebugRuntime)
        runtime.c = ctypes
        runtime.types = native._types(ctypes)
        runtime.pi = SimpleNamespace(process=11, thread=12, pid=5)
        runtime.launch_observation = dict(native_create_time_100ns=100)
        runtime.pending = None
        runtime.job = 90
        runtime.closed = False
        runtime._thread = lambda: None
        runtime._stamp = lambda: dict(qpc_tick=1, qpc_frequency_hz=10000000)
        runtime.errors = []; runtime.error_objects = []; runtime.primary = None
        runtime.last_job_commit_observation = None
        runtime.job_commit_observation_attempts = 0
        runtime.job_commit_query_attempts = 0
        runtime.job_commit_failure = None
        runtime.k = SimpleNamespace(WaitForSingleObject=object(), QueryInformationJobObject=object())
        return runtime

    def test_initial_describe_and_layout_have_no_native_entry(self):
        with mock.patch('ctypes.WinDLL', side_effect=AssertionError('No native execution')):
            self.assertEqual(native.describe_layout()['DEBUG_EVENT'], 176)
            self.assertEqual(native.describe_layout()['sizes']['EXTENDED'], 144)
            self.assertEqual(worker.describe()['torch_import_attempts'], 0)
            with mock.patch.object(driver, 'publish', side_effect=AssertionError('No describe writes')):
                with mock.patch.object(driver.sys, 'argv', ['probe','--describe']):
                    self.assertEqual(driver.main(), 0)
        self.assertEqual(driver.CAPS['kernel_job_commit_bytes'], 1<<30)
        self.assertEqual(driver.CAPS['cleanup_seconds'], 2)

    def test_pi_timeout_then_signal_uses_same_remaining_horizon(self):
        runtime = self.make_runtime(); waits = iter([258,0]); captured = []
        def birth(handle,pid,calls):
            calls.append(dict(api='FAKE_BIRTH_EXIT', pid=pid, exit_code=2))
            return 100,2
        runtime._birth_exit = birth
        def call(fn,args,api,arguments,calls):
            captured.append(arguments['timeout_ms'])
            result = next(waits)
            calls.append(dict(api=api,return_value=result,last_error=0))
            return result,0
        runtime._call = call
        facts = dict(shared_deadline_seconds=1.0)
        with mock.patch.object(native.time,'perf_counter',return_value=0):
            result = runtime._observe_pi_exit_until(1.0,facts)
        self.assertEqual(result['exit_code'],2)
        self.assertEqual(len(captured),2)
        self.assertTrue(all(0<=ms<=20 for ms in captured))
        self.assertEqual([x['return_value'] for x in result['calls'] if x['api']=='WaitForSingleObject'],[258,0])
        self.assertEqual(facts['shared_deadline_seconds'],1)

    def test_pi_wait_failure_retains_original_call_before_raise(self):
        runtime = self.make_runtime()
        runtime._birth_exit = lambda handle,pid,calls:(100,2)
        def call(fn,args,api,arguments,calls):
            calls.append(dict(api=api,return_value=0xffffffff,last_error=6))
            return 0xffffffff,6
        runtime._call = call
        facts = dict(shared_deadline_seconds=1.0)
        with mock.patch.object(native.time,'perf_counter',return_value=0):
            with self.assertRaises(OSError) as caught:
                runtime._observe_pi_exit_until(1.0,facts)
        self.assertEqual(caught.exception.winerror,6)
        calls = facts['pi_process_exit']['calls']
        self.assertEqual(calls[-1]['return_value'],0xffffffff)
        self.assertEqual(calls[-1]['last_error'],6)

    def test_commit_query_keeps_peak_separate_from_unknown_current(self):
        runtime = self.make_runtime()
        def call(fn,args,api,arguments,calls):
            self.assertEqual(arguments['information_class'],9)
            information = ctypes.cast(args[2],ctypes.POINTER(runtime.types['EXTENDED'])).contents
            information.basic.flags = 0x2200
            information.job_memory = 1<<30
            information.peak_job_memory = 123456
            information.peak_process_memory = 120000
            if args[4] is not None:
                ctypes.cast(args[4],ctypes.POINTER(ctypes.c_uint32)).contents.value = 144
            calls.append(dict(api=api,return_value=1,last_error=0))
            return 1,0
        runtime._call = call
        result = runtime.commit()
        self.assertEqual(result['peak_job_commit_bytes'],123456)
        self.assertIsNone(result['current_job_commit_bytes'])
        self.assertEqual(result['kernel_limit_bytes'],1<<30)

    def run_failed_worker(self, directory, encode_failure=False):
        def fake_import(name):
            self.assertEqual(name,'torch')
            raise MemoryError('CPU fixture import failure')
        flags = SimpleNamespace(isolated=1,no_site=1,dont_write_bytecode=1,utf8_mode=1)
        with mock.patch.object(worker,'_ATTEMPTED',False), \
             mock.patch.object(worker.sys,'flags',flags), \
             mock.patch.object(worker.sys,'path',[p for p in worker.sys.path
                if p.lower().replace('/', '\\')!=str(worker.FRAMEWORK_PATH).lower().replace('/', '\\')]), \
             mock.patch.dict(worker.os.environ,{'CUDA_VISIBLE_DEVICES':''}), \
             mock.patch.object(worker.sys,'addaudithook',lambda hook:None), \
             mock.patch.object(worker.importlib,'import_module',side_effect=fake_import) as importer:
            if encode_failure:
                with mock.patch.object(worker,'_build_receipt',side_effect=MemoryError('CPU fixture encode failure')):
                    result = worker.run(str(directory),NONCE)
            else:
                result = worker.run(str(directory),NONCE)
        self.assertEqual(importer.call_count,1)
        return result

    def test_import_memory_error_persists_done_and_bounded_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);result=self.run_failed_worker(directory)
            saved=json.loads((directory/worker.DONE_NAME).read_text('ascii'))
            self.assertEqual(result['status'],'FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT')
            self.assertEqual(saved['primary_failure']['type'],'MemoryError')
            self.assertFalse(saved['import_call_returned'])
            self.assertEqual(saved['nonce'],NONCE)
            self.assertTrue(saved['log']['binding'])
            self.assertEqual(saved['log']['binding']['sha256'],driver.binding(directory/worker.EVENT_NAME)['sha256'])
            frames=saved['primary_failure']['traceback']
            self.assertTrue(frames)
            self.assertLessEqual(len(frames),8)
            self.assertTrue(all(set(row)=={'filename','function','lineno'} for row in frames))
            self.assertLessEqual(sum(p.stat().st_size for p in directory.iterdir()),256<<10)

    def test_receipt_encoding_oom_preserves_import_first_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);result=self.run_failed_worker(directory,True)
            saved=json.loads((directory/worker.DONE_NAME).read_text('ascii'))
            self.assertTrue(saved['status'].startswith('FAIL_CPU_'))
            self.assertEqual(saved['primary_failure']['type'],'MemoryError')
            self.assertEqual(saved['primary_failure']['message'],'CPU fixture import failure')
            self.assertTrue(saved['minimal_failure_terminal'])
            self.assertTrue(saved['secondary_failures'])
            self.assertIn('CPU fixture encode failure',json.dumps(saved['secondary_failures']))
            journal=(directory/worker.FAILURE_NAME).read_text('ascii')
            self.assertIn('RECEIPT_ENCODE',journal)
            self.assertEqual(result['status'],saved['status'])
            self.assertLessEqual(sum(p.stat().st_size for p in directory.iterdir()),256<<10)
            factories=[lambda:worker._Events(directory,NONCE),
                lambda:worker._FailureJournal(directory,NONCE,5)]
            for factory in factories:
                original=OSError('CPU fixture fstat failure')
                secondary=OSError('CPU fixture close failure')
                stream=mock.Mock()
                stream.fileno.return_value=17
                stream.close.side_effect=secondary
                with mock.patch.object(worker.Path,'open',return_value=stream), \
                     mock.patch.object(worker.os,'fstat',side_effect=original):
                    with self.assertRaises(OSError) as caught:
                        factory()
                self.assertIs(caught.exception,original)
                stream.close.assert_called_once_with()
                partial=original.worker_constructor_cleanup
                self.assertTrue(partial['close_attempted'])
                self.assertFalse(partial['close_returned'])
                self.assertEqual(partial['secondary_failure']['message'],'CPU fixture close failure')

    def test_failed_worker_and_physical_cleanup_cannot_be_import_pass(self):
        launch=dict(root_pid=5,native_create_time_100ns=100,creation_flags=1037,command=['python.exe'])
        terminal=dict(pid=5,native_create_time_100ns=100,exit_code=2,signaled=True,
            status='COMPLETE_PID_BIRTH_EXIT_AND_SIGNALED')
        cleanup=dict(errors=[],job_empty=True,all_owned_handles_closed=True,deadline_observed=True,pi_process_exit=terminal)
        create=dict(pid=5,native_create_time_100ns=100,status='COMPLETE_NATIVE_CREATE_SNAPSHOT',
            in_original_job=True,commandline_observation=dict(status='OBSERVED_CURRENT_INTERNAL_COMMANDLINE'),executable='python.exe')
        exited=dict(pid=5,native_create_time_100ns=100,status='COMPLETE_NATIVE_EXIT_SNAPSHOT',exit_code=2,native_exit_code=2)
        receipt=dict(errors=[],closed=True,pending_event=None,launch=launch,process_creations=[create],
            process_exits=[exited],owned_query_close_receipts=[{}],rss_owned_close_attempts=0,
            rss_owned_closes_verified=0,event_count=1,events=[dict(continue_attempts=1,continued=True)])
        saved=dict(worker_pid=5,nonce=NONCE,status='FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT')
        result=driver.verify_terminal(launch,cleanup,receipt,saved,NONCE,{5})
        self.assertTrue(result['complete_native_debug_and_owned_cleanup'])
        self.assertFalse(result['import_passed'])
        with self.assertRaisesRegex(ValueError,'original native PID'):
            driver.verify_terminal(launch,cleanup,receipt,dict(saved,worker_pid=6),NONCE,{5})


if __name__=='__main__':
    unittest.main()
