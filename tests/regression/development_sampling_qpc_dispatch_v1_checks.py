"""Fake administrative failures prove that only created handles are contained."""
import importlib.util
import inspect
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'logs/e182_production_qpc_integration_20261011/dispatcher_fixture_cases_v1'
HERE.mkdir(exist_ok=False)


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT/rel)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


dispatch = load('dispatch_controls', 'assets/development_sampling_qpc_dispatch_v1.py')
clock_module = dispatch.qpc.clock_module(root=ROOT)


class Clock:
    def __init__(self): self.tick = 700000000; self.fail = False; self.output = None; self.overrun_after_receipt = False
    def sample(self):
        if self.fail: raise KeyboardInterrupt('simulated native interruption')
        self.tick += 1000
        if self.overrun_after_receipt and (self.output/'dispatch_receipt.json').exists(): self.tick = 1350000001
        return dict(backend=dispatch.qpc.BACKEND, host_id='a'*64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10000000, tick=self.tick)


class SelfProcess:
    pid = os.getpid()
    def create_time(self): return 100.5
    def username(self): return 'fixture-user'
    def exe(self): return 'C:/fixture/python.exe'


class Helpers:
    class psutil:
        @staticmethod
        def Process(pid):
            assert pid == os.getpid(); return SelfProcess()
    @staticmethod
    def _identity(process): return dict(pid=process.pid, create_time=process.create_time())


class Child:
    pid = 12345
    def __init__(self, *, clock, on_launch=None):
        self.code = None; self.killed = False
        if on_launch is not None: on_launch(clock)
    def poll(self): return self.code
    def kill(self): self.killed = True; self.code = 137


class Job:
    def __init__(self, *, attach_fails=False): self.attach_fails = attach_fails; self.stopped = False; self.closed = False
    def attach_and_resume(self, process):
        if self.attach_fails: raise OSError('simulated AssignProcessToJobObject failure')
        process.code = 0
    def hard_stop(self): self.stopped = True
    def close(self): self.closed = True


class Owned:
    def __init__(self, *, birth_fails=False, cleanup_raises=False): self.birth_fails = birth_fails; self.cleanup_raises = cleanup_raises
    def _capture_original_popen(self, process, ledger, helpers, sample_reader, descriptor):
        if self.birth_fails: raise OSError('simulated birth observation failure')
        ledger[process.pid] = dict(pid=process.pid, create_time=101.5, exe='C:/fixture/python.exe',
            ppid=os.getpid(), first_observed_sample=sample_reader(), ownership='OWNED_POPEN_HANDLE')
    def collect_native_members_qpc(self, job, ledger, username, helpers, sample_reader, clock_descriptor):
        return [], [], 16 << 20, 0
    def cleanup_qpc(self, process, job, ledger, username, helpers, *, descriptor, stop_sample, sample_reader, sleep):
        if self.cleanup_raises: raise KeyboardInterrupt('simulated cleanup helper interruption')
        if process is not None and process.poll() is None: process.kill()
        if job is not None: job.hard_stop(); job.close()
        try: end = sample_reader()
        except BaseException: end = None
        cleanup = None if stop_sample is None else clock_module.make_cleanup_descriptor(descriptor, stop_sample)
        return dict(cleanup_verified=end is not None and stop_sample is not None,
            remaining_running=[], remaining_zombie=[], native_owned_members_after_cleanup=0,
            cleanup_errors=[], cleanup_descriptor=cleanup, cleanup_end_sample=end,
            cleanup_elapsed_ticks=None if end is None or stop_sample is None else end['tick']-stop_sample['tick'],
            original_popen_cleanup=dict(entered=process is not None, returned=True, verified=True, errors=[]),
            clock_failure=None if end is not None else 'MISSING_NATIVE_SAMPLE')


class DispatchChecks(unittest.TestCase):
    def run_case(self, *, attach_fails=False, birth_fails=False, cleanup_raises=False,
            launch_clock_fails=False, job_clock_fails=False, publication_overrun=False, phase='metadata'):
        clock = Clock(); output = HERE/self._testMethodName; clock.output = output
        clock.overrun_after_receipt = publication_overrun
        holder = {}
        def job_factory():
            holder['job'] = Job(attach_fails=attach_fails)
            if job_clock_fails: clock.fail = True
            return holder['job']
        def factory(command, **options):
            self.assertFalse(options['shell']); self.assertEqual(options['creationflags'] & 4, 4)
            self.assertNotIn('DIFFSHEG_OWNER_STARTED_MONOTONIC', options['env'])
            self.assertIn('DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON', options['env'])
            holder['child'] = Child(clock=clock, on_launch=(lambda clock: setattr(clock, 'fail', True)) if launch_clock_fails else None)
            return holder['child']
        result = dispatch.guarded_command(['C:/fixture/python.exe', '-B', 'fixture.py'], output,
            phase=phase, fixture_only=True, sample_reader=clock.sample, clock_module=clock_module,
            helpers=Helpers(), owned=Owned(birth_fails=birth_fails, cleanup_raises=cleanup_raises),
            job_factory=job_factory, process_factory=factory, sleep=lambda seconds: None)
        return result, holder

    def test_default_import_and_describe_perform_no_io(self):
        raw = (ROOT/'assets/development_sampling_qpc_dispatch_v1.py').read_bytes()
        namespace = dict(__file__=str(ROOT/'assets/development_sampling_qpc_dispatch_v1.py'), __name__='fresh')
        def refuse(*args, **kwargs): raise AssertionError('default I/O')
        with patch('builtins.open', refuse), patch.object(Path, 'open', refuse), patch('subprocess.Popen', refuse):
            exec(compile(raw, namespace['__file__'], 'exec'), namespace)
            self.assertFalse(namespace['describe']()['execution_ready'])

    def test_successful_fixture_outer_does_not_admit_producer(self):
        result, holder = self.run_case()
        self.assertEqual(result['status'], 'PASS_ADMINISTRATIVE_GUARD_ONLY')
        self.assertFalse(result['gpu_evidence_admitted']); self.assertFalse(result['native_execution_admitted'])
        self.assertTrue(holder['job'].closed); self.assertTrue(result['terminal_postpublication_seal_required'])

    def test_suspended_attach_failure_kills_original_handle(self):
        result, holder = self.run_case(attach_fails=True)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_GUARD')
        self.assertTrue(holder['child'].killed); self.assertTrue(holder['job'].stopped and holder['job'].closed)

    def test_birth_observation_failure_still_kills_original_handle(self):
        result, holder = self.run_case(birth_fails=True)
        self.assertEqual(result['owned_member_observations'], [])
        self.assertTrue(holder['child'].killed and holder['job'].closed)

    def test_launch_returned_then_clock_failed_keeps_owned_handle(self):
        result, holder = self.run_case(launch_clock_fails=True)
        self.assertTrue(holder['child'].killed and holder['job'].closed)
        self.assertTrue(result['clock_failure']); self.assertIsNone(result['execution_stop_sample'])
        self.assertEqual(result['errors'][0]['failure_type'], 'KeyboardInterrupt')

    def test_created_job_returned_then_clock_failed_still_closes_job(self):
        result, holder = self.run_case(job_clock_fails=True)
        self.assertNotIn('child', holder)
        self.assertTrue(holder['job'].stopped and holder['job'].closed)
        self.assertIsNone(result['execution_stop_sample'])

    def test_interrupted_cleanup_helper_enters_emergency_containment(self):
        result, holder = self.run_case(attach_fails=True, cleanup_raises=True)
        self.assertTrue(holder['child'].killed and holder['job'].closed)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_GUARD')

    def test_publication_overrun_is_final_seal_failure(self):
        result, _ = self.run_case(publication_overrun=True)
        self.assertEqual(result['status'], 'FAIL_ADMINISTRATIVE_GUARD')
        value = json.loads((HERE/self._testMethodName/'dispatch_postpublication_seal.json').read_bytes())
        self.assertEqual(value['status'], 'FAIL_ADMINISTRATIVE_GUARD')
        self.assertTrue(value['final_seal_write_excluded'])

    def test_cold_admin_retains_original_900_cap(self):
        result, _ = self.run_case(phase='cold200')
        self.assertEqual(result['descriptor']['wall_seconds'], 900)
        self.assertEqual(result['resource_caps']['export_bytes'], 32 << 20)

    def test_consumed_namespace_not_reused(self):
        output = HERE/self._testMethodName; output.mkdir()
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], output, fixture_only=True)

    def test_injected_callbacks_cannot_run_as_production(self):
        with self.assertRaises(ValueError):
            dispatch.guarded_command(['C:/fixture/python.exe'], HERE/self._testMethodName, sample_reader=lambda: None)

    def test_source_path_escape_is_refused_before_open(self):
        with patch.object(Path, 'open', side_effect=AssertionError('unconfined read')):
            with self.assertRaises(ValueError): dispatch._verify_source(dict(path='../secret.py', bytes=1, sha256='0'*64))

    def test_cluster_helper_signatures_are_compatible(self):
        owned = load('current_owned_api', 'assets/probe_development_sampling_owned_stop_v5.py')
        signature = inspect.signature(owned.cleanup_qpc)
        self.assertIn('descriptor', signature.parameters); self.assertIn('sample_reader', signature.parameters)
        self.assertIn('clock_descriptor', inspect.signature(owned.collect_native_members_qpc).parameters)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DispatchChecks))
    print(json.dumps(dict(status='PASS_QPC_DISPATCH_CPU_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        native_qpc_calls=0, native_jobs=0, actual_model_calls=0, gpu_queries=0), sort_keys=True))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__': raise SystemExit(main())
