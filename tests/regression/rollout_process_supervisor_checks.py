"""Real tiny CPU children test watchdog/owned-tree cleanup; no torch/CUDA."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from utils.rollout_process_supervisor import _parse_linux_stat, supervise_worker


CHILD = r'''
import json, os, pathlib, subprocess, sys, threading, time
out=pathlib.Path(os.environ['DIFFSHEG_SUPERVISOR_DIR'])
nonce=os.environ['DIFFSHEG_SUPERVISOR_NONCE']; pid=os.getpid()
mode=sys.argv[1]; cases=json.loads(sys.argv[2]); seq=0
def put(name,value):
    temp=out/(name+'.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(value,f);f.flush()
    # Windows scanners can briefly deny rename despite the watchdog's
    # DELETE-sharing read handle. Retry only this same file I/O for <=100ms;
    # case execution, deadlines and worker launch are never retried/extended.
    rename_deadline=time.monotonic()+.1
    while True:
        try:os.replace(temp,out/name);break
        except PermissionError:
            if os.name!='nt' or time.monotonic()>=rename_deadline:raise
            time.sleep(.005)
def beat(case=None, allocated=0, gradient=0, stage='running'):
    global seq
    seq+=1
    value={'schema_version':1,'nonce':nonce,'pid':pid,'seq':seq,'case_id':case or cases[0],
           'stage':stage,'monotonic_seconds':time.monotonic(),'cuda_allocated_bytes':allocated,
           'cuda_reserved_bytes':allocated,'cpu_gradient_storage_bytes':gradient,'optimizer_updates':0}
    put('heartbeat.json',value)
def finish():
    put('worker_finish.json',{'schema_version':1,'nonce':nonce,'pid':pid,
        'status':'WORKER_COMPLETE_REQUIRES_REVIEW','case_ids':cases,'optimizer_updates':0,
        'training_authorized':False,'heartbeat_seq':seq})
if mode=='missing':
    time.sleep(8)
elif mode=='malformed':
    put('heartbeat.json',{'bad':1});time.sleep(8)
elif mode=='stale':
    beat();time.sleep(8)
elif mode=='replay':
    beat();time.sleep(.12)
    value=json.loads((out/'heartbeat.json').read_text());value['stage']='mutated_same_seq';put('heartbeat.json',value)
    time.sleep(8)
elif mode=='cuda_cap':
    beat(allocated=2**31);time.sleep(8)
elif mode=='gradient_cap':
    beat(gradient=2048);time.sleep(8)
elif mode=='rss_cap':
    beat();buffer=bytearray(80*2**20)
    while True:beat();time.sleep(.03)
elif mode in ('hang_tree','exit_tree','escape_tree'):
    childcode='import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN) if os.name!="nt" else None; time.sleep(30)'
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    child=subprocess.Popen([sys.executable,'-c',childcode],creationflags=flags,
                           start_new_session=(mode=='escape_tree' and os.name!='nt'))
    (out/'grandchild.pid').write_text(str(child.pid))
    beat()
    if mode=='exit_tree':
        time.sleep(.12);beat();finish()
    else:
        while True:beat();time.sleep(.03)
elif mode=='nonzero':
    beat();time.sleep(.08);sys.exit(7)
elif mode=='no_finish':
    beat();time.sleep(.08)
elif mode=='wrong_finish':
    beat();time.sleep(.08);finish()
    value=json.loads((out/'worker_finish.json').read_text());value['heartbeat_seq']+=1;put('worker_finish.json',value)
elif mode=='case_reorder':
    beat(cases[-1]);time.sleep(8)
elif mode=='active_hang':
    while True:beat();time.sleep(.03)
elif mode=='thread_block':
    beat()
    def refresh():
        while True:beat();time.sleep(.05)
    threading.Thread(target=refresh,daemon=True).start()
    time.sleep(8)
elif mode=='wrong_pid':
    pid=1;beat();time.sleep(8)
elif mode=='updates':
    beat()
    value=json.loads((out/'heartbeat.json').read_text());value['optimizer_updates']=1;put('heartbeat.json',value)
    time.sleep(8)
elif mode=='locked_rename':
    beat()
    held=(out/'heartbeat.json').open('rb')
    beat()  # must fail after the fixed 100ms I/O allowance, never loop forever.
    time.sleep(8)
else:
    for case in cases:
        beat(case);time.sleep(.12);beat(case)
    finish()
'''


def is_running(pid):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        text = Path('/proc', str(pid), 'stat').read_text()
    except FileNotFoundError:
        return False
    return _parse_linux_stat(text, os.sysconf('SC_PAGE_SIZE'))['state'] != 'Z'


class SupervisorChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name) / 'worker'
        self.output.mkdir()
        self.budget = {'wall_time_seconds': 3., 'case_wall_time_seconds': 2.,
                       'host_rss_bytes': 256 << 20, 'cuda_allocated_bytes': 1 << 30,
                       'cpu_gradient_storage_bytes': 1024, 'case_ids': ['case_a'],
                       'startup_grace_seconds': .6, 'heartbeat_timeout_seconds': .5,
                       'poll_seconds': .02, 'terminate_grace_seconds': .15, 'kill_wait_seconds': .5}

    def tearDown(self):
        self.temp.cleanup()

    def run_child(self, mode, **overrides):
        budget = {**self.budget, **overrides}
        result = supervise_worker([sys.executable, '-c', CHILD, mode, json.dumps(budget['case_ids'])], self.output, budget)
        self.assertEqual(result['automatic_retries'], 0)
        self.assertFalse(result['budget_extension'])
        self.assertTrue(result['cleanup_verified'], result)
        if 'pid' in result:
            self.assertFalse(is_running(result['pid']), result)
        saved = json.loads((self.output / 'supervisor_receipt.json').read_text())
        self.assertEqual(saved, result)
        return result

    def assert_stopped(self, result, reason=None):
        self.assertFalse(result['completed'])
        self.assertEqual(result['status'], 'STOP_INCOMPLETE')
        self.assertIsNotNone(result['stop_reason'])
        if reason:
            self.assertEqual(result['stop_reason'], reason)

    def test_normal_two_ordered_cases_finish_and_cleanup_are_verified(self):
        result = self.run_child('normal', case_ids=['case_a', 'case_b'])
        self.assertTrue(result['completed'], result)
        self.assertEqual(result['status'], 'WORKER_COMPLETE_REQUIRES_REVIEW')
        self.assertEqual(result['exit_code'], 0)
        self.assertIsNone(result['stop_reason'])
        self.assertEqual([item['case_id'] for item in result['case_timings']], ['case_a', 'case_b'])
        self.assertGreater(result['process_tree_peak_rss_bytes'], 0)
        self.assertTrue(result['finish_sha256'])

    def test_missing_startup_heartbeat_stops(self):
        self.assert_stopped(self.run_child('missing'), 'HEARTBEAT_STARTUP_MISSING')

    def test_malformed_heartbeat_stops(self):
        result = self.run_child('malformed')
        self.assert_stopped(result)
        self.assertIn('Heartbeat schema', result.get('error', ''))

    def test_stale_heartbeat_stops_even_when_child_is_alive(self):
        self.assert_stopped(self.run_child('stale'), 'HEARTBEAT_STALE')

    def test_same_sequence_mutation_does_not_extend_heartbeat(self):
        result = self.run_child('replay')
        self.assert_stopped(result)
        self.assertIn('sequence replay or mutation', result.get('error', ''))

    def test_reported_cuda_and_gradient_caps_stop_without_cuda_import(self):
        self.assert_stopped(self.run_child('cuda_cap'), 'REPORTED_CUDA_ALLOCATED_CAP')
        # A separate fresh output prevents overwriting the first stopped receipt.
        self.output = Path(self.temp.name) / 'second'; self.output.mkdir()
        self.assert_stopped(self.run_child('gradient_cap'), 'REPORTED_CPU_GRADIENT_CAP')

    def test_parent_observes_actual_child_rss_independently(self):
        result = self.run_child('rss_cap', host_rss_bytes=32 << 20)
        self.assert_stopped(result, 'PROCESS_TREE_RSS_CAP')
        self.assertGreater(result['process_tree_peak_rss_bytes'], 32 << 20)

    def test_case_deadline_kills_hung_child_and_grandchild_with_live_heartbeat(self):
        result = self.run_child('hang_tree', case_wall_time_seconds=.8)
        self.assert_stopped(result, 'CASE_WALL_DEADLINE')
        self.assertFalse(is_running(int((self.output / 'grandchild.pid').read_text())))
        self.assertLess(result['elapsed_seconds'], 2.3)

    def test_exited_leader_cannot_leave_a_running_grandchild_and_pass(self):
        result = self.run_child('exit_tree')
        self.assert_stopped(result, 'PROCESS_TREE_NOT_EXITED_WITH_WORKER')
        self.assertFalse(is_running(int((self.output / 'grandchild.pid').read_text())))

    @unittest.skipIf(os.name == 'nt', 'Linux escaped-session descendant tracking')
    def test_observed_descendant_new_session_is_still_cleaned(self):
        result = self.run_child('escape_tree', case_wall_time_seconds=.8)
        self.assert_stopped(result, 'CASE_WALL_DEADLINE')
        self.assertFalse(is_running(int((self.output / 'grandchild.pid').read_text())))

    def test_aggregate_start_includes_time_before_worker_launch(self):
        result = self.run_child('active_hang', wall_time_seconds=1., aggregate_started_monotonic=time.monotonic() - .55)
        self.assertNotEqual(result['stop_reason'], 'WORKER_EXIT_NONZERO', (self.output / 'worker.log').read_text())
        self.assert_stopped(result, 'AGGREGATE_WALL_DEADLINE')
        self.assertLess(result['elapsed_seconds'], 2.)

    def test_live_heartbeat_thread_cannot_extend_blocked_main_deadline(self):
        result = self.run_child('thread_block', case_wall_time_seconds=.8)
        self.assert_stopped(result, 'CASE_WALL_DEADLINE')
        self.assertGreater(result['heartbeat_seq'], 2)

    def test_heartbeat_identity_and_update_contract_cannot_be_forged(self):
        result = self.run_child('wrong_pid')
        self.assert_stopped(result, 'SUPERVISOR_ERROR_ValueError')
        self.assertIn('observed live owned process', result.get('error', ''))
        self.output = Path(self.temp.name) / 'second'; self.output.mkdir()
        result = self.run_child('updates')
        self.assert_stopped(result, 'SUPERVISOR_ERROR_ValueError')
        self.assertIn('update contract', result.get('error', ''))

    @unittest.skipUnless(os.name == 'nt', 'Windows destination handle blocks atomic rename')
    def test_permanently_blocked_atomic_rename_exits_and_cleans_without_budget_extension(self):
        result = self.run_child('locked_rename')
        self.assert_stopped(result, 'WORKER_EXIT_NONZERO')
        self.assertIn('PermissionError', (self.output / 'worker.log').read_text())
        self.assertLess(result['elapsed_seconds'], 2.)

    def test_nonzero_exit_and_missing_finish_never_pass(self):
        result = self.run_child('nonzero')
        self.assert_stopped(result, 'WORKER_EXIT_NONZERO'); self.assertEqual(result['exit_code'], 7)
        self.output = Path(self.temp.name) / 'second'; self.output.mkdir()
        self.assert_stopped(self.run_child('no_finish'), 'WORKER_FINISH_MISSING')

    def test_finish_must_bind_last_heartbeat_and_case_order(self):
        result = self.run_child('wrong_finish')
        self.assert_stopped(result)
        self.assertIn('finish identity', result.get('error', ''))
        self.output = Path(self.temp.name) / 'second'; self.output.mkdir()
        result = self.run_child('case_reorder', case_ids=['case_a', 'case_b'])
        self.assert_stopped(result)
        self.assertIn('First heartbeat', result.get('error', ''))

    def test_existing_receipt_and_oversized_or_unknown_budget_reject_before_spawn(self):
        (self.output / 'worker.log').write_text('preserved')
        with self.assertRaises(FileExistsError):
            supervise_worker([sys.executable, '-c', 'raise Exception()'], self.output, self.budget)
        self.assertEqual((self.output / 'worker.log').read_text(), 'preserved')
        for extra in ({'wall_time_seconds': 3601}, {'case_wall_time_seconds': 1801},
                      {'host_rss_bytes': 33 << 30}, {'retry': 1}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                supervise_worker([sys.executable], Path(self.temp.name) / 'new', {**self.budget, **extra})

    def test_linux_stat_parsing_handles_parentheses_in_comm_and_rss_units(self):
        fields = ['S', '42', '123', '123'] + ['0'] * 15 + ['999', '100000', '7']
        node = _parse_linux_stat('123 (a strange) name) ' + ' '.join(fields), 4096)
        self.assertEqual(node, {'pid': 123, 'state': 'S', 'ppid': 42, 'pgrp': 123, 'start_ticks': 999, 'rss_bytes': 28672})


if __name__ == '__main__':
    unittest.main()
