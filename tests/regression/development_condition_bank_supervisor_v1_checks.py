"""Real, tiny CPU process fixtures for the bounded condition-bank supervisor."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import development_condition_bank_supervisor_v1 as sup
import psutil


class SupervisorChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='e175_owned_cpu_fixture_')
        self.directory=Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()
    def run_worker(self,script,**kwargs):
        output=self.directory/'new_output'
        result=sup.supervise([sys.executable,'-B','-c',script],output,**kwargs)
        self.assertEqual(json.loads((output/'supervisor_receipt.json').read_text(encoding='utf-8')),result)
        self.assertEqual(result['automatic_retries'],0)
        self.assertLessEqual(result['launch_count'],1)
        self.assertTrue(result['cleanup_verified'],result)
        self.assertEqual(result['remaining_running'],[])
        self.assertEqual(result['remaining_zombie'],[])
        self.assertEqual(result['native_owned_members_after_cleanup'],0)
        for item in result['raw_log_bindings']:
            raw=(output/item['path']).read_bytes()
            self.assertEqual(len(raw),item['bytes'])
            self.assertEqual(hashlib.sha256(raw).hexdigest(),item['sha256'])
        self.assertFalse(result['supervisor_reads_bank_arrays'])
        self.assertFalse(result['supervisor_invoked_model_or_cuda_api'])
        return result,output
    def test_success_is_source_bound_and_same_inclusive_clock(self):
        script="import os,time; print(os.environ['DIFFSHEG_CPU_STARTED_MONOTONIC'],flush=True); print(os.environ['DIFFSHEG_CPU_OWNER_NONCE'],flush=True); print(os.environ['CUDA_VISIBLE_DEVICES']=='',flush=True); time.sleep(.08)"
        result,output=self.run_worker(script,wall_seconds=3)
        self.assertTrue(result['status'].startswith('PASS_'))
        self.assertTrue(result['completed'])
        self.assertFalse(result['budget_exceeded'])
        lines=(output/'worker_stdout.log').read_text().splitlines()
        self.assertEqual(float(lines[0]),result['aggregate_started_monotonic'])
        self.assertEqual(lines[1],result['nonce'])
        self.assertEqual(lines[2],'True')
        self.assertGreater(result['process_tree_peak_rss_bytes'],0)
        self.assertEqual(result['worker_returncode'],0)
        self.assertEqual(result['launch_count'],1)
        self.assertEqual(sum(path.stat().st_size for path in output.rglob('*') if path.is_file()),result['encoded_total_bytes_with_receipt'])
        self.assertLessEqual(result['terminal_receipt_encoded_bytes'],sup.RECEIPT_RESERVE_BYTES)
        self.assertEqual(len(result['source_bindings']),2)
        for item in result['source_bindings']:
            raw=(ROOT/item['path']).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),item['sha256'])
    def test_blocked_child_wall_stop_without_cooperation(self):
        started=time.monotonic()
        result,_=self.run_worker('import time; time.sleep(20)',wall_seconds=.35)
        self.assertFalse(result['completed'])
        self.assertTrue(result['budget_exceeded'])
        self.assertIn('WALL_CAP',result['stop_reason'])
        self.assertLess(time.monotonic()-started,4)
    def test_real_rss_allocation_stop(self):
        result,output=self.run_worker("import time; x=bytearray(64<<20); print('allocated',flush=True); time.sleep(20)",wall_seconds=3,rss_bytes=32<<20)
        self.assertEqual(result['stop_reason'],'OWNED_PROCESS_TREE_RSS_CAP')
        self.assertFalse(result['completed'])
        self.assertGreater(result['process_tree_peak_rss_bytes'],32<<20)
        self.assertIn('allocated',(output/'worker_stdout.log').read_text())
    def test_nonzero_worker_is_not_resource_success(self):
        result,_=self.run_worker('import time,sys;time.sleep(.08);sys.exit(7)',wall_seconds=3)
        self.assertFalse(result['completed'])
        self.assertEqual(result['worker_returncode'],7)
        self.assertEqual(result['stop_reason'],'WORKER_NONZERO_EXIT')
    def test_real_descendant_owned_and_stopped(self):
        script="import subprocess,sys,time; c=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']); print(c.pid,flush=True); time.sleep(20)"
        result,output=self.run_worker(script,wall_seconds=.7)
        descendant=int((output/'worker_stdout.log').read_text().splitlines()[0])
        self.assertIn(descendant,{row['pid'] for row in result['owned_identities']})
        self.assertIsNone(sup._current(next(row for row in result['owned_identities'] if row['pid']==descendant)))
        self.assertFalse(result['completed'])
    def test_nonowned_process_survives_owned_stop(self):
        unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        identity=sup._identity(psutil.Process(unrelated.pid))
        try:
            result,_=self.run_worker('import time;time.sleep(20)',wall_seconds=.35)
            self.assertNotIn(unrelated.pid,{row['pid'] for row in result['owned_identities']})
            self.assertIsNotNone(sup._current(identity))
            self.assertIsNone(unrelated.poll())
        finally:
            sup._signal_identity(identity,'kill')
            unrelated.wait(timeout=3)
    def test_reused_pid_creation_time_is_never_signalled(self):
        process=mock.Mock(pid=987654)
        process.create_time.return_value=22.
        with mock.patch.object(sup.psutil,'Process',return_value=process):
            self.assertFalse(sup._signal_identity({'pid':987654,'create_time':11.},'kill'))
        process.kill.assert_not_called()
    def test_matching_identity_rechecked_before_signal(self):
        process=mock.Mock(pid=987654)
        process.create_time.side_effect=[11.,12.]
        process.is_running.return_value=True
        process.status.return_value=psutil.STATUS_RUNNING
        with mock.patch.object(sup.psutil,'Process',return_value=process):
            with self.assertRaises(sup.SupervisionError):
                sup._signal_identity({'pid':987654,'create_time':11.},'terminate')
        process.terminate.assert_not_called()
    def test_export_cap_includes_actual_worker_artifacts_and_proof(self):
        target=self.directory/'new_output'/'large.bin'
        script="from pathlib import Path; import time; Path(%r).write_bytes(b'x'*(128<<10));time.sleep(20)"%str(target)
        result,output=self.run_worker(script,wall_seconds=3,export_bytes=96<<10)
        self.assertFalse(result['completed'])
        self.assertTrue(result['budget_exceeded'])
        self.assertIn('EXPORT_CAP',result['stop_reason'])
        self.assertEqual(target.stat().st_size,128<<10)
        self.assertTrue((output/'supervisor_receipt.json').is_file())
    def test_preexisting_artifact_is_preserved_and_no_launch(self):
        output=self.directory/'old';output.mkdir();path=output/'old.txt';path.write_bytes(b'original')
        with mock.patch.object(sup.subprocess,'Popen') as launch:
            with self.assertRaises(sup.SupervisionError):
                sup.supervise([sys.executable,'-c','pass'],output)
        launch.assert_not_called()
        self.assertEqual(path.read_bytes(),b'original')
    def test_empty_parent_created_out_is_admitted(self):
        (self.directory/'new_output').mkdir()
        result,_=self.run_worker('import time;time.sleep(.08)',wall_seconds=3)
        self.assertTrue(result['completed'])
    def test_cli_default_never_dispatches(self):
        source=ROOT/'assets/development_condition_bank_supervisor_v1.py'
        result=subprocess.run([sys.executable,'-B',str(source)],capture_output=True,text=True,timeout=3)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['worker_launches'],0)
    def test_invalid_caps_fail_before_dispatch(self):
        for kwargs in [dict(wall_seconds=61),dict(wall_seconds=True),dict(wall_seconds=float('nan')),
                       dict(rss_bytes=True),dict(rss_bytes=(1<<30)+1),dict(export_bytes=(32<<20)+1)]:
            with mock.patch.object(sup.subprocess,'Popen') as launch:
                with self.assertRaises(sup.SupervisionError):
                    sup.supervise([sys.executable,'-c','pass'],self.directory/'invalid',**kwargs)
            launch.assert_not_called()
    def test_receipt_encoding_exact_self_size(self):
        item={'status':'PASS_TEST','completed':True,'unicode':'帧'}
        raw=sup._encoded_receipt(item,100)
        self.assertEqual(item['terminal_receipt_encoded_bytes'],len(raw))
        self.assertEqual(item['encoded_total_bytes_with_receipt'],100+len(raw))
        self.assertEqual(json.loads(raw),item)
    def test_late_staging_fsync_cannot_leave_pass_canonical(self):
        original=sup.os.fsync
        delayed=[False]
        def slow_once(fd):
            original(fd)
            if not delayed[0]:
                delayed[0]=True
                time.sleep(.7)
        with mock.patch.object(sup.os,'fsync',side_effect=slow_once):
            result,output=self.run_worker('import time;time.sleep(.08)',wall_seconds=.6)
        self.assertFalse(result['completed'])
        self.assertEqual(result['stop_reason'],'TERMINAL_STAGE_WRITE_WALL_OR_EXPORT_CAP')
        self.assertTrue(result['budget_exceeded'])
        self.assertFalse(json.loads((output/'supervisor_receipt.json').read_text())['completed'])
        self.assertTrue(list(output.glob('*.pending')))
    def test_late_pending_cleanup_revokes_fresh_pass_and_retains_history(self):
        original=Path.unlink
        delayed=[False]
        def slow_once(path,*args,**kwargs):
            original(path,*args,**kwargs)
            if path.name.endswith('.pending') and not delayed[0]:
                delayed[0]=True
                time.sleep(.7)
        with mock.patch.object(Path,'unlink',slow_once):
            result,output=self.run_worker('import time;time.sleep(.08)',wall_seconds=.6)
        self.assertFalse(result['completed'])
        self.assertEqual(result['stop_reason'],'FINAL_TERMINAL_PUBLICATION_WALL_OR_EXPORT_CAP')
        self.assertFalse(json.loads((output/'supervisor_receipt.json').read_text())['completed'])
        historical=list(output.glob('*.rejected.json'))
        self.assertEqual(len(historical),1)
        self.assertTrue(json.loads(historical[0].read_text())['completed'])
        self.assertFalse(result['historical_terminal_receipt_admitted'])
    def test_no_framework_import_or_shell_dispatch_in_source(self):
        source=(ROOT/'assets/development_condition_bank_supervisor_v1.py').read_text(encoding='utf-8')
        tree=ast.parse(source)
        imports=[node.names[0].name for node in ast.walk(tree) if isinstance(node,ast.Import)]
        self.assertFalse(any(name in ('torch','numpy','lmdb') for name in imports))
        self.assertIn('shell=False',source)
        self.assertNotIn('taskkill',source)


if __name__=='__main__':
    unittest.main(verbosity=2)
