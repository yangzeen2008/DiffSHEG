"""CPU-only source and worker refusal controls; never launch native work."""
from pathlib import Path
import builtins
import contextlib
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from unittest import mock
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from assets import development_sampling_full_cpu_worker_v2 as worker
def source():return dict(path=worker.SOURCE,bytes=8,sha256='a'*64)
def env():return dict(DIFFSHEG_FULL_FIXTURE_ONLY='1',CUDA_VISIBLE_DEVICES='',
 DIFFSHEG_FULL_WORKER_SOURCE_JSON=json.dumps(source()),DIFFSHEG_OWNER_OUTPUT_DIR=str(ROOT/worker.NAMESPACE))
class WorkerChecks(unittest.TestCase):
 def test_default_describe_blocks_heavy_imports_and_file_reads(self):
  original=builtins.__import__
  def guarded(name,*args,**kwargs):
   if name.split('.')[0] in ('torch','numpy','psutil','ctypes','subprocess','models'):raise AssertionError('Heavy import')
   return original(name,*args,**kwargs)
  output=io.StringIO()
  with mock.patch.object(builtins,'__import__',side_effect=guarded),mock.patch.object(Path,'read_bytes',side_effect=AssertionError('File read')),contextlib.redirect_stdout(output):
   self.assertEqual(worker.main(['--describe']),0)
  row=json.loads(output.getvalue());self.assertEqual((row['model_calls'],row['native_calls'],row['process_launches']),(0,0,0));self.assertFalse(row['actual_authority'])
 def test_unknown_or_conflicting_cli_arguments_never_enter_cpu_worker(self):
  for args in (['--execute'],['--cpu-worker','--describe'],['--cpu-worker','x'],['--cpu-child','--cpu-worker']):
   with mock.patch.object(worker,'run_cpu',side_effect=AssertionError('Entry')) as run:
    self.assertEqual(worker.main(args),2);run.assert_not_called()
 def test_missing_false_or_wrong_fixture_flags_reject_before_native_and_source(self):
  for flag in ('','0','true','false'):
   value=env();value['DIFFSHEG_FULL_FIXTURE_ONLY']=flag
   with mock.patch.object(worker,'verify_source',side_effect=AssertionError('Source')) as read:
    with self.assertRaises(worker.WorkerError):worker.run_cpu('worker',value)
    read.assert_not_called()
 def test_exposed_cuda_or_nonstring_environment_rejected(self):
  for bad in ('0','all','-1',None,True):
   value=env();value['CUDA_VISIBLE_DEVICES']=bad
   with self.assertRaises(worker.WorkerError):worker.fixture_scope(value)
 def test_source_path_bytes_sha_and_closed_fields_rejected(self):
  for key,bad in (('path','../assets/x.py'),('path','assets/other.py'),('bytes',True),('bytes',0),('bytes',65537),('sha256','f'*63),('sha256','F'*64)):
   row=source();row[key]=bad;value=env();value['DIFFSHEG_FULL_WORKER_SOURCE_JSON']=json.dumps(row)
   with self.subTest(key=key,bad=bad),self.assertRaises(worker.WorkerError):worker.fixture_scope(value)
  row=source();row['extra']=True;value=env();value['DIFFSHEG_FULL_WORKER_SOURCE_JSON']=json.dumps(row)
  with self.assertRaises(worker.WorkerError):worker.fixture_scope(value)
 def test_strict_json_duplicate_nonfinite_and_oversize_reject(self):
  for raw in ('{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}', 'x'*16385, '',None):
   with self.subTest(raw=repr(raw)[:32]),self.assertRaises(worker.WorkerError):worker.strict_json(raw)
 def test_dedicated_namespace_no_arbitrary_or_old_proof_output(self):
  for rel in ('logs/e183_final_outcome_admission_20261011/current_gpu_proofs','logs/e185_full_sampling_executor_preparation_20261011','../escape'):
   value=env();value['DIFFSHEG_OWNER_OUTPUT_DIR']=str(ROOT/rel)
   with self.assertRaises(worker.WorkerError):worker.fixture_scope(value)
 def test_exact_cpu_child_command_has_no_shell_or_task_arguments(self):
  self.assertEqual(worker.child_command(sys.executable),[sys.executable,'-I','-S','-B',str(ROOT/worker.SOURCE),'--cpu-child'])
 def test_framework_data_and_network_imports_are_refused(self):
  original=builtins.__import__
  try:
   worker.block_framework_imports()
   for name in ('torch','numpy','models','datasets','pynvml','nvidia','paramiko','requests'):
    with self.subTest(name=name),self.assertRaises(worker.WorkerError):builtins.__import__(name)
  finally:builtins.__import__=original
 def test_exclusive_cpu_metadata_preserves_original_and_binding(self):
  with tempfile.TemporaryDirectory(prefix='e187-worker-control-') as temp:
   root=Path(temp).absolute();output=root/worker.NAMESPACE;output.mkdir(parents=True)
   with mock.patch.object(worker,'ROOT',root):
    value=dict(fixture_only=True,model_calls=0);worker.publish_json(output,'worker_resources.json',value)
    path=output/'worker_resources.json';before=path.read_bytes()
    with self.assertRaises(FileExistsError):worker.publish_json(output,'worker_resources.json',dict(fixture_only=False))
    self.assertEqual(path.read_bytes(),before);self.assertEqual(json.loads(before),value)
    with self.assertRaises(worker.WorkerError):worker.publish_json(output,'../escape.json',value)
 def test_nonfinite_cpu_metadata_cannot_publish(self):
  with tempfile.TemporaryDirectory(prefix='e187-worker-control-') as temp:
   root=Path(temp).absolute();output=root/worker.NAMESPACE;output.mkdir(parents=True)
   with mock.patch.object(worker,'ROOT',root),self.assertRaises(ValueError):worker.publish_json(output,'worker_resources.json',dict(value=float('nan')))
   self.assertEqual(list(output.iterdir()),[])
 def test_stale_source_bytes_reject_and_no_source_replacement(self):
  row=dict(path=worker.SOURCE,bytes=(ROOT/worker.SOURCE).stat().st_size,sha256='0'*64)
  with self.assertRaises(worker.WorkerError):worker.verify_source(row)
 def test_inherited_venv_and_python_environment_rejected_before_native(self):
  for key in ('__PYVENV_LAUNCHER__','VIRTUAL_ENV','PYTHONPATH','PYTHONHOME','PYTHONSTARTUP'):
   value=env();value[key]='unbound'
   with self.subTest(key=key),self.assertRaises(worker.WorkerError):worker.fixture_scope(value)
if __name__=='__main__':unittest.main(verbosity=2)
