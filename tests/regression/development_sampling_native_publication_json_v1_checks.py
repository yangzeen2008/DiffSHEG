"""Five pure publication controls; no native worker or archived attempt rerun."""
import builtins
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2]
DRIVER=ROOT/'logs/e187_direct_runtime_cpu_stop_20261011/run_cpu_native_rehearsal_v2.py'
spec=importlib.util.spec_from_file_location('e187_publication_driver_v2_controls',DRIVER)
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


def fixture():
 host='a'*64;boot='00000000-0000-0000-0000-000000000001'
 names=('identity_before','frequency_before','counter_before_validation',
        'frequency_after','identity_after','counter_after_validation')
 values=((host,boot),1000,1099,1000,(host,boot),1100)
 capture=dict(supervisor=dict(clock_descriptor=dict(host_id=host,boot_id=boot),
  native_clock_receipts=[dict(status='NATIVE_SAMPLE_VALIDATED',calls=[
   dict(api=name,status='RETURNED',value=value) for name,value in zip(names,values)])]),
  metrics=dict(field_calls=1,cpu_only=True,create_time=10.0,actual_authority=False),
  source_bindings=[dict(path='private/source.py',bytes=3,sha256='b'*64)])
 return capture,json.loads(json.dumps(capture,allow_nan=False))


class PublicationChecks(unittest.TestCase):
 def test_native_identity_tuples_match_json_lists_without_authority(self):
  capture,durable=fixture();review=driver.validate_serialized_capture(durable,capture)
  self.assertIs(review['serialized_capture_matches'],True)
  for field in ('actual_authority','execution_ready','arrays_decoded'):self.assertIs(review[field],False)
  self.assertEqual((review['native_calls'],review['process_launches']),(0,0))
  self.assertIs(type(capture['supervisor']['native_clock_receipts'][0]['calls'][0]['value']),tuple)
  changed=copy.deepcopy(durable);changed['supervisor']['native_clock_receipts'][0]['calls'][0]['value'][0]='f'*64
  with self.assertRaises(driver.PublicationJSONError):driver.validate_serialized_capture(changed,capture)

 def test_int_float_and_bool_are_not_interchangeable(self):
  for field,replacement in (('field_calls',True),('field_calls',1.0),('cpu_only',1),('create_time',10),('actual_authority',0)):
   capture,durable=fixture();durable['metrics'][field]=replacement
   with self.assertRaisesRegex(driver.PublicationJSONError,'differs'):driver.validate_serialized_capture(durable,capture)
  capture,durable=fixture();capture['metrics']['zero']=0.0;durable['metrics']['zero']=-0.0
  with self.assertRaises(driver.PublicationJSONError):driver.validate_serialized_capture(durable,capture)

 def test_tuple_scope_and_all_non_json_values_are_rejected(self):
  for invalid in ((1,2),b'bytes',{1,2},float('nan'),float('inf'),1<<128):
   capture,durable=fixture();capture['metrics']['extra']=invalid
   with self.assertRaises(driver.PublicationJSONError):driver.validate_serialized_capture(durable,capture)
  for target in ('durable','wrong_api','wrong_domain','wrong_index'):
   capture,durable=fixture();calls=capture['supervisor']['native_clock_receipts'][0]['calls']
   if target=='durable':durable['supervisor']['native_clock_receipts'][0]['calls'][0]['value']=tuple(calls[0]['value'])
   elif target=='wrong_api':calls[0]['api']='counter_before_validation'
   elif target=='wrong_domain':capture['supervisor']['clock_descriptor']['host_id']='f'*64
   else:calls[1]['value']=calls[0]['value']
   with self.assertRaises(driver.PublicationJSONError):driver.validate_serialized_capture(durable,capture)
  capture,durable=fixture();capture['metrics'][1]='non-string key'
  with self.assertRaises(driver.PublicationJSONError):driver.validate_serialized_capture(durable,capture)

 def test_default_describe_and_invalid_cli_do_not_read_or_dispatch(self):
  original=builtins.__import__
  def guarded(name,*args,**kwargs):
   if name.split('.')[0] in ('torch','numpy','psutil','ctypes','subprocess','models','datasets'):
    raise AssertionError('Forbidden import '+name)
   return original(name,*args,**kwargs)
  output=io.StringIO()
  with contextlib.ExitStack() as stack:
   stack.enter_context(mock.patch.object(builtins,'__import__',side_effect=guarded));stack.enter_context(mock.patch.object(Path,'open',side_effect=AssertionError('File read')))
   stack.enter_context(mock.patch.object(Path,'read_bytes',side_effect=AssertionError('File read')));stack.enter_context(mock.patch.object(driver,'_run_once',side_effect=AssertionError('Dispatch')))
   stack.enter_context(contextlib.redirect_stdout(output))
   self.assertEqual(driver.main([]),0);self.assertEqual(driver.main(['--describe']),0);self.assertEqual(driver.main(['--cpu-native']),2)
  values=[json.loads(line) for line in output.getvalue().splitlines()]
  self.assertEqual(len(values),2)
  for value in values:
   self.assertIs(value['future_driver_exercised'],False)
   self.assertEqual((value['native_calls'],value['process_launches'],value['model_calls']),(0,0,0))

 def test_original_consumed_marker_rejects_explicit_entry_and_is_preserved(self):
  with tempfile.TemporaryDirectory() as directory:
   marker=Path(directory)/'cpu_native_consumed_v1.json';payload=b'original consumed fact\n';marker.write_bytes(payload)
   with contextlib.ExitStack() as stack:
    stack.enter_context(mock.patch.object(driver,'OUT',Path(directory)));stack.enter_context(mock.patch.object(driver,'load',side_effect=AssertionError('Original marker must reject before metadata load')))
    stack.enter_context(mock.patch.object(driver,'publish',side_effect=AssertionError('No new marker or receipt')))
    with self.assertRaisesRegex(FileExistsError,'no retry'):driver.main(['--cpu-native-once'])
   self.assertEqual(marker.read_bytes(),payload)


if __name__=='__main__':unittest.main(verbosity=2)
