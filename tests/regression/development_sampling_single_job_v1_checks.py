"""CPU synthetic complete schedule and failure preservation controls."""
from pathlib import Path
import copy
import sys
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from assets import development_sampling_runtime_v1 as rt
from assets import run_development_sampling_job_v1 as job

class Clock:
    def __init__(self):self.value=1.
    def __call__(self):return self.value
    def advance(self,seconds):self.value+=seconds

class Journal:
    fixture_only=True
    def __init__(self):self.window_count=0;self.chain_count=0;self.started=[];self.saved=[];self.jsons={}
    def json(self,name,value):
        if name in self.jsons:raise RuntimeError('Duplicate fixture JSON')
        self.jsons[name]=copy.deepcopy(value)
    def begin_window(self,meta):self.started.append(copy.deepcopy(meta));return len(self.started)
    def complete_window(self,number,array,meta,seconds,calls):self.window_count+=1;self.saved.append(array.copy());return dict(number=number)
    def complete_chain(self,row,records):self.chain_count+=1

def setup(backend_type=rt.FixtureBackend,monitor_type=rt.FixtureMonitor):
    c=Clock();m=monitor_type(clock=c);b=backend_type(m,clock=c);j=Journal();return c,m,b,j

class JobChecks(unittest.TestCase):
    def test_reference_complete_synthetic6600_33windows_2chains(self):
        c,m,b,j=setup();result=job.run_fixture_job('reference',b,m,j,clock=c)
        self.assertEqual((m.field_calls,j.window_count,j.chain_count),(6600,33,2))
        self.assertEqual(result['normalized_outputs']['step_50'].shape,(2,4,16,34,192))
        self.assertEqual(result['model_calls'],0);self.assertFalse(result['scientific_completion']);self.assertEqual(b.close_count,1)
    def test_timing_both_orders_exact8500_51windows_3chains(self):
        reference=rt.fixture_reference()
        for order in ([50,25],[25,50]):
            c,m,b,j=setup();result=job.run_fixture_job('timing',b,m,j,clock=c,reference=reference,seed=144123,repetition=0,measured_order=order)
            self.assertEqual((m.field_calls,j.window_count,j.chain_count),(8500,51,3))
            self.assertEqual(b.samples[:17],[50]*17);self.assertEqual(j.jsons['untimed50_identity_gate.json']['field_calls'],3400)
            self.assertTrue(result['timing']['measured50_bitwise_accepted']);self.assertEqual(result['actual_gpu_launches'],0)
    def test_full50_mismatch_never_starts25_even_with25_first_order(self):
        reference=rt.fixture_reference();reference['seed144123'][0,15,33,191]+=1
        c,m,b,j=setup();result=job.run_fixture_job('timing',b,m,j,clock=c,reference=reference,seed=144123,repetition=0,measured_order=[25,50])
        self.assertEqual(m.field_calls,3400);self.assertNotIn(25,b.samples);self.assertIn('Full50 reference gate failed',result['primary_failure']['message'])
    def test_gate_mismatch_and_backend_close_error_keep_gate_primary(self):
        class BadClose(rt.FixtureBackend):
            def close(self):super().close();raise OSError('secondary cleanup failed')
        reference=rt.fixture_reference();reference['seed144123'][0,0,0,0]+=1
        c,m,b,j=setup(BadClose);result=job.run_fixture_job('timing',b,m,j,clock=c,reference=reference,seed=144123,repetition=0,measured_order=[25,50])
        self.assertIn('Full50 reference gate failed',result['primary_failure']['message'])
        self.assertTrue(any('secondary cleanup failed' in f['message'] for f in result['secondary_failures']));self.assertNotIn(25,b.samples)
    def test_stop_and_cleanup_postcheck_error_keep_first_stop(self):
        class Stop(rt.FixtureMonitor):
            def check(self,stage=None):
                if stage=='backend_cleanup_complete':raise RuntimeError('secondary postcheck failed')
                if self.field_calls>=401:raise RuntimeError('first owned STOP')
                return super().check(stage)
        c,m,b,j=setup(monitor_type=Stop);result=job.run_fixture_job('reference',b,m,j,clock=c)
        self.assertIn('first owned STOP',result['primary_failure']['message'])
        self.assertTrue(any('secondary postcheck failed' in f['message'] for f in result['secondary_failures']))
        self.assertEqual(j.window_count,2);self.assertEqual(len(j.started),3);self.assertEqual(result['failed_window_completion'],'UNKNOWN')
    def test_nonfixture_injection_rejected_before_scheduler_or_model(self):
        c,m,b,j=setup();b.fixture_only=False
        with self.assertRaises(job.JobError):job.run_fixture_job('reference',b,m,j,clock=c)
        self.assertEqual(m.field_calls,0);self.assertEqual(j.window_count,0)
    def test_default_and_execute_refuse_before_path_reads(self):
        with mock.patch.object(Path,'read_bytes',side_effect=AssertionError('No path reads')),mock.patch.object(Path,'read_text',side_effect=AssertionError('No path reads')):
            self.assertEqual(job.main(['--execute','--request','missing.json']),2)
            self.assertEqual(job.main(['--execute','--describe']),2)
        self.assertNotIn('torch',sys.modules)
    def test_array_only_or_fixture_reference_never_admitted(self):
        for value in ({},dict(fixture_only=True),dict(fixture_only=False,status='WORKER_COMPLETE_REQUIRES_REVIEW')):
            with self.assertRaises(job.JobError):job.validate_reference_terminal(value)
    def test_structural_reference_success_still_has_no_file_authority(self):
        value=dict(fixture_only=False,status='PASS_INDEPENDENT_FULL_REFERENCE_FINAL_OUTCOME',actual_field_calls=6600,completed_windows=33,completed_chains=2,
            state_unchanged=True,model_hash_before=rt.EXPECTED_ENCODER,model_hash_after=rt.EXPECTED_ENCODER,parent_cleanup_verified=True,
            native_owned_members_after_cleanup=0,optimizer_updates=0,independent=True)
        self.assertFalse(job.validate_reference_terminal(value)['actual_admission'])
        for key,bad in [('actual_field_calls',6601),('completed_windows',32),('parent_cleanup_verified',False),('native_owned_members_after_cleanup',True)]:
            edited=copy.deepcopy(value);edited[key]=bad
            with self.subTest(key=key),self.assertRaises(job.JobError):job.validate_reference_terminal(edited)

if __name__=='__main__':unittest.main(verbosity=2)
