"""E176 synthetic-only scheduler controls; no bank, model or GPU read."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from assets import development_sampling_runtime_v1 as rt


class Clock:
    def __init__(self):self.value=1.
    def __call__(self):return self.value
    def advance(self,seconds):self.value+=seconds


class Journal:
    """In-memory synthetic sink; never represents durable real publication."""
    def __init__(self,clock=None):
        self.clock=clock;self.window_count=0;self.chain_count=0
        self.events=[];self.jsons={};self.begin_count=0
    def json(self,name,value):
        if name in self.jsons:raise RuntimeError('Duplicate fixture JSON')
        self.jsons[name]=copy.deepcopy(value);self.events.append(('json',name))
    def begin_window(self,meta):
        self.begin_count+=1;self.events.append(('begin',copy.deepcopy(meta)))
        return self.begin_count
    def complete_window(self,number,array,meta,seconds,calls):
        self.window_count+=1
        item=dict(number=number,meta=copy.deepcopy(meta),seconds=seconds,calls=calls,
                  sha256=hashlib.sha256(array.tobytes()).hexdigest())
        self.events.append(('window',item))
        if self.clock:self.clock.advance(.004)
        return item
    def complete_chain(self,row,records):
        self.chain_count+=1;self.events.append(('chain',copy.deepcopy(row)))
        if self.clock:self.clock.advance(.008)


def plan():return copy.deepcopy(dict(spec=rt.SPEC,resource_caps=rt.CAPS,mode_counts=rt.MODE_COUNTS))


def parent_receipt():
    return dict(status='PASS_CPU_FIXTURE_PARENT',completed=True,cleanup_verified=True,
        worker_returncode=0,automatic_retries=0,launch_count=1,budget_extension=False,
        budget_exceeded=False,stop_reason=None,remaining_running=[],remaining_zombie=[],
        cleanup_errors=[],native_owned_members_after_cleanup=0,nonce='synthetic-owned-nonce',
        owner=dict(pid=101,create_time=11.),worker_pid=102,worker_create_time=12.,
        owned_identities=[dict(pid=102,create_time=12.)])


class RuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.reference=rt.fixture_reference()
    def setup_job(self,backend_type=rt.FixtureBackend,**monitor_kwargs):
        clock=Clock();monitor=rt.FixtureMonitor(clock=clock,**monitor_kwargs)
        backend=backend_type(monitor,clock=clock);journal=Journal(clock)
        return clock,monitor,backend,journal
    def reference_job(self,backend_type=rt.FixtureBackend,**monitor_kwargs):
        c,m,b,j=self.setup_job(backend_type,**monitor_kwargs)
        return rt.run_reference(b,m,j,clock=c),c,m,b,j
    def timing_job(self,order=(50,25),seed=144123,backend_type=rt.FixtureBackend,reference=None):
        c,m,b,j=self.setup_job(backend_type)
        result=rt.run_timing(self.reference if reference is None else reference,b,m,j,
            seed=seed,repetition=0,measured_order=order,clock=c)
        return result,c,m,b,j
    def rejected(self,backend_type=rt.FixtureBackend,*,timing=False,reference=None,order=(50,25),**kwargs):
        c,m,b,j=self.setup_job(backend_type,**kwargs)
        with self.assertRaises((rt.IncompleteRun,RuntimeError)):
            if timing:rt.run_timing(self.reference if reference is None else reference,b,m,j,
                        seed=144123,repetition=0,measured_order=order,clock=c)
            else:rt.run_reference(b,m,j,clock=c)
        self.assertEqual(b.close_count,1)
        return c,m,b,j

    def test_default_fresh_import_and_main_are_stdlib_only(self):
        script="import runpy,sys,json; runpy.run_path('assets/development_sampling_runtime_v1.py',run_name='__main__'); print(json.dumps([x for x in sys.modules if x.split('.')[0] in ('numpy','torch','lmdb','models','datasets')]))"
        result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,text=True,check=True)
        lines=result.stdout.splitlines();status=json.loads(lines[0])
        self.assertEqual(json.loads(lines[1]),[])
        self.assertEqual(status['worker_launches'],0);self.assertFalse(status['bank_loaded'])
        self.assertFalse(status['real_execution_ready']);self.assertEqual(status['model_calls'],0)
    def test_fixed_metadata_accepts_only_adapter_subset(self):
        value=plan();value['outer']='Root-bound elsewhere'
        self.assertIs(rt.validate_metadata(value),value)
    def test_metadata_gt_history_and_calls_tampering_fail(self):
        cases=[('spec','gt_prefix',True),('spec','batch_size',2),('spec','visible_frames',180),
               ('resource_caps','field_calls',10001),('mode_counts','timing',dict(field_calls=8501))]
        for outer,key,value in cases:
            with self.subTest(key=key):
                p=plan();p[outer][key]=value
                with self.assertRaises(rt.IncompleteRun):rt.validate_metadata(p)
    def test_metadata_nan_and_bool_for_integer_fail(self):
        for value in (float('nan'),True):
            p=plan();p['resource_caps']['field_calls']=value
            with self.assertRaises(rt.IncompleteRun):rt.validate_metadata(p)
    def test_factory_lambda_true_cannot_open_real_target(self):
        p=plan();p['execution_ready']=True;p['input_bank']=rt.E175_BANK
        callback=mock.Mock(return_value=True)
        with mock.patch.object(Path,'read_bytes',side_effect=AssertionError('No file read admitted')):
            with self.assertRaisesRegex(rt.IncompleteRun,'NOT_IMPLEMENTED'):
                rt.build_backend(p,object(),object(),admission_validator=callback)
        callback.assert_not_called()
    def test_factory_missing_callback_and_notready_fail(self):
        for callback in (None,lambda *a,**k:True):
            with self.assertRaises(rt.IncompleteRun):rt.build_backend(plan(),None,None,admission_validator=callback)
    def test_factory_fresh_process_does_not_import_legacy_or_numpy(self):
        script="from assets import development_sampling_runtime_v1 as r; import sys,json; p=dict(spec=r.SPEC,resource_caps=r.CAPS,mode_counts=r.MODE_COUNTS,execution_ready=True); caught=False\ntry:r.build_backend(p,None,None,admission_validator=lambda *a,**k:True)\nexcept r.IncompleteRun:caught=True\nprint(json.dumps(dict(caught=caught,loaded=[x for x in sys.modules if x.startswith(('numpy','torch','assets.run_e9_'))])))"
        result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout),dict(caught=True,loaded=[]))
    def test_reference_full_counts_and_both_seed_bitwise(self):
        result,c,m,b,j=self.reference_job()
        self.assertEqual((m.field_calls,j.window_count,j.chain_count),(6600,33,2))
        self.assertEqual(result['normalized_outputs']['step_50'].shape,rt.REFERENCE_SHAPE)
        for si,seed in enumerate(rt.SEEDS):
            np.testing.assert_array_equal(result['normalized_outputs']['step_50'][si],self.reference['seed%d'%seed])
        self.assertEqual(b.close_count,1);self.assertTrue(result['backend_cleanup_finished'])
        self.assertFalse(result['parent_cleanup_verified']);self.assertFalse(result['scientific_completion'])
        self.assertEqual(result['optimizer_updates'],0);self.assertEqual(result['model_hash_before'],result['model_hash_after'])
    def test_reference_rng_and_own_history_cold_each_chain(self):
        result,c,m,b,j=self.reference_job()
        self.assertEqual(b.seeds,[144123]+[s+wi for s in rt.SEEDS for wi in range(16)])
        self.assertIsNone(b.preparations[0]['prefix'])
        for si,seed in enumerate(rt.SEEDS):
            start=1+si*16;self.assertIsNone(b.preparations[start]['prefix'])
            for wi in range(1,16):
                np.testing.assert_array_equal(b.preparations[start+wi]['prefix'],result['normalized_outputs']['step_50'][si,:,wi-1,10:30])
        self.assertEqual(rt.SPEC['committed_frames'],30+15*10)
        self.assertEqual(rt.SPEC['visible_frames'],34+15*10)
        self.assertFalse(rt.SPEC['gt_prefix'])
    def test_timing_AB_gate_and_counts(self):
        result,c,m,b,j=self.timing_job()
        self.assertEqual((m.field_calls,j.window_count,j.chain_count),(8500,51,3))
        self.assertEqual(b.samples,[50]*34+[25]*17)
        self.assertEqual(j.jsons['untimed50_identity_gate.json']['field_calls'],3400)
        self.assertTrue(j.jsons['measured50_reference_gate.json']['bitwise_all_four_sources_all16windows'])
        self.assertEqual(j.jsons['measured50_reference_gate.json']['field_calls'],6800)
        self.assertTrue(result['timing']['measured50_bitwise_accepted'])
    def test_timing_BA_gate50_still_first_and_measured50_rechecked(self):
        result,c,m,b,j=self.timing_job((25,50),244123)
        self.assertEqual(b.samples,[50]*17+[25]*17+[50]*17)
        self.assertEqual(j.jsons['untimed50_identity_gate.json']['field_calls'],3400)
        self.assertEqual(j.jsons['measured50_reference_gate.json']['field_calls'],8500)
        self.assertEqual(result['timing']['measured_order'],[25,50])
        np.testing.assert_array_equal(result['normalized_outputs']['step_50'],self.reference['seed244123'])
    def test_measured_warmups_immediately_precede_cold_chains(self):
        result,c,m,b,j=self.timing_job((25,50))
        events=[value['meta'] for kind,value in j.events if kind=='window']
        self.assertEqual([events[x]['kind'] for x in (0,17,34)],['identity_gate_warmup','measured_warmup','measured_warmup'])
        for x in (0,1,17,18,34,35):self.assertIsNone(b.preparations[x]['prefix'])
        self.assertEqual(b.seeds,[144123]+[144123+wi for wi in range(16)]+[144123]+[144123+wi for wi in range(16)]+[144123]+[144123+wi for wi in range(16)])
        self.assertEqual([row['steps'] for row in result['timing']['warmups']],[50,25,50])
    def test_timing_excludes_prepare_d2h_durable_and_warmups(self):
        class SlowAdapter(rt.FixtureBackend):
            def prepare(self,*args):self.clock.advance(.03);return super().prepare(*args)
            def to_numpy(self,value):self.clock.advance(.05);return value
        result,c,m,b,j=self.timing_job(backend_type=SlowAdapter)
        for row in result['timing']['repetitions']:
            self.assertAlmostEqual(row['sampling_seconds'],.032,12)
        self.assertGreater(c()-m.started,4.)
        self.assertEqual(sum(row['timed'] for row in result['timing']['repetitions']),2)
        self.assertTrue(all(not row['timed'] for row in result['timing']['warmups']))
    def test_last_source_last_window_one_ulp_gate_fails_before25(self):
        reference={key:value.copy() for key,value in self.reference.items()}
        reference['seed144123'][3,15,33,191]=np.nextafter(reference['seed144123'][3,15,33,191],np.float32(np.inf))
        c,m,b,j=self.rejected(timing=True,reference=reference)
        self.assertEqual(m.field_calls,3400);self.assertNotIn(25,b.samples)
        self.assertFalse(j.jsons['untimed50_identity_gate.json']['bitwise_all_four_sources_all16windows'])
    def test_both_reference_seed_slots_are_required(self):
        bad=dict(self.reference);bad.pop('seed244123')
        c,m,b,j=self.rejected(timing=True,reference=bad)
        self.assertEqual(m.field_calls,0)
    def test_reference_dtype_shape_nonfinite_rejected_without_forwards(self):
        for changed in (self.reference['seed244123'].astype(np.float64),np.zeros((4,15,34,192),np.float32),np.full(rt.CHAIN_SHAPE,np.nan,np.float32)):
            bad=dict(self.reference);bad['seed244123']=changed
            c,m,b,j=self.rejected(timing=True,reference=bad)
            self.assertEqual(m.field_calls,0)
    def test_measured50_AB_last_window_diff_rejects_before25(self):
        class Diverges(rt.FixtureBackend):
            def sample(self,steps,prepared):
                value=super().sample(steps,prepared)
                if len(self.samples)==34:value[3,33,191]=np.nextafter(value[3,33,191],np.float32(np.inf))
                return value
        c,m,b,j=self.rejected(Diverges,timing=True)
        self.assertEqual(m.field_calls,6800);self.assertNotIn(25,b.samples)
        self.assertEqual(j.jsons['measured50_reference_gate.json']['status'],'MEASURED50_REJECTED')
    def test_measured50_BA_last_window_diff_rejects_terminal(self):
        class Diverges(rt.FixtureBackend):
            def sample(self,steps,prepared):
                value=super().sample(steps,prepared)
                if len(self.samples)==51:value[3,33,191]=np.nextafter(value[3,33,191],np.float32(np.inf))
                return value
        c,m,b,j=self.rejected(Diverges,timing=True,order=(25,50))
        self.assertEqual(m.field_calls,8500)
        self.assertEqual(j.jsons['measured50_reference_gate.json']['status'],'MEASURED50_REJECTED')
    def test_sampling_exception_closes_once_and_does_not_retry(self):
        class Throws(rt.FixtureBackend):
            def sample(self,*args):self.samples.append(args[0]);raise RuntimeError('Synthetic fail')
        c,m,b,j=self.rejected(Throws)
        self.assertEqual(len(b.samples),1);self.assertEqual(m.field_calls,0);self.assertEqual(j.window_count,0)
    def test_observed_under_count_rejects_window(self):
        class Under(rt.FixtureBackend):
            def sample(self,*args):
                value=super().sample(*args);self.monitor.field_calls-=1;return value
        c,m,b,j=self.rejected(Under)
        self.assertEqual(m.field_calls,199);self.assertEqual(j.window_count,0)
    def test_observed_over_count_rejects_window(self):
        class Over(rt.FixtureBackend):
            def sample(self,*args):
                value=super().sample(*args);self.monitor.before_forward();return value
        c,m,b,j=self.rejected(Over)
        self.assertEqual(m.field_calls,201);self.assertEqual(j.window_count,0)
    def test_bad_shape_dtype_and_nonfinite_outputs_reject(self):
        transformations=[lambda x:x[:3],lambda x:x.astype(np.float64),lambda x:np.full(x.shape,np.inf,np.float32)]
        for transform in transformations:
            class Bad(rt.FixtureBackend):
                def sample(self,*args):return transform(super().sample(*args))
            c,m,b,j=self.rejected(Bad)
            self.assertEqual(j.window_count,0)
    def test_history_prefix_bitwise_change_rejects(self):
        class Bad(rt.FixtureBackend):
            def sample(self,*args):
                value=super().sample(*args)
                if args[1] is not None:value[0,0,0]=np.nextafter(value[0,0,0],np.float32(np.inf))
                return value
        c,m,b,j=self.rejected(Bad)
        self.assertEqual(m.field_calls,600);self.assertEqual(j.window_count,2)
    def test_model_state_mutation_fails_after_full_reference(self):
        class Changed(rt.FixtureBackend):
            def sample(self,*args):
                value=super().sample(*args)
                if len(self.samples)==33:self._state='modified-buffer'
                return value
        c,m,b,j=self.rejected(Changed)
        self.assertEqual(m.field_calls,6600)
    def test_gradient_and_update_state_reject_immediately(self):
        for key,value in (('updates',1),('gradients',True)):
            class Changed(rt.FixtureBackend):
                def __init__(self,*a,**k):super().__init__(*a,**k);setattr(self,key,value)
            c,m,b,j=self.rejected(Changed)
            self.assertEqual(m.field_calls,0)
    def test_nonfixture_wrong_e9_fingerprint_rejected_before_forwards(self):
        class WrongReal(rt.FixtureBackend):fixture_only=False
        c,m,b,j=self.rejected(WrongReal)
        self.assertEqual(m.field_calls,0)
    def test_stop_before_next_forward_no_retry(self):
        c,m,b,j=self.setup_job();m.stop_reader=lambda:m.field_calls>=37
        with self.assertRaises(rt.IncompleteRun):rt.run_reference(b,m,j,clock=c)
        self.assertEqual(m.field_calls,37);self.assertEqual(b.close_count,1);self.assertEqual(j.window_count,0)
    def test_inclusive_deadline_covers_durable_and_cleanup(self):
        for late in ('save','close'):
            c,m,b,j=self.setup_job()
            if late=='save':
                original=j.complete_window
                def save(*args):
                    value=original(*args);c.advance(901);return value
                j.complete_window=save
            else:
                original=b.close
                def close():original();c.advance(901)
                b.close=close
            with self.assertRaises(rt.IncompleteRun):rt.run_reference(b,m,j,clock=c)
            self.assertEqual(b.close_count,1)
    def test_zero_duration_rejects(self):
        class NoDuration(rt.FixtureBackend):
            def sample(self,*args):
                before=self.clock.value;value=super().sample(*args);self.clock.value=before;return value
        c,m,b,j=self.rejected(NoDuration)
        self.assertEqual(j.window_count,0)
    def test_journal_write_error_prevents_further_calls(self):
        c,m,b,j=self.setup_job()
        j.complete_window=mock.Mock(side_effect=RuntimeError('Synthetic durable save failed'))
        with self.assertRaises(RuntimeError):rt.run_reference(b,m,j,clock=c)
        self.assertEqual(m.field_calls,200);self.assertEqual(b.close_count,1);self.assertEqual(len(b.samples),1)
    def test_journal_number_and_final_counter_mismatch_reject(self):
        for mode in ('number','count'):
            c,m,b,j=self.setup_job()
            if mode=='number':j.begin_window=lambda meta:2
            else:
                original=j.complete_chain
                def chain(*args):original(*args);j.chain_count+=1
                j.complete_chain=chain
            with self.assertRaises(rt.IncompleteRun):rt.run_reference(b,m,j,clock=c)
            self.assertEqual(b.close_count,1)
    def test_invalid_cell_seed_repetition_and_order_close_without_forward(self):
        for kwargs in (dict(seed=1),dict(seed=True),dict(repetition=4),dict(repetition=True),dict(measured_order=(50,50)),dict(measured_order=(True,25))):
            c,m,b,j=self.setup_job();options=dict(seed=144123,repetition=0,measured_order=(50,25));options.update(kwargs)
            with self.assertRaises(rt.IncompleteRun):rt.run_timing(self.reference,b,m,j,clock=c,**options)
            self.assertEqual(m.field_calls,0);self.assertEqual(b.close_count,1)
    def test_forward_cap_exact10000_and10001_stop(self):
        c=Clock();m=rt.FixtureMonitor(clock=c)
        for _ in range(10000):m.before_forward()
        m.check();self.assertEqual(m.field_calls,10000)
        with self.assertRaises(rt.IncompleteRun):m.before_forward()
        self.assertEqual(m.field_calls,10000)
    def test_reduced_gate_budget_stops_before25(self):
        caps=dict(rt.CAPS,field_calls=3399)
        c,m,b,j=self.rejected(timing=True,caps=caps)
        self.assertEqual(m.field_calls,3399);self.assertNotIn(25,b.samples)
    def test_encoded_bytes_exact_limit_and_plus_one(self):
        c=Clock();m=rt.FixtureMonitor(clock=c)
        m.reserve_export(32<<20);m.check()
        with self.assertRaises(rt.IncompleteRun):m.reserve_export(1)
    def test_resource_caps_cuda_reserved_and_rss(self):
        cases=[dict(cuda_allocated_bytes=(2<<30)+1,cuda_reserved_bytes=(2<<30)+1,host_rss_bytes=0),
               dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=(8<<30)+1),
               dict(cuda_allocated_bytes=1,cuda_reserved_bytes=0,host_rss_bytes=0),
               dict(cuda_allocated_bytes=False,cuda_reserved_bytes=0,host_rss_bytes=0)]
        for value in cases:
            c=Clock();m=rt.FixtureMonitor(clock=c,resource_reader=lambda:value)
            with self.assertRaises(rt.IncompleteRun):m.check()
    def test_monitor_rejects_expanded_caps_and_future_start(self):
        for caps in (dict(rt.CAPS,wall_seconds=901),dict(rt.CAPS,field_calls=True),dict(rt.CAPS,host_rss_bytes=0),dict(rt.CAPS,extra=1)):
            with self.assertRaises(rt.IncompleteRun):rt.FixtureMonitor(clock=Clock(),caps=caps)
        with self.assertRaises(rt.IncompleteRun):rt.FixtureMonitor(clock=Clock(),started=2)
    def test_parent_cleanup_structural_join_valid(self):
        value=parent_receipt();self.assertIs(rt.validate_parent_cleanup(value),value)
    def test_parent_cleanup_both_spellings_and_errors_failclosed(self):
        for key in ('remaining_running','remaining_zombie','remaining_running_pids','remaining_zombie_pids','cleanup_errors'):
            for value in ([103],None,'malformed'):
                bad=parent_receipt();bad[key]=value
                with self.assertRaises(rt.IncompleteRun):rt.validate_parent_cleanup(bad)
    def test_parent_cleanup_stop_retry_nonzero_native_and_nonce_reject(self):
        for key,value in (('completed',False),('status','STOP'),('cleanup_verified',False),('worker_returncode',2),('worker_returncode',False),('automatic_retries',1),('automatic_retries',False),('launch_count',2),('budget_extension',True),('budget_exceeded',True),('stop_reason','DEADLINE'),('native_owned_members_after_cleanup',1),('nonce','')):
            bad=parent_receipt();bad[key]=value
            with self.assertRaises(rt.IncompleteRun):rt.validate_parent_cleanup(bad)
    def test_parent_cleanup_identity_absence_mismatch_duplicate_reject(self):
        changes=[('owner',None),('owned_identities',[]),('worker_create_time',13.),('worker_pid',101),
                 ('owned_identities',[dict(pid=102,create_time=12.),dict(pid=102,create_time=12.)]),
                 ('owner',dict(pid=102,create_time=99.)),('worker_create_time',float('nan'))]
        for key,value in changes:
            bad=parent_receipt();bad[key]=value
            with self.assertRaises(rt.IncompleteRun):rt.validate_parent_cleanup(bad)


if __name__=='__main__':unittest.main(verbosity=2)
