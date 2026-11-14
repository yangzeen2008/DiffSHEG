"""E182 CPU fake ownership/cleanup controls; no native API or child launch."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from assets import probe_development_sampling_owned_stop_v7 as probe
from assets import development_sampling_qpc_contract_v1 as contract
from assets import development_sampling_admission_v7 as admission
from assets import development_sampling_shared_metadata_v6 as shared
from assets import development_sampling_final_outcome_v1 as outcome
CLOCK=contract.clock_module()
NONCE='b'*32; OWNER=dict(pid=100,create_time=1000.0); WORKER=dict(pid=300,create_time=1001.0)
SAMPLE=dict(backend=contract.BACKEND,host_id='a'*64,
    boot_id='12345678-1234-1234-1234-123456789abc',frequency_hz=1000000,tick=1000000)
DESCRIPTOR=CLOCK.make_descriptor(SAMPLE,owner_nonce=NONCE,owner_pid=100,owner_create_time=1000.0,wall_seconds=2)
COST_DESCRIPTOR=CLOCK.make_descriptor(SAMPLE,owner_nonce=NONCE,owner_pid=100,owner_create_time=1000.0,wall_seconds=900)
EXE=str((ROOT/'.venv/Scripts/python.exe').resolve())


class FakeSamples:
    def __init__(self): self.tick=3005000; self.failure=None; self.critical=[]
    def __call__(self):
        if self.failure: raise self.failure
        self.tick+=10; return dict(SAMPLE,tick=self.tick)
    def record_critical(self,sample): self.critical.append(copy.deepcopy(sample))
    def sleep(self,seconds): self.tick+=int(seconds*1000000)


class FakeProcess:
    def __init__(self,pid=300,birth=1001.0,ppid=100):
        self.pid=pid; self.birth=birth; self.parent=ppid; self.alive=True; self.rss=4096
        self.kill_count=0; self.executable=EXE
    def create_time(self): return self.birth
    def exe(self): return self.executable
    def ppid(self): return self.parent
    def username(self): return 'owned-user'
    def is_running(self): return self.alive
    def status(self): return 'running'
    def memory_info(self): return SimpleNamespace(rss=self.rss)
    def poll(self): return None if self.alive else -9
    def kill(self): self.kill_count+=1; self.alive=False


class NoSuchProcess(Exception): pass


class FakeJob:
    def __init__(self,process=None):
        self.process=process; self.attached=True; self.hard_stops=0; self.closes=0
        self.members_failure=None; self.hard_stop_failure=None; self.close_failure=None
    def members(self):
        if self.members_failure: raise self.members_failure
        if self.attached and self.process is not None and self.process.alive:
            return {self.process.pid:dict(pid=self.process.pid,state='running',rss_bytes=self.process.rss)}
        return {}
    def attach_and_resume(self,process):
        self.process=process; self.attached=True
    def hard_stop(self):
        self.hard_stops+=1
        if self.hard_stop_failure: raise self.hard_stop_failure
        if self.attached and self.process is not None: self.process.alive=False
    def close(self):
        self.closes+=1
        if self.close_failure: raise self.close_failure


def helpers_for(*processes):
    by_pid={process.pid:process for process in processes}
    def lookup(pid):
        if pid not in by_pid: raise NoSuchProcess(pid)
        return by_pid[pid]
    def signal(identity,action):
        process=lookup(identity['pid'])
        if process.birth != identity['create_time']: return
        process.alive=False
    return SimpleNamespace(psutil=SimpleNamespace(Process=lookup,NoSuchProcess=NoSuchProcess,STATUS_ZOMBIE='zombie'),
        _identity=lambda process:dict(pid=process.pid,create_time=process.create_time()),_signal_identity=signal)


class PureContractControls(unittest.TestCase):
    def setUp(self): self.clock_patch=mock.patch.object(probe,'_clock_module',return_value=CLOCK); self.clock_patch.start()
    def tearDown(self): self.clock_patch.stop()
    def environment(self,caps=probe.STOP_CAPS):
        descriptor=dict(DESCRIPTOR,wall_seconds=caps['wall_seconds'],
            owner_deadline_tick=DESCRIPTOR['owner_start_tick']+caps['wall_seconds']*DESCRIPTOR['frequency_hz'])
        with mock.patch.object(probe.time,'time',return_value=1000.5):
            return probe.worker_environment(OWNER,NONCE,descriptor,1000.5,ROOT/'logs',caps),descriptor
    def validate(self,environment,descriptor,**extra):
        values=dict(output=ROOT/'logs',caps=probe.STOP_CAPS,owner_observation=OWNER,
            worker_observation=WORKER,ancestors=[OWNER],now_sample=dict(SAMPLE,tick=1001000),
            now_epoch=1001.5,owner_exe=EXE,worker_exe=EXE)
        values.update(extra); return probe.validate_worker_context(environment,**values)

    def test_default_cli_performs_no_source_read_process_or_native_io(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('default I/O')), \
            mock.patch.object(probe,'_clock_module',side_effect=AssertionError('default clock')), \
            mock.patch.object(probe.subprocess,'Popen',side_effect=AssertionError('default launch')), \
            mock.patch('builtins.print'):
            self.assertEqual(probe.main([]),0)

    def test_three_original_producer_cap_sets_remain_exact(self):
        for caps in (probe.STOP_CAPS,probe.TARGET_CAPS,probe.COST_CAPS): self.assertEqual(probe.validate_caps(caps),caps)
        with self.assertRaises(probe.StopProbeError): probe.validate_caps(probe.ADMIN_TARGET_CAPS)

    def test_raised_or_boolean_cap_rejects(self):
        for value in (3,True,2.0):
            with self.subTest(value=value),self.assertRaises(probe.StopProbeError): probe.validate_caps(dict(probe.STOP_CAPS,wall_seconds=value))

    def test_environment_inherits_raw_descriptor_and_hides_cpu_cuda(self):
        environment,descriptor=self.environment()
        self.assertEqual(json.loads(environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON']),descriptor)
        self.assertNotIn('DIFFSHEG_OWNER_STARTED_MONOTONIC',environment)
        self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],'')

    def test_caller_cannot_override_descriptor(self):
        with self.assertRaises(probe.StopProbeError): probe.worker_environment(OWNER,NONCE,DESCRIPTOR,1000.5,
            ROOT/'logs',probe.STOP_CAPS,{'DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON':'{}'})

    def test_legacy_inherited_clock_is_rejected(self):
        with mock.patch.dict(os.environ,{'DIFFSHEG_OWNER_STARTED_MONOTONIC':'10.0'}),self.assertRaises(probe.StopProbeError):
            self.environment()

    def test_pure_worker_context_validates_without_source_io(self):
        environment,descriptor=self.environment()
        with mock.patch.object(Path,'open',side_effect=AssertionError('pure source I/O')), \
            mock.patch.object(probe,'_clock_module',side_effect=AssertionError('pure bound load')):
            value=self.validate(environment,descriptor)
        self.assertEqual(value['clock_descriptor'],descriptor); self.assertEqual(value['worker'],WORKER)

    def test_legacy_worker_environment_cannot_mix_with_raw_descriptor(self):
        environment,descriptor=self.environment(); environment['DIFFSHEG_OWNER_STARTED_MONOTONIC']='10'
        with self.assertRaises(probe.StopProbeError): self.validate(environment,descriptor)

    def test_worker_owner_must_be_exact_current_ancestor_birth(self):
        environment,descriptor=self.environment()
        for extra in ({'ancestors':[]},{'owner_observation':dict(OWNER,create_time=1000.1)},
            {'worker_observation':OWNER}):
            with self.subTest(extra=extra),self.assertRaises(probe.StopProbeError): self.validate(environment,descriptor,**extra)

    def test_worker_executable_mismatch_rejects(self):
        environment,descriptor=self.environment()
        with self.assertRaises(probe.StopProbeError): self.validate(environment,descriptor,worker_exe=str(ROOT/'different.exe'))

    def test_worker_deadline_inclusive_rejects(self):
        environment,descriptor=self.environment()
        with self.assertRaises(probe.StopProbeError): self.validate(environment,descriptor,
            now_sample=dict(SAMPLE,tick=descriptor['owner_deadline_tick']))

    def test_worker_clock_domain_drift_rejects(self):
        environment,descriptor=self.environment()
        with self.assertRaises(ValueError): self.validate(environment,descriptor,now_sample=dict(SAMPLE,frequency_hz=7))

    def test_duplicate_env_json_rejects(self):
        environment,descriptor=self.environment(); environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON']='{"schema":"x","schema":"x"}'
        with self.assertRaises(ValueError): self.validate(environment,descriptor)

    def test_administrative_observer_keeps_same_65_second_deadline(self):
        environment,descriptor=self.environment(probe.ADMIN_TARGET_CAPS)
        value=self.validate(environment,descriptor,caps=probe.ADMIN_TARGET_CAPS)
        self.assertEqual(value['clock_descriptor'],descriptor); self.assertEqual(descriptor['wall_seconds'],65)

    def test_wall_stop_uses_original_integer_deadline(self):
        self.assertEqual(probe.stop_reason(dict(SAMPLE,tick=3000000),DESCRIPTOR,4096,0,probe.STOP_CAPS),'WALL_DEADLINE')
        self.assertIsNone(probe.stop_reason(dict(SAMPLE,tick=2999999),DESCRIPTOR,4096,0,probe.STOP_CAPS))

    def test_rss_and_export_caps_remain_original(self):
        self.assertEqual(probe.stop_reason(SAMPLE,DESCRIPTOR,(64<<20)+1,0,probe.STOP_CAPS),'OWNED_RSS_LIMIT')
        self.assertEqual(probe.stop_reason(SAMPLE,DESCRIPTOR,1,(1<<20),probe.STOP_CAPS),'ENCODED_EXPORT_LIMIT')

    def test_resource_descriptor_and_pid_custody_join(self):
        value=dict(schema=probe.RESOURCE_SCHEMA,nonce=NONCE,owner_pid=100,worker_pid=300,
            clock_descriptor=COST_DESCRIPTOR,field_calls=200,cuda_allocated_bytes=1,cuda_reserved_bytes=1)
        self.assertIsNone(probe.check_resources(value,OWNER,WORKER,NONCE,probe.COST_CAPS,COST_DESCRIPTOR))
        self.assertEqual(probe.check_resources(dict(value,field_calls=201),OWNER,WORKER,NONCE,probe.COST_CAPS,COST_DESCRIPTOR),'FIELD_CALL_LIMIT')

    def test_resource_legacy_schema_and_extra_fields_reject(self):
        value=dict(schema=probe.RESOURCE_SCHEMA,nonce=NONCE,owner_pid=100,worker_pid=300,
            clock_descriptor=COST_DESCRIPTOR,field_calls=0,cuda_allocated_bytes=0,cuda_reserved_bytes=0)
        for extra in ({'schema':'development_sampling_owned_resources_v1'},{'extra':1},
            {'clock_descriptor':dict(COST_DESCRIPTOR,owner_nonce='c'*32)},{'field_calls':True}):
            with self.subTest(extra=extra),self.assertRaises(ValueError):
                probe.check_resources(dict(value,**extra),OWNER,WORKER,NONCE,probe.COST_CAPS,COST_DESCRIPTOR)

    def test_strict_stop_false_when_absent(self):
        with tempfile.TemporaryDirectory() as directory: self.assertFalse(probe.read_owned_stop(Path(directory)/'absent',DESCRIPTOR))

    def test_strict_stop_join_and_unknown_clock_rejected(self):
        value=dict(schema='development_sampling_owned_qpc_stop_requested_v1',nonce=NONCE,owner_pid=100,
            clock_descriptor=DESCRIPTOR,execution_stop_sample=dict(SAMPLE,tick=3000000),reason='WALL_DEADLINE',
            automatic_retries=0,budget_extension=False)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'stop_requested.json'; path.write_bytes(b'{}')
            with mock.patch.object(probe,'_strict_load',return_value=value): self.assertTrue(probe.read_owned_stop(path,DESCRIPTOR))
            for extra in ({'owner_pid':True},{'clock_descriptor':dict(DESCRIPTOR,owner_nonce='c'*32)},
                {'execution_stop_sample':None},{'budget_extension':True},{'extra':1}):
                with self.subTest(extra=extra),mock.patch.object(probe,'_strict_load',return_value=dict(value,**extra)),self.assertRaises(ValueError):
                    probe.read_owned_stop(path,DESCRIPTOR)


class NativeLedgerAndCleanupControls(unittest.TestCase):
    def setUp(self):
        self.clock=FakeSamples(); self.process=FakeProcess(); self.job=FakeJob(self.process)
        self.helpers=helpers_for(self.process); self.ledger={}
        self.clock_patch=mock.patch.object(probe,'_clock_module',return_value=CLOCK); self.clock_patch.start()
    def tearDown(self): self.clock_patch.stop()
    def collect(self): return probe.collect_native_members_qpc(self.job,self.ledger,'owned-user',self.helpers,self.clock,DESCRIPTOR)
    def cleanup(self,**extra):
        kwargs=dict(descriptor=DESCRIPTOR,stop_sample=dict(SAMPLE,tick=3005000),sample_reader=self.clock,sleep=self.clock.sleep)
        kwargs.update(extra)
        return probe.cleanup_qpc(self.process,self.job,self.ledger,'owned-user',self.helpers,**kwargs)

    def test_every_native_member_captures_executable_parent_birth_raw_sample(self):
        live,zombies,rss,count=self.collect(); row=self.ledger[300]
        self.assertEqual(set(row),{'pid','create_time','exe','ppid','first_observed_sample','ownership'})
        self.assertEqual(row['exe'],EXE); self.assertEqual(row['ppid'],100)
        self.assertEqual(row['ownership'],'WINDOWS_JOB'); self.assertEqual(count,1); self.assertEqual(rss,4096)
        self.assertEqual(len(self.clock.critical),1)

    def test_native_pid_reuse_rejects(self):
        self.collect(); self.process.birth+=1
        with self.assertRaises(probe.StopProbeError): self.collect()

    def test_native_member_missing_executable_rejects(self):
        self.process.executable=''
        with self.assertRaises(probe.StopProbeError): self.collect()

    def test_native_member_ownership_stored_before_sample_failure(self):
        self.clock.failure=KeyboardInterrupt('sample interrupted')
        with self.assertRaises(KeyboardInterrupt): self.collect()
        self.assertEqual(self.ledger[300]['create_time'],1001.0)
        self.assertIsNone(self.ledger[300]['first_observed_sample'])

    def test_original_handle_birth_and_executable_confirmed_before_attach(self):
        identity=probe._capture_original_popen(self.process,self.ledger,self.helpers,self.clock,DESCRIPTOR)
        self.assertEqual(identity,WORKER); self.assertEqual(self.ledger[300]['ownership'],'OWNED_POPEN_HANDLE')
        self.collect(); self.assertEqual(self.ledger[300]['ownership'],'WINDOWS_JOB')

    def test_original_handle_exit_before_birth_is_rejected(self):
        self.process.alive=False
        with self.assertRaises(probe.StopProbeError): probe._capture_original_popen(
            self.process,self.ledger,self.helpers,self.clock,DESCRIPTOR)
        self.assertFalse(self.ledger)

    def test_cleanup_uses_fixed_stop_plus_two_frequency_ticks(self):
        self.collect(); receipt=self.cleanup()
        self.assertTrue(receipt['cleanup_verified'])
        self.assertEqual(receipt['cleanup_descriptor']['cleanup_deadline_tick'],5005000)
        self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)

    def test_unassigned_suspended_child_is_killed_by_original_handle(self):
        self.job.attached=False
        receipt=self.cleanup()
        self.assertEqual(self.process.kill_count,1); self.assertFalse(self.process.alive)
        self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)
        self.assertTrue(receipt['original_popen_cleanup']['entered'])
        self.assertTrue(receipt['original_popen_cleanup']['returned'])
        self.assertTrue(receipt['original_popen_cleanup']['verified'])

    def test_missing_birth_and_native_clock_failure_still_kills_unassigned_handle(self):
        self.job.attached=False; failure=KeyboardInterrupt('native clock failure')
        failure.owned_clock_native_receipt={'status':'NATIVE_SAMPLE_FAILED','calls':[{'api':'counter','status':'ENTERED'}]}
        self.clock.failure=failure
        receipt=self.cleanup(stop_sample=None)
        self.assertEqual(self.process.kill_count,1); self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)
        self.assertIsNone(receipt['cleanup_end_sample']); self.assertIsNone(receipt['cleanup_elapsed_ticks'])
        self.assertFalse(receipt['cleanup_verified'])

    def test_clock_failure_during_cleanup_preserves_raw_failure_and_emergency_kills(self):
        failure=KeyboardInterrupt('native sample')
        failure.owned_clock_native_receipt={'status':'NATIVE_SAMPLE_FAILED','calls':[]}
        self.clock.failure=failure
        receipt=self.cleanup()
        self.assertEqual(receipt['clock_failure'],failure.owned_clock_native_receipt)
        self.assertEqual(self.process.kill_count,1); self.assertEqual(self.job.closes,1)

    def test_job_hard_stop_failure_cannot_skip_close_or_original_handle(self):
        self.job.hard_stop_failure=KeyboardInterrupt('Job kill interrupted'); self.job.attached=False
        receipt=self.cleanup()
        self.assertEqual(self.process.kill_count,1); self.assertEqual(self.job.closes,1); self.assertFalse(receipt['cleanup_verified'])

    def test_job_member_observer_failure_still_contains_original_handle_and_closes(self):
        self.job.members_failure=KeyboardInterrupt('membership failure')
        receipt=self.cleanup()
        self.assertEqual(self.process.kill_count,1); self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)
        self.assertFalse(receipt['cleanup_verified'])

    def test_bound_clock_source_load_failure_still_kills_and_closes(self):
        with mock.patch.object(probe,'_clock_module',side_effect=KeyboardInterrupt('source load interrupted')):
            receipt=self.cleanup()
        self.assertEqual(self.process.kill_count,1); self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)
        self.assertFalse(receipt['cleanup_verified'])

    def test_cleanup_deadline_exhaustion_never_skips_emergency_containment(self):
        self.clock.tick=5005000
        receipt=self.cleanup()
        self.assertFalse(receipt['cleanup_verified']); self.assertEqual(self.process.kill_count,1)
        self.assertEqual(self.job.hard_stops,1); self.assertEqual(self.job.closes,1)

    def test_cleanup_close_failure_is_recorded(self):
        self.job.close_failure=KeyboardInterrupt('close interrupted')
        receipt=self.cleanup()
        self.assertFalse(receipt['cleanup_verified']); self.assertEqual(self.job.closes,1)
        self.assertTrue(any('close' in value['label'] for value in receipt['cleanup_errors']))


class SupervisorReturnedResourceControls(unittest.TestCase):
    def exercise(self, trigger):
        timer=FakeSamples(); timer.tick=1000000
        child=FakeProcess(); child.parent=os.getpid()
        owner=FakeProcess(pid=os.getpid(),birth=1000.0,ppid=99)
        helper=helpers_for(owner,child); job=FakeJob(); job.attached=False
        sources=[probe.binding(ROOT/item['path']) for item in probe.DEPENDENCIES]
        launch_env={}; stop_raw=[]
        class FakeNative:
            last_receipt=None
            def sample(self):
                sample=timer()
                self.last_receipt=dict(status='NATIVE_SAMPLE_VALIDATED',calls=[
                    dict(api='identity_before',status='RETURNED',value=[sample['host_id'],sample['boot_id']]),
                    dict(api='frequency_before',status='RETURNED',value=sample['frequency_hz']),
                    dict(api='counter_before_validation',status='RETURNED',value=sample['tick']),
                    dict(api='frequency_after',status='RETURNED',value=sample['frequency_hz']),
                    dict(api='identity_after',status='RETURNED',value=[sample['host_id'],sample['boot_id']]),
                    dict(api='counter_after_validation',status='RETURNED',value=sample['tick'])])
                return sample
        def job_factory():
            if trigger=='job_return_then_clock': timer.tick=3000000
            return job
        def fake_launch(*args,**kwargs):
            job.process=child
            launch_env.update(kwargs['env'])
            if trigger=='external_stop_midloop':
                claim=dict(schema=probe.WORKER_SCHEMA,nonce=kwargs['env']['DIFFSHEG_OWNER_NONCE'],
                    owner_pid=owner.pid,pid=child.pid)
                kwargs['stdout'].write((probe.canonical(claim)+'\n').encode('utf8')); kwargs['stdout'].flush()
            if trigger=='popen_return_then_clock': timer.tick=3000000
            return child
        def load(binding,**kwargs):
            return helper if binding['path'].startswith('assets/development_condition') else SimpleNamespace(_WindowsJob=job_factory)
        fake_clock=SimpleNamespace(NativeQPC=FakeNative,make_descriptor=CLOCK.make_descriptor,
            Guard=CLOCK.Guard,CleanupGuard=CLOCK.CleanupGuard,make_cleanup_descriptor=CLOCK.make_cleanup_descriptor,
            require_domain=CLOCK.require_domain)
        def encoded(output):
            if trigger=='external_stop_midloop' and launch_env and not stop_raw:
                descriptor=json.loads(launch_env['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
                marker=dict(schema='development_sampling_owned_qpc_stop_requested_v1',
                    nonce=descriptor['owner_nonce'],owner_pid=owner.pid,clock_descriptor=descriptor,
                    execution_stop_sample=dict(SAMPLE,tick=timer.tick),reason='OPERATOR_OWNED_STOP',
                    automatic_retries=0,budget_extension=False)
                raw=(json.dumps(marker,indent=3)+'\n').encode('utf8'); stop_raw.append(raw)
                (Path(output)/'stop_requested.json').write_bytes(raw)
            return sum(p.stat().st_size for p in Path(output).rglob('*') if p.is_file())
        with tempfile.TemporaryDirectory(dir=ROOT/'logs') as directory, \
            mock.patch.object(probe,'_clock_module',return_value=fake_clock), \
            mock.patch.object(probe,'verify_dependencies',return_value=sources), \
            mock.patch.object(contract,'load_bound_module',side_effect=load), \
            mock.patch.dict(sys.modules,{'psutil':helper.psutil}), \
            mock.patch.object(probe.subprocess,'Popen',side_effect=fake_launch), \
            mock.patch.object(probe,'_encoded_bytes',side_effect=encoded), \
            mock.patch.object(shared,'read_bytes',side_effect=lambda path,**kwargs:Path(path).read_bytes()), \
            mock.patch.object(probe,'_strict_load',side_effect=lambda path,*args:shared.parse_json_bytes(Path(path).read_bytes())):
            capture=probe.supervise_owned_worker(['synthetic.exe'],Path(directory)/'owned',caps=probe.STOP_CAPS,
                cpu_only=True,fixture_only=True)
            if stop_raw:
                self.assertEqual((Path(directory)/'owned'/'stop_requested.json').read_bytes(),stop_raw[0])
        return capture,job,child

    def test_returned_job_handle_retained_when_post_create_clock_exhausts(self):
        capture,job,child=self.exercise('job_return_then_clock')
        self.assertEqual(job.hard_stops,1); self.assertEqual(job.closes,1)
        self.assertEqual(capture['launch_count'],0); self.assertFalse(capture['supervisor']['completed'])
        self.assertTrue(capture['supervision_failure_facts']['owned_resource_operations']['job_create']['returned'])
        facts=capture['supervision_failure_facts']['original_failure_attributes']['owned_clock_receipt']
        self.assertTrue(any(row.get('label')=='owned:after_create_job' for row in facts['events']))

    def test_returned_unassigned_popen_retained_when_post_launch_clock_exhausts(self):
        capture,job,child=self.exercise('popen_return_then_clock')
        self.assertEqual(capture['launch_count'],1); self.assertEqual(child.kill_count,1)
        self.assertEqual(job.hard_stops,1); self.assertEqual(job.closes,1)
        self.assertTrue(capture['supervisor']['original_popen_cleanup']['verified'])
        self.assertTrue(capture['supervision_failure_facts']['owned_resource_operations']['process_launch']['returned'])
        self.assertFalse(capture['supervisor']['completed'])

    def test_external_owned_stop_midloop_precedes_wall_and_preserves_marker(self):
        capture,job,child=self.exercise('external_stop_midloop')
        receipt=capture['supervisor']
        self.assertEqual(receipt['stop_reason'],'OWNED_STOP_REQUESTED')
        self.assertLess(receipt['execution_stop_sample']['tick'],receipt['clock_descriptor']['owner_deadline_tick'])
        self.assertTrue(receipt['cleanup_verified']); self.assertFalse(receipt['completed'])
        self.assertEqual(job.hard_stops,1); self.assertEqual(job.closes,1); self.assertFalse(child.alive)
        evidence=capture['supervision_failure_facts']['authoritative_stop_observation']
        self.assertEqual(evidence['record']['reason'],'OPERATOR_OWNED_STOP')
        self.assertEqual(evidence['decision_sample'],receipt['execution_stop_sample'])
        self.assertIsNone(capture['supervision_error'])


class CrossConsumerRawSchemaControls(unittest.TestCase):
    def setUp(self):
        self.now=1790000000
        self.context=admission.fixture_context()
        self.target=copy.deepcopy(admission.fixture_bundle(self.context,self.now)['proofs']['target'])
        # This is a structural CPU fixture. File/source observations stay mocked
        # so the modified fixture can never become current production evidence.
        self.target['fixture_only']=False
        self.raw={key:copy.deepcopy(value) for key,value in self.target.items() if key!='raw_capture'}
        self.raw['schema']=admission.RAW_SCHEMA
        identity=self.target['identity']
        self.target_module=SimpleNamespace(current_host_boot_identity=lambda:(identity['host_id'],identity['boot_id']))
    def validate(self):
        class FakeGuard:
            def guarded_action(self,label,action):return action()
            def check(self,*args):return 0
        with mock.patch.object(probe,'_admission',return_value=admission), \
            mock.patch.object(admission,'verify_outcomes',return_value={'target':{}}), \
            mock.patch.object(admission,'recheck_outcomes'), \
            mock.patch.object(outcome,'match_record'), \
            mock.patch.object(admission,'verify_binding'), \
            mock.patch.object(admission,'strict_json',return_value=self.raw), \
            mock.patch.object(probe.importlib,'import_module',return_value=self.target_module):
            return probe.validate_target_seed(self.target,self.context,now_epoch=self.now,guard=FakeGuard())
    def test_target_to_stop_accepts_current_gate_raw_schema_structurally(self):
        issued,expires=self.validate()
        self.assertLess(issued,expires); self.assertEqual(self.raw['schema'],admission.RAW_SCHEMA)
    def test_target_to_stop_rejects_superseded_private_raw_schema(self):
        self.raw['schema']='development_sampling_admission_qpc_raw_capture_v1'
        with self.assertRaises(probe.StopProbeError): self.validate()
    def test_target_to_stop_rejects_source_capture_join_drift(self):
        self.raw['producer']['sha256']='a'*64
        with self.assertRaises(probe.StopProbeError): self.validate()
    def test_target_to_stop_rejects_raw_nonce_field_join_drift(self):
        self.raw['context_nonce']='a'*32
        with self.assertRaises(probe.StopProbeError): self.validate()

    def test_residual_target_pass_missing_outcome_rejects_before_capture_read(self):
        class FakeGuard:
            def guarded_action(self,label,action):return action()
            def check(self,*args):return 0
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            cluster=dict(binding=dict(path=outcome.CLUSTER_PATH,bytes=1,sha256='a'*64),manifest={})
            with mock.patch.object(probe,'_admission',return_value=admission), \
                mock.patch.object(outcome,'load_cluster',return_value=cluster), \
                mock.patch.object(admission,'strict_json',side_effect=AssertionError('CANONICAL READ')) as read:
                with self.assertRaises(FileNotFoundError):
                    probe.validate_target_seed(self.target,self.context,root=base,now_epoch=self.now,guard=FakeGuard())
                read.assert_not_called()

    def test_stop_revocation_secondary_failure_preserves_original_object(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);original=KeyboardInterrupt('original');secondary=PermissionError('rename')
            with mock.patch.object(probe,'_revoke_created_publication',side_effect=secondary) as revoke:
                with self.assertRaises(KeyboardInterrupt) as raised:
                    probe.publish_stop_pair(base/'raw.json',base/'proof.json',b'{}',b'{}',
                        post_raw_validate=lambda:None,post_validate=lambda:(_ for _ in ()).throw(original))
            self.assertIs(raised.exception,original);self.assertEqual(revoke.call_count,2)
            self.assertEqual(len(original.owned_publication_revocation_errors),2)


if __name__=='__main__': unittest.main()
