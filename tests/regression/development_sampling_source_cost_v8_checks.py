"""E182 v7 fake CPU controls of production v6; no native/GPU launch."""
import builtins
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from assets import probe_development_sampling_source_cost_v7 as probe
from assets import development_sampling_qpc_contract_v1 as qpc

ERRORS = (probe.SourceCostError, ValueError)


class Clock:
    def __init__(self):
        self.tick = 1100; self.frequency = 1000; self.last_receipt = None
        self.host = 'a'*64; self.boot = '01234567-0123-4123-8123-0123456789ab'
    def sample(self):
        sample = dict(backend=qpc.BACKEND, host_id=self.host, boot_id=self.boot,
            frequency_hz=self.frequency, tick=self.tick)
        identity = [self.host, self.boot]
        values = [('identity_before',identity),('frequency_before',self.frequency),
            ('counter_before_validation',self.tick),('frequency_after',self.frequency),
            ('identity_after',identity),('counter_after_validation',self.tick)]
        self.last_receipt = dict(status='NATIVE_SAMPLE_VALIDATED',calls=[
            dict(api=name,status='RETURNED',value=value) for name,value in values])
        return sample
    def advance(self, seconds): self.tick += int(seconds*self.frequency)


def descriptor(clock=None):
    clock = Clock() if clock is None else clock
    return dict(schema=qpc.SCHEMA,backend=qpc.BACKEND,host_id=clock.host,boot_id=clock.boot,
        frequency_hz=clock.frequency,owner_nonce='a'*32,owner_pid=101,owner_create_time=900.,
        owner_start_tick=1000,owner_deadline_tick=901000,wall_seconds=900)


def owned_fixture():
    clock = Clock(); value = descriptor(clock)
    owner = dict(pid=101,create_time=900.); worker = dict(pid=303,create_time=1001.)
    exe = str((ROOT/'.venv/Scripts/python.exe').resolve())
    environment = dict(DIFFSHEG_OWNER_NONCE='a'*32,DIFFSHEG_OWNER_PID='101',
        DIFFSHEG_OWNER_CREATE_TIME='900.0',DIFFSHEG_OWNER_WORKER_START_EPOCH='1000.0',
        DIFFSHEG_OWNER_WALL_SECONDS='900',DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON=probe.canonical(value),
        DIFFSHEG_OWNER_OUTPUT_DIR=str(ROOT.resolve()),DIFFSHEG_OWNER_CAPS_JSON=probe.canonical(probe.CAPS))
    return dict(environment=environment,output=ROOT,owner_observation=owner,
        worker_observation=worker,ancestors=[dict(pid=202,create_time=1000.5),owner],
        now_sample=clock.sample(),now_epoch=1002.,owner_exe=exe,worker_exe=exe)


class Controls(unittest.TestCase):
    def case(self, **options):
        clock = Clock(); monitor = probe.CostMonitor(descriptor=descriptor(clock),sample_reader=clock.sample,fixture_only=True)
        return clock,monitor,probe.FixtureBackend(monitor,clock=clock,**options)
    def observations(self):
        clock,monitor,backend = self.case()
        return probe.run_cold200(backend,monitor)['observations'],descriptor(clock),clock.sample()
    def validate(self, value, desc, stopped, fixture_only=True):
        return probe.validate_observations(value,descriptor=desc,execution_stop_sample=stopped,fixture_only=fixture_only)

    def test_complete_one_cold_window_raw_endpoint_facts(self):
        clock,monitor,backend = self.case(); result = probe.run_cold200(backend,monitor)
        self.assertEqual(result['synthetic_field_calls'],200); self.assertEqual(result['model_calls'],0)
        self.assertEqual(result['observations']['sampling_ticks'],250)
        self.assertEqual(result['observations']['sampling_seconds_display'],.25)
        self.assertEqual(len(result['observations']['native_clock_receipts']),2)
        self.assertEqual(backend.close_count,1); self.assertEqual(backend.synchronizations,2)
        self.assertEqual(backend.preparations,[(0,None)]); self.assertEqual(backend.seeds,[144123])
        self.validate(result['observations'],monitor.descriptor,clock.sample())

    def test_199_calls_cannot_complete(self):
        clock,monitor,backend = self.case(calls=199)
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertEqual(monitor.field_calls,199); self.assertEqual(backend.close_count,1)

    def test_201st_call_rejected_before_increment(self):
        clock,monitor,backend = self.case(calls=201)
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertEqual(monitor.field_calls,200); self.assertEqual(backend.close_count,1)

    def test_prior_call_is_not_cold(self):
        clock,monitor,backend = self.case(); monitor.before_forward()
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertFalse(backend.sampled)

    def test_state_buffer_mutation_rejects(self):
        clock,monitor,backend = self.case(mutate=True)
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertEqual(backend.close_count,1)

    def test_gradients_reject_before_sampling(self):
        clock,monitor,backend = self.case(gradients=True)
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertFalse(backend.sampled); self.assertEqual(backend.close_count,1)

    def test_interrupted_sample_retains_entered_calls(self):
        clock,monitor,backend = self.case(raising=True)
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        self.assertEqual(caught.exception.cost_monitor_receipt['entered_field_calls'],200)
        self.assertEqual(backend.close_count,1)

    def test_postsample_deadline_keeps_successfully_returned_action(self):
        clock,monitor,backend = self.case()
        original = backend.sample
        def sample(*args):
            value = original(*args); clock.tick = monitor.descriptor['owner_deadline_tick']; return value
        backend.sample = sample
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        rows = caught.exception.cost_monitor_receipt['guard_events']
        self.assertTrue(any(row.get('label')=='cold_sample' and row['status']=='RETURNED' for row in rows))
        self.assertEqual(caught.exception.cost_monitor_receipt['entered_field_calls'],200)

    def test_wrong_output_shape_dtype_and_finiteness(self):
        for options in ({'output_shape':(2,34,192)},{'output_dtype':'float64'},{'nonfinite':True}):
            with self.subTest(options=options):
                clock,monitor,backend = self.case(**options)
                with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)

    def test_zero_ticks_reject(self):
        clock,monitor,backend = self.case(); clock.advance=lambda value:None
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)

    def test_exact_deadline_rejects_before_model(self):
        clock,monitor,backend = self.case(); clock.tick=901000
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        self.assertFalse(backend.sampled)

    def test_one_tick_before_deadline_admits_check(self):
        clock,monitor,backend = self.case(); clock.tick=900999; monitor.check()

    def test_immutable_descriptor_copy_cannot_extend(self):
        clock,monitor,backend = self.case(); mutable=monitor.descriptor; mutable['owner_deadline_tick']+=10000
        clock.tick=901000
        with self.assertRaises(ERRORS): monitor.check()
        self.assertEqual(monitor.descriptor['owner_deadline_tick'],901000)

    def test_current_frequency_host_boot_backend_drift_reject(self):
        for key,value in [('frequency_hz',1001),('host_id','b'*64),('boot_id','11234567-0123-4123-8123-0123456789ab'),('backend','LEGACY')]:
            clock=Clock(); changed=[False]
            def reader():
                sample=clock.sample()
                if changed[0]: sample[key]=value
                return sample
            monitor=probe.CostMonitor(descriptor=descriptor(clock),sample_reader=reader,fixture_only=True)
            changed[0]=True
            with self.subTest(key=key),self.assertRaises(ERRORS): monitor.check()

    def test_backward_counter_reject(self):
        clock,monitor,backend = self.case(); clock.tick=1099
        with self.assertRaises(ERRORS): monitor.check()

    def test_typed_stop_and_stop_between_forwards(self):
        for stopped in (1,None,'false'):
            clock,monitor,backend = self.case(); monitor.stop_reader=lambda stopped=stopped:stopped
            with self.assertRaises(ERRORS): monitor.check()
        clock,monitor,backend = self.case(); monitor.stop_reader=lambda:monitor.field_calls>=37
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        self.assertEqual(monitor.field_calls,37)
        self.assertEqual(caught.exception.cost_monitor_receipt['forward_facts'][-1]['status'],'ACTUAL_FORWARD_PREHOOK_ENTERED')

    def test_cuda_rss_and_highwater_caps_reject(self):
        for values in (dict(cuda_allocated_bytes=(2<<30)+1,cuda_reserved_bytes=(2<<30)+1,host_rss_bytes=0),
            dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=(8<<30)+1)):
            clock,monitor,backend=self.case(); monitor.resource_reader=lambda values=values:values
            with self.assertRaises(ERRORS): monitor.check()

    def test_resources_bool_and_reserved_below_allocated_reject(self):
        for values in (dict(cuda_allocated_bytes=True,cuda_reserved_bytes=1,host_rss_bytes=0),
            dict(cuda_allocated_bytes=2,cuda_reserved_bytes=1,host_rss_bytes=0)):
            clock,monitor,backend=self.case(); monitor.resource_reader=lambda values=values:values
            with self.assertRaises(ERRORS): monitor.check()

    def test_aggregate_export_cap(self):
        clock,monitor,backend=self.case(); monitor.reserve_export(32<<20)
        with self.assertRaises(ERRORS): monitor.reserve_export(1)

    def test_fixture_cannot_mix_real_monitor_or_evidence(self):
        clock,monitor,backend=self.case(); monitor.fixture_only=False
        with self.assertRaises(ERRORS): probe.run_cold200(backend,monitor)
        value,desc,stop=self.observations()
        with self.assertRaises(ERRORS): self.validate(value,desc,stop,False)

    def test_fixed_seed_steps_window_and_prefix(self):
        clock,monitor,backend=self.case()
        for action in (lambda:backend.prepare(True,None),lambda:backend.prepare(1,None),lambda:backend.prepare(0,[0]),
            lambda:backend.seed(244123),lambda:backend.sample(25,dict(cold=True))):
            with self.assertRaises(ERRORS): action()

    def test_launcher_ancestor_and_raw_context(self):
        value=probe.validate_owned_context(**owned_fixture())
        self.assertEqual(value['worker']['pid'],303); self.assertEqual(value['clock_descriptor']['owner_start_tick'],1000)

    def test_legacy_clock_env_and_renewed_descriptor_reject(self):
        fixture=owned_fixture(); fixture['environment']['DIFFSHEG_OWNER_STARTED_MONOTONIC']='100'
        with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)
        fixture=owned_fixture(); value=json.loads(fixture['environment']['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
        value['owner_deadline_tick']+=1; fixture['environment']['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON']=probe.canonical(value)
        with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)

    def test_owner_pid_reuse_nonancestor_and_child_before_launch_reject(self):
        for mutation in ('reuse','nonancestor','before'):
            fixture=owned_fixture()
            if mutation=='reuse': fixture['owner_observation']['create_time']=901.
            elif mutation=='nonancestor': fixture['ancestors']=fixture['ancestors'][:1]
            else: fixture['worker_observation']['create_time']=999.
            with self.subTest(mutation=mutation),self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)

    def test_bool_birth_pid_nonce_output_and_interpreter_reject(self):
        for key,value in [('pid',True),('create_time',True)]:
            fixture=owned_fixture(); fixture['worker_observation'][key]=value
            with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)
        for key,value in [('DIFFSHEG_OWNER_NONCE','bad'),('DIFFSHEG_OWNER_OUTPUT_DIR',str(ROOT.parent))]:
            fixture=owned_fixture(); fixture['environment'][key]=value
            with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)
        fixture=owned_fixture(); fixture['worker_exe']=str(ROOT/'other.exe')
        with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)

    def test_context_raw_domain_deadline_and_caps_reject(self):
        for key,value in [('tick',901000),('tick',999),('frequency_hz',1001)]:
            fixture=owned_fixture(); fixture['now_sample'][key]=value
            with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)
        fixture=owned_fixture(); fixture['environment']['DIFFSHEG_OWNER_CAPS_JSON']=probe.canonical(dict(probe.CAPS,wall_seconds=901))
        with self.assertRaises(ERRORS): probe.validate_owned_context(**fixture)

    def test_nonfinite_duplicate_and_overflow_metadata_reject(self):
        for value in ('{"a":NaN}','{"a":1,"a":2}','{"a":1e999}'):
            with self.assertRaises(ERRORS): probe.strict_loads(value)

    def test_all_scientific_scalars_parent_checked(self):
        value,desc,stop=self.observations()
        for key,changed in [('actual_field_calls',199),('actual_field_calls',True),('warmup_calls',200),
            ('gt_prefix',True),('optimizer_present',True),('model_training',True),('postprocessing',True),
            ('finite_output',False),('model_hash_after','0'*64),('field_call_indices',list(range(200)))]:
            bad=copy.deepcopy(value); bad[key]=changed
            with self.subTest(key=key),self.assertRaises(ERRORS): self.validate(bad,desc,stop)

    def test_sampling_tick_display_and_parent_endpoint_checked(self):
        value,desc,stop=self.observations()
        for key,changed in [('sampling_ticks',True),('sampling_ticks',249),('sampling_ticks',0),
            ('sampling_seconds_display',.251),('sampling_seconds_display',float('nan')),
            ('cuda_allocated_peak_bytes',-1),('cuda_reserved_peak_bytes',True)]:
            bad=copy.deepcopy(value); bad[key]=changed
            with self.subTest(key=key),self.assertRaises(ERRORS): self.validate(bad,desc,stop)
        bad=copy.deepcopy(stop); bad['tick']-=1
        with self.assertRaises(ERRORS): self.validate(value,desc,bad)

    def test_sampling_native_facts_missing_wrong_domain_and_unreturned_reject(self):
        value,desc,stop=self.observations()
        for changed in ('missing','unreturned','frequency','tick','tuple'):
            bad=copy.deepcopy(value)
            if changed=='missing': bad['native_clock_receipts']=bad['native_clock_receipts'][:1]
            elif changed=='unreturned': bad['native_clock_receipts'][0]['calls'][2]['status']='ENTERED'
            elif changed=='frequency': bad['native_clock_receipts'][0]['calls'][1]['value']=1001
            elif changed=='tick': bad['native_clock_receipts'][0]['calls'][5]['value']+=1
            else: bad['native_clock_receipts'][0]['calls'][0]['value']=tuple(bad['native_clock_receipts'][0]['calls'][0]['value'])
            with self.subTest(changed=changed),self.assertRaises(ERRORS): self.validate(bad,desc,stop)

    def parent_fixture(self):
        clock,monitor,backend=self.case(); report=probe.run_cold200(backend,monitor)
        report.update(status='COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP',fixture_only=False,
            model_calls=200,synthetic_field_calls=0,nonce='a'*32,owner_pid=101,worker_pid=303,worker_create_time=1001.,
            clock_descriptor=monitor.descriptor,identity={'fixture_identity':True},source_producer={'fixture_source':True},
            model_material_preparation={'fixture_material':True},bank_audit={'fixture_audit':True},
            metadata_publication=dict(probe.metadata_publication_summary(),successful_publications=1,total_io_attempts=1,maximum_attempts_observed=1))
        report['observations'].update(material_rechecked_by_worker=True,cuda_allocated_peak_bytes=1024,cuda_reserved_peak_bytes=2048)
        receipt=dict(nonce='a'*32,owner=dict(pid=101,create_time=900.),worker=dict(pid=303,create_time=1001.),
            owned_identities=[dict(pid=202,create_time=1000.5),dict(pid=303,create_time=1001.)],
            clock_descriptor=monitor.descriptor,execution_stop_sample=clock.sample())
        return dict(report=report,receipt=receipt,permission=dict(identity=report['identity'],material=report['model_material_preparation']),
            report_binding={'fixture_report':True},artifact_bindings=[{'fixture_report':True}],
            source_before=report['source_producer'],expected_bank_audit=report['bank_audit'])

    def test_actual_parent_join_source_material_audit_and_clock(self):
        fixture=self.parent_fixture(); probe.validate_parent_worker_report(**fixture)
        for key,value in [('worker_pid',202),('worker_pid',True),('worker_create_time',1002.),('owner_pid',102),
            ('nonce','b'*32),('source_producer',{}),('model_material_preparation',{}),('bank_audit',{}),('identity',{}),('clock_descriptor',{})]:
            bad=copy.deepcopy(fixture); bad['report'][key]=value
            with self.subTest(key=key),self.assertRaises(ERRORS): probe.validate_parent_worker_report(**bad)

    def test_parent_cleanup_science_training_and_fake_count_reject(self):
        fixture=self.parent_fixture()
        for key,value in [('backend_cleanup_returned',False),('parent_cleanup_verified',True),('model_calls',199),
            ('synthetic_field_calls',200),('optimizer_updates',True),('training_authorized',True),
            ('new_generated_quality_evaluated',True),('full_sampling_completion_proven',True)]:
            bad=copy.deepcopy(fixture); bad['report'][key]=value
            with self.assertRaises(ERRORS): probe.validate_parent_worker_report(**bad)

    def test_metadata_io_summary_caps_and_typed_counts(self):
        fixture=self.parent_fixture()
        for key,value in [('successful_publications',True),('total_io_attempts',0),('total_io_attempts',6),
            ('same_io_retries',1),('maximum_attempts_observed',6),('requested_wait_seconds',.076),
            ('automatic_task_retries',True),('budget_extension',True),('scope','UNKNOWN')]:
            bad=copy.deepcopy(fixture); bad['report']['metadata_publication'][key]=value
            with self.assertRaises(ERRORS): probe.validate_parent_worker_report(**bad)

    def test_metadata_publisher_forwards_original_descriptor_direct_stop_raw_reader(self):
        from assets import development_sampling_shared_metadata_v6 as shared
        clock,monitor,backend=self.case(); stop=lambda:False; monitor.stop_reader=stop
        with mock.patch.object(shared,'publish_json_metadata',return_value={'status':'SYNTHETIC'}) as publish:
            probe.publish_json_new('worker_report.json',{'fixture_only':True},monitor)
        self.assertEqual(publish.call_args.kwargs['descriptor'],monitor.descriptor)
        self.assertIs(publish.call_args.kwargs['owned_stop_reader'],stop)
        self.assertEqual(publish.call_args.kwargs['sample_reader'],clock.sample)
        self.assertTrue(publish.call_args.kwargs['first_only']); self.assertNotIn('deadline',publish.call_args.kwargs)

    def test_metadata_failure_preserves_original_cancellation_and_receipts(self):
        from assets import development_sampling_shared_metadata_v6 as shared
        clock,monitor,backend=self.case(); failure=shared.SharedMetadataError('SYNTHETIC')
        failure.metadata_publish_receipt={'status':'FAILED'}; failure.metadata_replace_receipt={'status':'FAILED'}
        with mock.patch.object(shared,'publish_json_metadata',side_effect=failure),self.assertRaises(probe.SourceCostError) as caught:
            probe.publish_json_new('worker_report.json',{},monitor)
        self.assertIs(caught.exception.__cause__,failure); self.assertIs(caught.exception.metadata_publish_receipt,failure.metadata_publish_receipt)
        cancelled=KeyboardInterrupt(); cancelled.metadata_publish_receipt={'status':'INTERRUPTED'}
        with mock.patch.object(shared,'publish_json_metadata',side_effect=cancelled),self.assertRaises(KeyboardInterrupt) as caught:
            probe.publish_json_new('worker_report.json',{},monitor)
        self.assertIs(caught.exception,cancelled)

    def test_failure_diagnostic_cannot_mask_original_cancel(self):
        failure=KeyboardInterrupt('SYNTHETIC'); failure.metadata_publish_receipt={'status':'INTERRUPTED'}
        with mock.patch.object(sys,'stderr',SimpleNamespace(write=mock.Mock(side_effect=OSError('STDERR')))):
            probe.emit_failed_metadata_io_fact(failure,'resources')
        self.assertIn('STDERR',failure.metadata_publish_receipt['diagnostic_stderr_failure'])

    def test_factory_missing_stage_precedes_owner_material_and_import(self):
        clock,monitor,backend=self.case(); monitor.fixture_only=False
        with mock.patch.object(probe,'current_permission',side_effect=probe.SourceCostError('MISSING')),\
            mock.patch.object(probe,'observe_owned_context') as owner,mock.patch.object(probe,'verify_model_material') as material,\
            self.assertRaises(ERRORS): probe.build_real_backend(None,{},monitor,output=ROOT)
        owner.assert_not_called(); material.assert_not_called()

    def test_factory_fixture_rejects_before_stage(self):
        clock,monitor,backend=self.case()
        with mock.patch.object(probe,'current_permission') as permission,self.assertRaises(ERRORS):
            probe.build_real_backend(None,{},monitor,output=ROOT)
        permission.assert_not_called()

    def test_isolated_import_skips_package_initializers(self):
        names=('models','datasets','utils','models.transformer','models.flow_matching')
        saved={name:sys.modules[name] for name in names if name in sys.modules}
        for name in names: sys.modules.pop(name,None)
        try:
            with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
                base=Path(directory)
                for name in ('models','datasets','utils'):
                    (base/name).mkdir(); (base/name/'__init__.py').write_text('raise RuntimeError("INIT")',encoding='utf8')
                (base/'models/transformer.py').write_text('class UniDiffuser: pass\n',encoding='utf8')
                (base/'models/flow_matching.py').write_text('class FlowMatching: pass\n',encoding='utf8')
                classes=probe.import_inference_modules(base)
                self.assertEqual([value.__name__ for value in classes],['UniDiffuser','FlowMatching'])
        finally:
            for name in names: sys.modules.pop(name,None)
            sys.modules.update(saved)

    def test_isolated_import_rejects_preimported_packages(self):
        with mock.patch.dict(sys.modules,{'models':object()}),self.assertRaises(ERRORS): probe.import_inference_modules(ROOT)

    def test_confined_paths_and_current_source_drift(self):
        for value in ('../escape','F:/escape','assets\\escape','/escape'):
            with self.assertRaises(ERRORS): probe.confined(value)
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); path=base/'source.py'; path.write_text('a',encoding='utf8'); binding=probe.file_binding(path,base)
            path.write_text('b',encoding='utf8')
            with self.assertRaises(ERRORS): probe.verify_file(binding,root=base)

    def test_exclusive_report_publication(self):
        clock,monitor,backend=self.case()
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            path=Path(directory)/'worker_report.json'; probe.publish_json_new(path,{'fixture_only':True},monitor)
            self.assertEqual(monitor.raw_export_bytes,path.stat().st_size)
            with self.assertRaises(ERRORS): probe.publish_json_new(path,{'fixture_only':False},monitor)
            self.assertTrue(json.loads(path.read_text())['fixture_only'])

    def test_parent_exclusive_raw_then_bound_proof(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
            result=probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,final_check=lambda:None,previous_encoded_bytes=0)
            self.assertEqual(result['raw_capture'],probe.file_binding(raw,base))

    def test_parent_stop_between_io_rejects_owned_canonical(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
            calls=[]
            def check():
                calls.append(1)
                if len(calls)==2: raise KeyboardInterrupt('POSTWRITE STOP')
            with self.assertRaises(KeyboardInterrupt):
                probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,final_check=check,previous_encoded_bytes=0)
            self.assertFalse(raw.exists()); self.assertFalse(proof.exists()); self.assertEqual(len(list(base.glob('*.rejected.*'))),1)

    def test_parent_fsync_failure_retains_failed_bytes(self):
        for nth in (1,2):
            with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
                base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'; calls=[]
                def fsync(fd):
                    calls.append(fd)
                    if len(calls)==nth: raise OSError('SYNTHETIC FSYNC')
                with self.assertRaises(OSError): probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                    final_check=lambda:None,previous_encoded_bytes=0,fsync=fsync)
                self.assertFalse(raw.exists()); self.assertFalse(proof.exists())
                self.assertEqual(len(list(base.glob('*.rejected.*'))),nth)

    def test_parent_revocation_error_preserves_original_and_continues_other_owned_files(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
            original=KeyboardInterrupt('POSTSEAL STOP'); secondary=PermissionError(13,'SYNTHETIC RENAME')
            calls=[]; rename_calls=[]; retained_identity=[]; actual_rename=os.rename
            def check():
                calls.append(1)
                # Both exclusive writer handles are closed before revocation.
                if len(calls)==9:
                    stat=proof.stat(); retained_identity.append((stat.st_dev,stat.st_ino))
                    raise original
            def rename(source,destination):
                rename_calls.append(Path(source))
                if Path(source)==proof: raise secondary
                return actual_rename(source,destination)
            with mock.patch.object(probe.os,'rename',side_effect=rename):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                        final_check=check,previous_encoded_bytes=0)
            self.assertIs(caught.exception,original); self.assertEqual(len(calls),9)
            self.assertEqual(rename_calls,[proof,raw]); self.assertFalse(raw.exists())
            self.assertTrue(proof.exists()); stat=proof.stat()
            self.assertEqual((stat.st_dev,stat.st_ino),retained_identity[0])
            self.assertTrue(json.loads(proof.read_text())['fixture_only'])
            errors=original.owned_publication_revocation_errors
            self.assertEqual(errors,[dict(path=str(proof),failure_facts=dict(
                failure_type='PermissionError',message=repr(secondary),errno=13,winerror=None))])
            receipt=original.owned_publication_revocation_receipt
            self.assertEqual(receipt['errors'],errors); self.assertEqual(receipt['skipped_foreign'],[])
            self.assertEqual(len(receipt['revoked']),1); self.assertEqual(receipt['revoked'][0]['path'],str(raw))
            self.assertEqual(len(list(base.glob('*.rejected.*'))),1)

    def test_existing_proof_never_overwritten_or_renamed(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
            proof.write_text('previous',encoding='utf8')
            with self.assertRaises(ERRORS): probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                final_check=lambda:None,previous_encoded_bytes=0)
            self.assertEqual(proof.read_text(),'previous'); self.assertFalse(list(base.glob('*.rejected.*')))

    def test_replaced_canonical_not_moved_by_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'; calls=[]
            foreign=base/'foreign.json'; foreign.write_text('foreign',encoding='utf8')
            before=foreign.stat(); foreign_identity=(before.st_dev,before.st_ino)
            original=probe.SourceCostError('SYNTHETIC REPLACEMENT'); owned_identity=[]
            def check():
                calls.append(1)
                # The fifth callback precedes proof opening, after the raw
                # writer has flushed, fsynced and closed its Windows handle.
                if len(calls)==5:
                    owned=raw.stat()
                    self.assertNotEqual((owned.st_dev,owned.st_ino),foreign_identity)
                    owned_identity.append((owned.st_dev,owned.st_ino))
                    os.replace(foreign,raw); raise original
            with self.assertRaises(probe.SourceCostError) as caught:
                probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                    final_check=check,previous_encoded_bytes=0)
            self.assertIs(caught.exception,original); self.assertEqual(original.owned_publication_revocation_errors,[])
            receipt=original.owned_publication_revocation_receipt
            self.assertEqual(receipt['errors'],[]); self.assertEqual(receipt['revoked'],[])
            self.assertEqual(receipt['skipped_foreign'],[dict(path=str(raw),reason='REPLACED_INODE',
                owned_identity=dict(device=owned_identity[0][0],inode=owned_identity[0][1]),
                observed_identity=dict(device=foreign_identity[0],inode=foreign_identity[1]))])
            self.assertEqual(len(calls),5)
            after=raw.stat(); self.assertEqual((after.st_dev,after.st_ino),foreign_identity)
            self.assertEqual(raw.read_text(),'foreign'); self.assertFalse(proof.exists())
            self.assertFalse(foreign.exists()); self.assertFalse(list(base.glob('*.rejected.*')))

    def test_native_cuda_maximum_rejects_transient_peak(self):
        cuda=SimpleNamespace(memory_allocated=lambda device:128,memory_reserved=lambda device:256,
            max_memory_allocated=lambda device:(2<<30)+1,max_memory_reserved=lambda device:(2<<30)+4096)
        values=probe.observe_cuda_resources(SimpleNamespace(cuda=cuda),'SYNTHETIC',1024)
        clock,monitor,backend=self.case(); monitor.resource_reader=lambda:values
        with self.assertRaises(ERRORS): monitor.check()

    def durable_fixture(self, base):
        output=base/'owned'; output.mkdir(); sources=[]
        for name in ('assets/probe_development_sampling_owned_stop_v7.py',
            'assets/development_condition_bank_supervisor_v1.py','utils/rollout_process_supervisor.py',
            'assets/development_sampling_shared_metadata_v6.py','assets/development_sampling_owned_clock_v1.py',
            'assets/development_sampling_qpc_contract_v1.py'):
            path=base/name; path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('SYNTHETIC SOURCE ONLY',encoding='utf8'); sources.append(probe.file_binding(path,base))
        members=[]
        for name in ('worker_stdout.log','worker_stderr.log','worker_report.json','worker_resources.json'):
            path=output/name; path.write_text('SYNTHETIC METADATA ONLY',encoding='utf8'); members.append(probe.file_binding(path,base))
        capture=dict(source_unchanged=True,fixture_only=False,cpu_only=False,supervision_error=None,
            launch_count=1,automatic_retries=0,budget_extension=False,source_bindings=sources,
            raw_log_bindings=members[:2],worker_artifact_bindings=members[2:])
        (output/'owned_capture.json').write_text(probe.canonical(capture),encoding='utf8')
        return capture,output

    def test_durable_capture_closed_current_source_binding_set(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
            base=Path(directory); capture,output=self.durable_fixture(base)
            self.assertEqual(len(probe.validate_durable_owned_capture(capture,output,root=base)),11)
            (base/capture['source_bindings'][0]['path']).write_text('MUTATED',encoding='utf8')
            with self.assertRaises(ERRORS): probe.validate_durable_owned_capture(capture,output,root=base)

    def test_durable_capture_rejects_mutation_pending_and_legacy_clock_source(self):
        for kind in ('mutation','pending','legacy'):
            with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
                base=Path(directory); capture,output=self.durable_fixture(base)
                if kind=='mutation': (output/'worker_resources.json').write_text('CHANGED',encoding='utf8')
                elif kind=='pending':
                    path=output/'worker_report.json.pending'; path.write_text('PENDING',encoding='utf8')
                    capture['worker_artifact_bindings'].append(probe.file_binding(path,base))
                else: capture['source_bindings'][0]['path']='assets/probe_development_sampling_owned_stop_v4.py'
                (output/'owned_capture.json').write_text(probe.canonical(capture),encoding='utf8')
                with self.assertRaises(ERRORS): probe.validate_durable_owned_capture(capture,output,root=base)

    def test_durable_capture_cannot_use_synthetic_custody_or_resume(self):
        for key,value in [('fixture_only',True),('launch_count',True),('automatic_retries',1),('budget_extension',True),('supervision_error','FAILED')]:
            with tempfile.TemporaryDirectory(prefix='diffsheg_e182_source_cost_v7_') as directory:
                base=Path(directory); capture,output=self.durable_fixture(base); capture[key]=value
                (output/'owned_capture.json').write_text(probe.canonical(capture),encoding='utf8')
                with self.assertRaises(ERRORS): probe.validate_durable_owned_capture(capture,output,root=base)

    def test_cleanup_returned_fact_survives_postclose_deadline(self):
        clock,monitor,backend=self.case(); close=backend.close
        def closing(): close(); clock.tick=monitor.descriptor['owner_deadline_tick']
        backend.close=closing
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        self.assertEqual(backend.close_count,1)
        self.assertTrue(any(row.get('label')=='backend_close' and row['status']=='RETURNED'
            for row in caught.exception.cost_monitor_receipt['guard_events']))

    def test_cost_interruption_diagnostic_retains_entered_facts_without_promotion(self):
        clock,monitor,backend=self.case(raising=True)
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        with mock.patch.object(sys,'stderr',io.StringIO()) as stream: probe.emit_failed_cost_monitor_fact(caught.exception)
        value=json.loads(stream.getvalue()); self.assertEqual(value['entered_field_calls'],200)
        self.assertEqual(value['field_call_indices'],list(range(1,201)))
        self.assertFalse(value['full_sampling_completion_proven']); self.assertFalse(value['training_authorized'])

    def test_cost_interruption_diagnostic_failure_does_not_mask_cancel(self):
        clock,monitor,backend=self.case(raising=True)
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        failure=caught.exception
        with mock.patch.object(sys,'stderr',SimpleNamespace(write=mock.Mock(side_effect=OSError('STDERR')))):
            probe.emit_failed_cost_monitor_fact(failure)
        self.assertIn('STDERR',failure.cost_monitor_receipt['diagnostic_stderr_failure'])

    def encoder_fixture(self, expire_at=None):
        clock,monitor,unused=self.case(); calls=[]
        def operation(name):
            def call(*args,**kwargs):
                calls.append(name)
                if name==expire_at: clock.tick=monitor.descriptor['owner_deadline_tick']
                return {'fake_state':True} if name=='state_dict' else None
            return call
        backend=probe.TorchColdBackend(); backend.monitor=monitor; backend.torch=SimpleNamespace(); backend.device='SYNTHETIC'
        backend.model=SimpleNamespace(load_state_dict=operation('load_state_dict'),requires_grad_=operation('requires_grad_'),
            eval=operation('eval'),to=operation('to'),state_dict=operation('state_dict'))
        return clock,monitor,backend,calls

    def test_encoder_hash_postdeadline_blocks_state_load(self):
        clock,monitor,backend,calls=self.encoder_fixture()
        def hashed(*args,**kwargs): clock.tick=monitor.descriptor['owner_deadline_tick']; return probe.ENCODER
        with mock.patch.object(probe,'nested_tensor_hash',side_effect=hashed),self.assertRaises(ERRORS):
            backend.initialize_encoder_state({'encoder':{'SYNTHETIC':True}})
        self.assertEqual(calls,[])
        self.assertTrue(any(row.get('label')=='checkpoint_encoder_hash' and row['status']=='RETURNED' for row in monitor.guard.events))

    def test_model_state_setup_each_postdeadline_blocks_next_entry(self):
        names=['load_state_dict','requires_grad_','eval','to','state_dict']
        for name in names:
            clock,monitor,backend,calls=self.encoder_fixture(name)
            with self.subTest(name=name),mock.patch.object(probe,'nested_tensor_hash',return_value=probe.ENCODER),self.assertRaises(ERRORS):
                backend.initialize_encoder_state({'encoder':{'SYNTHETIC':True}})
            self.assertEqual(calls,names[:names.index(name)+1])
            self.assertTrue(any(row.get('operation')=='ACTION' and row['status']=='RETURNED' for row in monitor.guard.events))

    def test_encoder_state_expired_before_hash_enters_no_model_or_hash(self):
        clock,monitor,backend,calls=self.encoder_fixture(); clock.tick=monitor.descriptor['owner_deadline_tick']
        with mock.patch.object(probe,'nested_tensor_hash') as hashed,self.assertRaises(ERRORS):
            backend.initialize_encoder_state({'encoder':{'SYNTHETIC':True}})
        hashed.assert_not_called(); self.assertEqual(calls,[])

    def test_tensor_cpu_copy_returned_after_deadline_blocks_contiguous(self):
        clock,monitor,unused=self.case(); calls=[]
        class Tensor:
            dtype='SYNTHETIC'; shape=(1,)
            def detach(self): calls.append('detach'); return self
            def cpu(self): calls.append('cpu'); clock.tick=monitor.descriptor['owner_deadline_tick']; return self
            def contiguous(self): calls.append('contiguous'); return self
            def numpy(self): calls.append('numpy'); return self
            def tobytes(self): calls.append('bytes'); return b'SYNTHETIC'
        with self.assertRaises(ERRORS) as caught:
            probe.nested_tensor_hash(Tensor(),SimpleNamespace(Tensor=Tensor),check=lambda:monitor.guard.check('tensor_entry'))
        self.assertEqual(calls,['detach','cpu'])
        self.assertEqual(caught.exception.tensor_hash_receipt['tensor_states'][0][1:],[3,2,0,0,0,0])

    def test_tensor_transfer_native_cancel_preserves_original_type_and_entered_state(self):
        clock,monitor,unused=self.case(); failure=KeyboardInterrupt('SYNTHETIC TRANSFER')
        class Tensor:
            dtype='SYNTHETIC'; shape=(1,)
            def detach(self): return self
            def cpu(self): raise failure
        with self.assertRaises(KeyboardInterrupt) as caught:
            probe.nested_tensor_hash(Tensor(),SimpleNamespace(Tensor=Tensor),check=lambda:monitor.guard.check('tensor_entry'))
        self.assertIs(caught.exception,failure)
        self.assertEqual(failure.tensor_hash_receipt['tensor_states'][0][1:],[3,1,0,0,0,0])

    def test_resource_read_postdeadline_prevents_metadata_entry(self):
        clock,monitor,unused=self.case(); telemetry=mock.Mock()
        def reader():
            clock.tick=monitor.descriptor['owner_deadline_tick']
            return dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=0)
        monitor.resource_reader=reader; monitor.telemetry=telemetry
        with self.assertRaises(ERRORS): monitor.check()
        telemetry.assert_not_called()
        self.assertTrue(any(row.get('label')=='resource_read' and row['status']=='RETURNED' for row in monitor.guard.events))

    def test_cost_failure_diagnostic_encodes_repeated_resource_facts_bounded(self):
        clock,monitor,backend=self.case(raising=True)
        monitor.resource_reader=lambda:dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=0)
        with self.assertRaises(ERRORS) as caught: probe.run_cold200(backend,monitor)
        with mock.patch.object(sys,'stderr',io.StringIO()) as stream: probe.emit_failed_cost_monitor_fact(caught.exception)
        raw=stream.getvalue(); self.assertLessEqual(len(raw.encode('utf8')),32768)
        fact=json.loads(raw); self.assertGreater(fact['repeated_action_facts']['resource_read:GUARDED_ACTION_COMPLETED'],200)
        self.assertEqual(fact['forward_facts'][-1],[200,2])

    def test_factory_initializer_cancel_always_closes_and_preserves_original_failure(self):
        clock,monitor,unused=self.case(); monitor.fixture_only=False
        failure=KeyboardInterrupt('SYNTHETIC INITIALIZATION')
        fake=SimpleNamespace(initialize=mock.Mock(side_effect=failure),close=mock.Mock(side_effect=OSError('SYNTHETIC CLOSE')))
        permission={'material':{'SYNTHETIC':True}}
        with mock.patch.object(probe,'current_permission',return_value=permission),\
            mock.patch.object(probe,'observe_owned_context',return_value={'clock_descriptor':monitor.descriptor}),\
            mock.patch.object(probe,'verify_model_material'),mock.patch.object(probe,'TorchColdBackend',return_value=fake),\
            self.assertRaises(KeyboardInterrupt) as caught: probe.build_real_backend(None,{},monitor,output=ROOT)
        self.assertIs(caught.exception,failure); fake.close.assert_called_once()
        self.assertIn('SYNTHETIC CLOSE',failure.backend_cleanup_failure)

    def test_condition_cuda_allocate_postdeadline_blocks_mask_entry(self):
        clock,monitor,unused=self.case(); calls=[]
        def zeros(*args,**kwargs): calls.append('zeros'); clock.tick=monitor.descriptor['owner_deadline_tick']; return object()
        backend=probe.TorchColdBackend(); backend.monitor=monitor; backend.device='SYNTHETIC'
        backend.torch=SimpleNamespace(zeros=zeros,float32='float32',bool='bool')
        with self.assertRaises(ERRORS): backend.prepare(0,None)
        self.assertEqual(calls,['zeros'])
        self.assertTrue(any(row.get('label')=='condition_context_allocate' and row['status']=='RETURNED' for row in monitor.guard.events))

    def test_torch_seed_postdeadline_blocks_cuda_seed_entry(self):
        clock,monitor,unused=self.case(); cuda_seed=mock.Mock()
        def seed(value): clock.tick=monitor.descriptor['owner_deadline_tick']
        backend=probe.TorchColdBackend(); backend.monitor=monitor
        backend.torch=SimpleNamespace(manual_seed=seed,cuda=SimpleNamespace(manual_seed_all=cuda_seed))
        random=SimpleNamespace(seed=mock.Mock()); numpy=SimpleNamespace(random=SimpleNamespace(seed=mock.Mock()))
        with mock.patch.object(probe.importlib,'import_module',side_effect=lambda name:random if name=='random' else numpy),\
            self.assertRaises(ERRORS): backend.seed(probe.SEED)
        random.seed.assert_called_once_with(probe.SEED); numpy.random.seed.assert_called_once_with(probe.SEED)
        cuda_seed.assert_not_called()

    def test_default_has_no_runtime_or_native_io(self):
        original=builtins.__import__
        def importer(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','numpy','psutil','ctypes','models','datasets','trainers'):
                raise AssertionError('RUNTIME IMPORT: '+name)
            return original(name,*args,**kwargs)
        with mock.patch.object(builtins,'__import__',side_effect=importer),mock.patch.object(Path,'open',side_effect=AssertionError('FILE IO')),\
            mock.patch.object(sys,'stdout',io.StringIO()) as output:
            probe.main([])
        result=json.loads(output.getvalue()); self.assertEqual(result['model_calls'],0); self.assertEqual(result['process_launches'],0)
        self.assertFalse(result['output_written'])


class DeferredRequestControls(unittest.TestCase):
    def test_parent_cli_defers_request_read_until_authority(self):
        path=Path('synthetic_unopened_request.json')
        with mock.patch.object(probe,'produce_source_cost',return_value={}) as produce, \
            mock.patch.object(Path,'open',side_effect=AssertionError('EARLY REQUEST READ')), \
            mock.patch.object(sys,'stdout',io.StringIO()):
            probe.main(['--execute','--request',str(path)])
        produce.assert_called_once_with(path)

if __name__ == '__main__': unittest.main(verbosity=2)
