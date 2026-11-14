"""E178 CPU-only staged gate/target controls. No real device or material read."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_preprobe_v3 as probe
from assets import probe_development_sampling_target_v3 as target
gate = probe.gate
NOW = 1790000000
GPU = 'GPU-33333333-3333-3333-3333-333333333333'


def utc(value):
    return datetime.fromtimestamp(value,timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class StagedProofChecks(unittest.TestCase):
    def setUp(self):
        self.context = gate.fixture_context()
        self.bundle = probe.fixture_bundle(self.context,NOW)

    def reject(self, change, *, now=NOW):
        value = copy.deepcopy(self.bundle); change(value)
        with self.assertRaises(gate.AdmissionError):
            probe.validate_preprobe_bundle(value,self.context,now_epoch=now)

    def test_three_proof_positive_is_structural_only_without_cost(self):
        value = probe.validate_preprobe_bundle(self.bundle,self.context,now_epoch=NOW)
        self.assertEqual(set(self.bundle['proofs']), {'target','owned_stop_wall','owned_stop_rss'})
        self.assertEqual(value['status'],'STRUCTURAL_VALIDATION_ONLY')
        self.assertFalse(value['preprobe_metadata_passed'])
        self.assertFalse(value['execution_ready'])
        self.assertEqual(value['cold_probe_field_calls'],200)
        self.assertFalse(value['source_cost_required'])
        self.assertFalse(value['full_reference_admitted']); self.assertFalse(value['full_timing_admitted'])

    def test_source_cost_cannot_be_inserted_as_a_stage_prerequisite(self):
        self.reject(lambda v:v['proofs'].update(source_cost=copy.deepcopy(v['proofs']['target'])))

    def test_each_required_kind_is_not_optional(self):
        for kind in probe.KINDS:
            with self.subTest(kind=kind): self.reject(lambda v:v['proofs'].pop(kind))

    def test_context_nonce_must_join_all_three_jobs(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss'].update(context_nonce='a'*32))

    def test_fixture_marker_cannot_be_removed_from_one_job(self):
        self.reject(lambda v:v['proofs']['target'].update(fixture_only=False))

    def test_expiry_is_inclusive_and_not_caller_extended(self):
        expires = gate.utc_epoch(self.bundle['proofs']['target']['expires_utc'])
        self.reject(lambda v:None,now=expires)
        self.reject(lambda v:v['proofs']['target'].update(expires_utc=utc(NOW+1000)))

    def test_future_observation_is_rejected(self):
        self.reject(lambda v:v['proofs']['target'].update(issued_utc=utc(NOW+1)))

    def test_cross_host_or_boot_evidence_cannot_join(self):
        for key,value in [('host_id','3'*64),('boot_id','55555555-5555-5555-5555-555555555555')]:
            with self.subTest(key=key): self.reject(lambda v:v['proofs']['owned_stop_wall']['identity'].update({key:value}))

    def test_gpu_uuid_and_software_must_join(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss']['identity'].update(gpu_uuid='GPU-55555555-5555-5555-5555-555555555555'))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['identity']['software'].update(driver='other'))

    def test_deterministic_flags_are_typed_and_complete(self):
        self.reject(lambda v:v['proofs']['target']['identity']['deterministic_flags'].update(grad_enabled=0))

    def test_source_and_bank_bindings_are_fixed(self):
        self.reject(lambda v:v['proofs']['target']['identity']['input_bank'].update(sha256='3'*64))
        self.reject(lambda v:v['proofs']['target']['identity']['source_bindings'].pop(gate.RUNTIME['path']))

    def test_historical_material_is_not_current_checkpoint_verification(self):
        self.reject(lambda v:v['material'].update(checkpoint_bytes_current_verified=True))
        self.reject(lambda v:v['material'].update(encoder_current_verified=True))
        self.reject(lambda v:v['material'].update(requires_worker_material_recheck=False))

    def test_material_config_and_model_source_whitelist_cannot_drift(self):
        self.reject(lambda v:v['material']['checkpoint'].update(sha256='2'*64))
        self.reject(lambda v:v['material']['model_source_hashes'].update({'models/transformer.py':'2'*64}))
        self.reject(lambda v:v['material']['model_source_hashes'].update({'untrusted.py':'2'*64}))

    def test_target_must_be_actual_query_without_checkpoint_or_model(self):
        for change in [{'actual_device_query':False},{'model_calls':1},{'checkpoint_read':True},{'archive_read':True}]:
            with self.subTest(change=change): self.reject(lambda v:v['proofs']['target']['observations'].update(change))

    def test_native_cleanup_and_residual_processes_are_blocking(self):
        for change in [{'cleanup_verified':False},{'native_owned_members_after_cleanup':1},{'remaining_running':[1]}]:
            with self.subTest(change=change): self.reject(lambda v:v['proofs']['target']['supervisor'].update(change))

    def test_pid_create_time_and_nonce_cannot_be_reused_between_jobs(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(nonce=v['proofs']['target']['supervisor']['nonce']))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor']['worker'].update(pid=True))

    def test_stop_observation_requires_real_trigger_and_no_cuda(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['observations'].update(trigger_observed=False))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['observations'].update(cuda_calls=1))

    def test_wall_stop_cannot_be_fabricated_from_rss_or_early_exit(self):
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(observed_worker_tree_peak_rss_bytes=(64<<20)+1))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor'].update(execution_elapsed_seconds=1.9,elapsed_seconds=1.905))

    def test_rss_stop_must_exceed_fixed_cap_before_wall(self):
        self.reject(lambda v:v['proofs']['owned_stop_rss']['supervisor'].update(observed_worker_tree_peak_rss_bytes=64<<20))
        self.reject(lambda v:v['proofs']['owned_stop_rss']['supervisor'].update(execution_elapsed_seconds=2,elapsed_seconds=2.2))

    def test_stop_and_target_caps_cannot_be_changed(self):
        self.reject(lambda v:v['proofs']['target']['supervisor']['resource_caps'].update(wall_seconds=61))
        self.reject(lambda v:v['proofs']['owned_stop_wall']['supervisor']['resource_caps'].update(poll_seconds=.02))

    def test_independent_review_must_not_be_full_cost_review(self):
        self.reject(lambda v:v['independent_review'].update(status='PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST'))

    def test_reviewer_must_be_independent_of_every_owned_job(self):
        self.reject(lambda v:v['independent_review']['reviewer_process'].update(pid=v['proofs']['target']['supervisor']['owner']['pid']))
        self.reject(lambda v:v['independent_review'].update(independent=False))

    def test_review_must_follow_all_observations_and_be_fresh(self):
        self.reject(lambda v:v['independent_review'].update(issued_utc=utc(NOW-11)))
        self.reject(lambda v:v['independent_review']['reviewer_process'].update(create_time=NOW-1000))

    def test_review_binding_sets_exactly_three_current_proofs(self):
        self.reject(lambda v:v['independent_review']['reviewed_proof_bindings'].pop('owned_stop_rss'))
        self.reject(lambda v:v['independent_review']['reviewed_capture_bindings']['target'].update(sha256='b'*64))

    def test_unbounded_or_nonfinite_metadata_cannot_enter(self):
        self.reject(lambda v:v['proofs']['target']['supervisor'].update(elapsed_seconds=float('nan')))
        self.reject(lambda v:v.update(extra=1))


class TargetChecks(unittest.TestCase):
    def dispatch(self):
        return dict(schema=target.SCHEMA,fixture_only=False,kind='target',issued_utc=utc(NOW-10),expires_utc=utc(NOW+200),
            context_nonce='4'*32,session_id='22222222-2222-2222-2222-222222222222',physical_device_index=0,
            context=gate.fixture_context(),producer_binding=dict(path=target.SELF_REL,bytes=1,sha256='a'*64),
            supervisor_binding=dict(path=target.SUPERVISOR_REL,bytes=1,sha256='b'*64),
            admission_verifier_binding=dict(path=gate.VERIFIER_REL,bytes=1,sha256='c'*64),caps=copy.deepcopy(target.CAPS))

    def test_expired_dispatch_refuses_before_current_context_or_source_reads(self):
        dispatch=self.dispatch()
        with mock.patch.object(target.time,'time',return_value=NOW+200),mock.patch.object(gate,'load_context',side_effect=AssertionError('No read after expiry')):
            with self.assertRaises(gate.AdmissionError):target.validate_dispatch(dispatch)

    def test_dispatch_caps_and_physical_index_are_typed_and_fixed(self):
        for mutate in [lambda d:d['caps'].update(wall_seconds=61),lambda d:d.update(physical_device_index=True),lambda d:d.update(session_id='caller')]:
            value=self.dispatch();mutate(value)
            with self.subTest(value=value['caps']),mock.patch.object(target.time,'time',return_value=NOW),self.assertRaises(gate.AdmissionError):
                target.validate_dispatch(value)

    def test_dispatch_current_source_binding_is_not_caller_boolean(self):
        value=self.dispatch()
        with (mock.patch.object(target.time,'time',return_value=NOW),mock.patch.object(gate,'load_context',return_value=value['context']),
            mock.patch.object(gate,'verify_binding',side_effect=gate.AdmissionError('Current producer source drift'))):
            with self.assertRaisesRegex(gate.AdmissionError,'source drift'):target.validate_dispatch(value)

    def test_bounded_actual_query_parser_selects_physical_uuid(self):
        raw='1, GPU-44444444-4444-4444-4444-444444444444, Other, 551.1\n0, '+GPU+', Synthetic, 552.2\n'
        result=target.parse_nvidia_rows(raw,0)
        self.assertEqual(result,dict(index=0,uuid=GPU,name='Synthetic',driver='552.2'))

    def test_query_parser_rejects_duplicate_missing_and_malformed_gpu(self):
        valid='0, '+GPU+', Synthetic, 552.2\n'
        for raw,index in [(valid+valid,0),(valid,1),(valid.replace('GPU-','MIG-'),0),(valid,True),
            ('0, '+GPU+', Synthetic, 552.2, extra',0)]:
            with self.subTest(raw=raw,index=index),self.assertRaises(gate.AdmissionError): target.parse_nvidia_rows(raw,index)

    def test_query_parser_rejects_oversize_empty_or_negative_index(self):
        for raw,index in [('',0),('x'*16385,0),('-1, '+GPU+', Synthetic, 552.2',0)]:
            with self.subTest(index=index),self.assertRaises(gate.AdmissionError):target.parse_nvidia_rows(raw,index)

    def test_worker_capture_joins_actual_descendant_and_creation_time(self):
        context=gate.fixture_context(); full=gate.fixture_bundle(context,NOW); proof=full['proofs']['target']
        receipt=proof['supervisor']
        capture=dict(nonce=receipt['nonce'],supervisor=receipt)
        dispatch=dict(context_nonce=full['context_nonce'],session_id=proof['identity']['session_id'],context=context)
        value=dict(schema=target.WORKER_SCHEMA,status='CURRENT_DEVICE_QUERIED_PARENT_CLEANUP_PENDING',fixture_only=False,
            nonce=receipt['nonce'],owner=copy.deepcopy(receipt['owner']),worker=copy.deepcopy(receipt['worker']),
            dispatch_binding=dict(path=target.DISPATCH_PATH,bytes=1,sha256='a'*64),context_nonce=full['context_nonce'],
            identity=proof['identity'],observations=proof['observations'])
        target.validate_worker_capture(value,dispatch,capture)
        value['worker']['create_time']+=1
        with self.assertRaises(gate.AdmissionError):target.validate_worker_capture(value,dispatch,capture)

    def test_worker_capture_rejects_unowned_pid_or_wrong_nonce(self):
        context=gate.fixture_context(); full=gate.fixture_bundle(context,NOW); proof=full['proofs']['target']; receipt=proof['supervisor']
        value=dict(schema=target.WORKER_SCHEMA,status='CURRENT_DEVICE_QUERIED_PARENT_CLEANUP_PENDING',fixture_only=False,
            nonce=receipt['nonce'],owner=copy.deepcopy(receipt['owner']),worker=copy.deepcopy(receipt['worker']),
            dispatch_binding=dict(path=target.DISPATCH_PATH,bytes=1,sha256='a'*64),context_nonce=full['context_nonce'],
            identity=proof['identity'],observations=proof['observations'])
        for key,change in [('nonce','f'*32),('worker',dict(pid=9999,create_time=value['worker']['create_time']))]:
            broken=copy.deepcopy(value); broken[key]=change
            with self.subTest(key=key),self.assertRaises(gate.AdmissionError):
                target.validate_worker_capture(broken,dict(context_nonce=full['context_nonce'],session_id=proof['identity']['session_id'],context=context),
                    dict(nonce=receipt['nonce'],supervisor=receipt))

    def test_query_requires_fresh_process_before_torch_visibility_binding(self):
        with mock.patch.dict(sys.modules,{'torch':SimpleNamespace()}),mock.patch('subprocess.run',side_effect=AssertionError('No query after runtime already imported')):
            with self.assertRaises(gate.AdmissionError):target.query_device(dict(physical_device_index=0),check=lambda:10.)

    def test_direct_worker_without_ownership_refuses_before_psutil_import(self):
        with mock.patch.dict(os.environ,{},clear=True),mock.patch('builtins.__import__',side_effect=AssertionError('No imports before owner gate')):
            with self.assertRaises(gate.AdmissionError):target.worker()

    def test_explicit_missing_dispatch_refuses_before_supervisor_import(self):
        with mock.patch.object(gate,'confined',return_value=Path(tempfile.gettempdir())/'E178_missing_target_dispatch_control.json'):
            with self.assertRaisesRegex(gate.AdmissionError,'missing'):target.run_target()

    def test_fake_device_api_sets_full_uuid_before_torch_import_and_flags(self):
        context=gate.fixture_context(); flags=SimpleNamespace(grad=True,det=False)
        cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,set_device=lambda i:None,get_device_name=lambda i:'Synthetic')
        cudnn=SimpleNamespace(deterministic=False,benchmark=True,allow_tf32=True,version=lambda:8907)
        matmul=SimpleNamespace(allow_tf32=True)
        def set_det(v):flags.det=v
        def set_grad(v):flags.grad=v
        fake=SimpleNamespace(cuda=cuda,use_deterministic_algorithms=set_det,set_grad_enabled=set_grad,
            are_deterministic_algorithms_enabled=lambda:flags.det,is_grad_enabled=lambda:flags.grad,
            backends=SimpleNamespace(cudnn=cudnn,cuda=SimpleNamespace(matmul=matmul)),version=SimpleNamespace(cuda='12.1'),__version__='synthetic')
        original=__import__; imported=[]
        def intercept(name,*args,**kwargs):
            if name=='torch':
                imported.append(name);self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],GPU)
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'],':4096:8');return fake
            return original(name,*args,**kwargs)
        dispatch=dict(physical_device_index=0,session_id='22222222-2222-2222-2222-222222222222',context=context)
        result=SimpleNamespace(stdout='0, '+GPU+', Synthetic, 552.2\n',stderr='')
        with (mock.patch.dict(os.environ,{},clear=True),mock.patch('subprocess.run',return_value=result) as call,
            mock.patch('builtins.__import__',side_effect=intercept),mock.patch.object(target,'current_host_boot_identity',return_value=('2'*64,'11111111-1111-1111-1111-111111111111'))):
            identity=target.query_device(dispatch,check=lambda:10.)
        self.assertEqual(imported,['torch']);self.assertEqual(identity['gpu_uuid'],GPU)
        self.assertEqual(identity['deterministic_flags'],dict(deterministic_algorithms=True,cudnn_deterministic=True,
            cudnn_benchmark=False,allow_tf32=False,training=False,grad_enabled=False))
        self.assertFalse(call.call_args.kwargs['shell'])


class DefaultAndClosedScopeChecks(unittest.TestCase):
    def test_missing_current_stage_metadata_returns_closed_no_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            value=probe.verify_preprobe(root=Path(directory))
        self.assertEqual(value['status'],'NOT_ADMITTED');self.assertFalse(value['execution_ready'])
        self.assertEqual(value['process_launches'],0);self.assertFalse(value['arrays_decoded'])

    def test_default_paths_are_static_no_file_reads_or_lazy_runtime_import(self):
        with (mock.patch.object(gate,'confined',side_effect=AssertionError('default must not read files')),
            mock.patch.object(probe,'verify_preprobe',side_effect=AssertionError('default must not verify')),
            mock.patch.object(target,'run_target',side_effect=AssertionError('default must not query')),
            mock.patch('builtins.print')):
            self.assertEqual(probe.main([]),0);self.assertEqual(target.main([]),0)
        self.assertNotIn('numpy',sys.modules);self.assertNotIn('torch',sys.modules)

    def test_metadata_execute_flag_refuses_without_reading_paths(self):
        with (mock.patch.object(gate,'confined',side_effect=AssertionError('execute refusal must not read')),
            mock.patch('builtins.print')):
            self.assertEqual(probe.main(['--execute']),2)

    def test_fresh_stdlib_subprocess_default_has_no_runtime_or_output(self):
        code=("import sys,json;from assets import development_sampling_preprobe_v3 as p;"
            "from assets import probe_development_sampling_target_v3 as t;"
            "p.main([]);t.main([]);print(json.dumps({'numpy':'numpy' in sys.modules,'torch':'torch' in sys.modules,'psutil':'psutil' in sys.modules}))")
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,timeout=10,check=True)
        value=json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(value,dict(numpy=False,torch=False,psutil=False));self.assertEqual(result.stderr,'')

    def test_historical_material_template_does_not_read_weights(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('no material reads')):
            value=probe.material_template();probe.material_shape(value,fixture_only=False)
        self.assertFalse(value['checkpoint_bytes_current_verified']);self.assertFalse(value['encoder_current_verified'])
        self.assertEqual(value['checkpoint']['bytes'],1878148394)


class ParentPublicationChecks(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        (self.root/gate.PROOF_ROOT).mkdir(parents=True)
        bundle=gate.fixture_bundle(gate.fixture_context(),NOW)
        self.record=copy.deepcopy(bundle['proofs']['target']);self.record.pop('raw_capture')
        self.raw=copy.deepcopy(self.record);self.raw['schema']='development_sampling_admission_raw_capture_v1'
        self.capture=dict(nonce='a'*32,supervisor=dict(aggregate_encoded_bytes=10000))
        self.raw_path=self.root/(gate.PROOF_ROOT+'/target_capture.json')
        self.proof_path=self.root/gate.PROOF_PATHS['target']

    def publish(self,check=lambda:None):
        return target._publish_target(self.record,self.raw,self.capture,final_check=check,root=self.root)

    def assert_revoked(self,expected_rejected):
        self.assertFalse(self.raw_path.exists());self.assertFalse(self.proof_path.exists())
        self.assertEqual(len(list((self.root/gate.PROOF_ROOT).glob('*.rejected.*.json'))),expected_rejected)

    def inject_write_failure(self,path):
        original=Path.open
        class FailingWrite:
            def __init__(self,stream):self.stream=stream
            def __enter__(self):return self
            def __exit__(self,*args):return self.stream.__exit__(*args)
            def fileno(self):return self.stream.fileno()
            def write(self,value):
                self.stream.write(value);self.stream.flush()
                raise OSError('injected write failure after complete JSON bytes')
            def flush(self):return self.stream.flush()
        def opening(candidate,*args,**kwargs):
            stream=original(candidate,*args,**kwargs)
            return FailingWrite(stream) if candidate==path and args and args[0]=='xb' else stream
        return mock.patch.object(Path,'open',side_effect=opening,autospec=True)

    def test_success_publication_joins_exact_capture_bytes(self):
        proof=self.publish()
        gate.verify_binding(proof,root=self.root)
        value=gate.strict_json(self.proof_path)
        gate.verify_binding(value['raw_capture'],root=self.root)
        self.assertEqual(gate.strict_json(self.raw_path),self.raw)

    def test_raw_write_failure_revokes_own_complete_json_and_retains_history(self):
        with self.inject_write_failure(self.raw_path),self.assertRaises(OSError):self.publish()
        self.assert_revoked(1)

    def test_raw_fsync_failure_revokes_created_raw(self):
        with mock.patch.object(target.os,'fsync',side_effect=OSError('raw fsync fault')),self.assertRaises(OSError):self.publish()
        self.assert_revoked(1)

    def test_proof_write_failure_revokes_both_owned_canonicals(self):
        with self.inject_write_failure(self.proof_path),self.assertRaises(OSError):self.publish()
        self.assert_revoked(2)

    def test_proof_fsync_failure_revokes_complete_parseable_proof(self):
        original=target.os.fsync;count=0
        def syncing(fd):
            nonlocal count
            count+=1
            if count==2:raise OSError('proof fsync fault')
            return original(fd)
        with mock.patch.object(target.os,'fsync',side_effect=syncing),self.assertRaises(OSError):self.publish()
        self.assert_revoked(2)

    def test_postpublication_deadline_or_source_failure_revokes_proof(self):
        calls=0
        def check():
            nonlocal calls
            calls+=1
            if calls==3:raise gate.AdmissionError('expired/source drift after proof publication')
        with self.assertRaises(gate.AdmissionError):self.publish(check)
        self.assert_revoked(2)

    def test_existing_foreign_canonical_is_not_overwritten_or_revoked(self):
        self.raw_path.write_bytes(b'existing foreign metadata')
        with self.assertRaises(gate.AdmissionError):self.publish()
        self.assertEqual(self.raw_path.read_bytes(),b'existing foreign metadata')
        self.assertFalse(self.proof_path.exists())
        self.assertEqual(list((self.root/gate.PROOF_ROOT).glob('*.rejected.*.json')),[])

    def test_replaced_inode_is_not_moved_as_owned_history(self):
        self.raw_path.write_bytes(b'owned old bytes');stat=self.raw_path.stat()
        displaced=self.raw_path.with_name('displaced_control.json');self.raw_path.rename(displaced)
        self.raw_path.write_bytes(b'unowned replacement bytes')
        with self.assertRaisesRegex(gate.AdmissionError,'replaced/unowned'):
            target._revoke_created([(self.raw_path,(stat.st_dev,stat.st_ino))],self.capture['nonce'],root=self.root)
        self.assertEqual(self.raw_path.read_bytes(),b'unowned replacement bytes')
        self.assertEqual(displaced.read_bytes(),b'owned old bytes')


class WindowsNativeBootChecks(unittest.TestCase):
    BOOT=134361039115000000
    MACHINE='11111111-1111-1111-1111-111111111111'

    def raw(self,boot=None,current=None):
        boot=self.BOOT if boot is None else boot
        current=self.BOOT+1000000 if current is None else current
        return boot.to_bytes(8,'little',signed=True)+current.to_bytes(8,'little',signed=True)+b'\0'*32

    def test_exact_native_filetime_is_an_integer_not_psutil_seconds(self):
        value=target.decode_windows_boot_filetime(self.raw(),status=0,returned_bytes=48)
        self.assertIs(type(value),int);self.assertEqual(value,self.BOOT)

    def test_status_error_is_closed_even_if_buffer_contains_valid_time(self):
        for status in [-1073741820,1,True,0.0]:
            with self.subTest(status=status),self.assertRaises(gate.AdmissionError):
                target.decode_windows_boot_filetime(self.raw(),status=status,returned_bytes=48)

    def test_returned_size_or_native_buffer_layout_drift_is_closed(self):
        for raw,returned in [(self.raw(),47),(self.raw(),49),(self.raw(),True),(self.raw()[:-1],48),(bytearray(self.raw()),48)]:
            with self.subTest(returned=returned),self.assertRaises(gate.AdmissionError):
                target.decode_windows_boot_filetime(raw,status=0,returned_bytes=returned)

    def test_invalid_or_future_native_boot_filetime_is_closed(self):
        for boot,current in [(0,self.BOOT),(-1,self.BOOT),(116444736000000000,self.BOOT),(self.BOOT,self.BOOT-1)]:
            with self.subTest(boot=boot),self.assertRaises(gate.AdmissionError):
                target.decode_windows_boot_filetime(self.raw(boot,current),status=0,returned_bytes=48)

    def test_same_native_boot_with_changing_current_time_keeps_exact_uuid(self):
        values=[]
        for delta in [1,10000,100000000]:
            boot=target.decode_windows_boot_filetime(self.raw(current=self.BOOT+delta),status=0,returned_bytes=48)
            values.append(target.windows_boot_uuid(self.MACHINE,boot))
        self.assertEqual(len(set(values)),1)

    def test_single_filetime_tick_change_produces_a_different_boot_uuid(self):
        values=[target.windows_boot_uuid(self.MACHINE,self.BOOT+i) for i in range(4)]
        self.assertEqual(len(set(values)),4)

    def test_native_uuid_rejects_float_bool_or_noncanonical_machine(self):
        for machine,value in [(self.MACHINE,float(self.BOOT)),(self.MACHINE,True),('caller-machine',self.BOOT)]:
            with self.subTest(machine=machine),self.assertRaises(gate.AdmissionError):target.windows_boot_uuid(machine,value)

    def test_current_windows_host_helper_never_calls_psutil_or_rounding(self):
        fake_registry=SimpleNamespace(HKEY_LOCAL_MACHINE=1,KEY_READ=2,KEY_WOW64_64KEY=4)
        class Key:
            def __enter__(self):return self
            def __exit__(self,*args):return False
        fake_registry.OpenKey=lambda *args:Key();fake_registry.QueryValueEx=lambda *args:(self.MACHINE,1)
        with (mock.patch.object(target.os,'name','nt'),mock.patch.object(target.sys,'platform','win32'),
            mock.patch.dict(sys.modules,{'winreg':fake_registry}),mock.patch.object(target,'windows_boot_filetime',return_value=self.BOOT),
            mock.patch('psutil.boot_time',side_effect=AssertionError('Estimated uptime cannot define boot ID'))):
            host,boot=target.current_host_boot_identity()
        self.assertEqual(boot,target.windows_boot_uuid(self.MACHINE,self.BOOT));self.assertEqual(len(host),64)


if __name__ == '__main__':
    unittest.main(verbosity=2)
