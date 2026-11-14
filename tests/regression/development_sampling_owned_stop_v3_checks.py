"""E178 CPU/metadata controls; this suite never launches an owned stop worker."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from assets import probe_development_sampling_owned_stop_v3 as probe
from assets import development_sampling_admission_v3 as admission

OWNER = dict(pid=100,create_time=1000.0)
WORKER = dict(pid=300,create_time=1001.0)
NONCE = 'a'*32


def claim(pid=300):
    return dict(schema=probe.WORKER_SCHEMA,nonce=NONCE,owner_pid=100,pid=pid)


def capture(kind='wall'):
    receipt = dict(nonce=NONCE,owner=copy.deepcopy(OWNER),worker=copy.deepcopy(WORKER),
        owned_identities=[dict(pid=200,create_time=1000.9),copy.deepcopy(WORKER)],platform='windows',
        native_containment='WINDOWS_JOB',native_owned_members_after_cleanup=0,cleanup_verified=True,
        remaining_running=[],remaining_zombie=[],cleanup_errors=[],completed=False,worker_returncode=-9,
        stop_reason='WALL_DEADLINE' if kind=='wall' else 'OWNED_RSS_LIMIT',started_monotonic=10.,
        elapsed_seconds=2.008 if kind=='wall' else .503,
        execution_elapsed_seconds=2.005 if kind=='wall' else .5,cleanup_elapsed_seconds=.003,
        resource_caps=copy.deepcopy(probe.STOP_CAPS),observed_worker_tree_peak_rss_bytes=
            (32<<20) if kind=='wall' else (80<<20),aggregate_encoded_bytes=2000,
        automatic_retries=0,budget_extension=False)
    return dict(schema=probe.SCHEMA,fixture_only=True,cpu_only=True,nonce=NONCE,
        supervisor=receipt,source_unchanged=True,supervision_error=None,
        metadata=dict(cpu_rehearsal_only=True,stop_kind=kind,observations=dict(trigger_observed=True)),
        command=['synthetic'],command_sha256='b'*64)


class DescriptionAndCaps(unittest.TestCase):
    def test_shared_reader_and_conservative_scanner_are_explicit_production_io_boundaries(self):
        from assets import development_sampling_shared_metadata_v4 as shared
        with mock.patch.object(shared, 'read_json', return_value={'fixture_only': True}) as reader:
            self.assertEqual(probe._strict_load('synthetic.json', 4096), {'fixture_only': True})
            reader.assert_called_once_with('synthetic.json', maximum=4096)
        with mock.patch.object(shared, 'encoded_bytes_snapshot', return_value=4096) as scanner:
            self.assertEqual(probe._encoded_bytes('synthetic_output'), 4096)
            scanner.assert_called_once_with('synthetic_output')

    def test_shared_metadata_rejections_remain_owned_probe_fail_closed(self):
        from assets import development_sampling_shared_metadata_v4 as shared
        for name, operation in (('read_json', lambda: probe._strict_load('synthetic.json')),
            ('encoded_bytes_snapshot', lambda: probe._encoded_bytes('synthetic_output'))):
            with self.subTest(name=name), mock.patch.object(shared, name,
                side_effect=shared.SharedMetadataError('synthetic metadata rejection')), self.assertRaises(probe.StopProbeError):
                operation()

    def test_default_cli_is_no_array_no_model_no_launch_no_write(self):
        script = """
import builtins,importlib,json,pathlib,subprocess,sys
module=importlib.import_module('assets.probe_development_sampling_owned_stop_v3')
def denied(*a,**k): raise AssertionError('default touched file/process operation')
builtins.open=denied;pathlib.Path.open=denied;pathlib.Path.read_bytes=denied
pathlib.Path.write_bytes=denied;pathlib.Path.mkdir=denied;subprocess.Popen=denied
assert module.main([])==0
assert not any(n in sys.modules for n in ['psutil','numpy','torch'])
"""
        done=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(done.returncode,0,done.stderr)
        result=json.loads(done.stdout)
        self.assertEqual(result['status'],'DESCRIBE_ONLY_NO_IO')
        self.assertEqual(result['process_launches'],0)

    def test_three_fixed_cap_sets_and_no_callers_can_raise_them(self):
        for caps in (probe.STOP_CAPS,probe.TARGET_CAPS,probe.COST_CAPS):
            self.assertEqual(probe.validate_caps(caps),caps)
            for key in caps:
                bad=copy.deepcopy(caps);bad[key]=caps[key]+1
                with self.subTest(key=key),self.assertRaises(probe.StopProbeError):
                    probe.validate_caps(bad)

    def test_numeric_boolean_float_and_extra_cap_fields_fail(self):
        for key,value in [('wall_seconds',True),('wall_seconds',2.0),('poll_seconds',float('nan')),
                          ('rss_bytes',float(64<<20)),('extra',0)]:
            bad=dict(probe.STOP_CAPS);bad[key]=value
            with self.subTest(key=key),self.assertRaises((probe.StopProbeError,ValueError)):
                probe.validate_caps(bad)

    def test_describe_cannot_be_combined_with_execute(self):
        with mock.patch.object(probe,'run_cpu_rehearsal') as run:
            with self.assertRaises(probe.StopProbeError):
                probe.main(['--describe','--cpu-rehearsal','wall','--output','fake'])
            run.assert_not_called()

    def test_request_or_output_cannot_silently_execute_default(self):
        for args in (['--output','fake'],['--request','fake'],['--target-proof','fake']):
            with self.subTest(args=args),self.assertRaises(probe.StopProbeError):
                probe.main(args)

    def test_rehearsal_cannot_write_gpu_namespace(self):
        with mock.patch.object(probe,'supervise_owned_worker') as run:
            with self.assertRaises(probe.StopProbeError):
                probe.run_cpu_rehearsal('wall',ROOT/admission.PROOF_ROOT)
            run.assert_not_called()


class Ownership(unittest.TestCase):
    def setUp(self):
        self.ledger={200:dict(pid=200,create_time=1000.9),300:dict(WORKER)}

    def test_actual_python_descendant_is_selected_instead_of_launcher(self):
        self.assertEqual(probe.validate_worker_claim(claim(),OWNER,NONCE,self.ledger),WORKER)
        self.assertNotEqual(probe.validate_worker_claim(claim(),OWNER,NONCE,self.ledger)['pid'],200)

    def test_unowned_pid_parent_self_and_boolean_pid_rejected(self):
        for pid in (True,100,999):
            with self.subTest(pid=pid),self.assertRaises(probe.StopProbeError):
                probe.validate_worker_claim(claim(pid),OWNER,NONCE,self.ledger)

    def test_nonce_owner_schema_and_extra_fields_rejected(self):
        for key,value in [('nonce','b'*32),('owner_pid',True),('owner_pid',101),('schema','wrong'),('extra',1)]:
            bad=claim();bad[key]=value
            with self.subTest(key=key),self.assertRaises(probe.StopProbeError):
                probe.validate_worker_claim(bad,OWNER,NONCE,self.ledger)

    def test_nonfinite_creation_time_rejected(self):
        for value in (True,float('nan'),float('inf'),0):
            self.ledger[300]['create_time']=value
            with self.subTest(value=value),self.assertRaises(probe.StopProbeError):
                probe.validate_worker_claim(claim(),OWNER,NONCE,self.ledger)

    def test_current_pid_and_reused_creation_time_are_distinguished(self):
        from assets import development_condition_bank_supervisor_v1 as helper
        import psutil
        current=dict(pid=os.getpid(),create_time=psutil.Process(os.getpid()).create_time())
        self.assertIsNotNone(helper._current(current))
        self.assertIsNone(helper._current(dict(current,create_time=current['create_time']+.001)))

    def test_partial_stdout_then_exact_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'stdout'
            path.write_bytes(b'')
            self.assertIsNone(probe._claim_from_stdout(path,OWNER,NONCE,self.ledger))
            path.write_bytes(probe.canonical(claim()).encode())
            self.assertIsNone(probe._claim_from_stdout(path,OWNER,NONCE,self.ledger))
            path.write_bytes((probe.canonical(claim())+'\n').encode())
            self.assertEqual(probe._claim_from_stdout(path,OWNER,NONCE,self.ledger),WORKER)

    def test_multiple_duplicate_or_oversized_stdout_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'stdout'
            for raw in ((probe.canonical(claim())+'\nextra\n').encode(),
                b'{"pid":300,"pid":300}\n',b'x'*4097):
                path.write_bytes(raw)
                with self.subTest(rawlen=len(raw)),self.assertRaises(probe.StopProbeError):
                    probe._claim_from_stdout(path,OWNER,NONCE,self.ledger)


class EnvironmentAndBudget(unittest.TestCase):
    def test_cpu_mode_hides_cuda_and_binds_owner_and_caps(self):
        with mock.patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'7'}):
            env=probe.worker_environment(OWNER,NONCE,10.,1000.,ROOT/'logs',probe.STOP_CAPS)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(float(env['DIFFSHEG_OWNER_CREATE_TIME']),OWNER['create_time'])
        self.assertEqual(json.loads(env['DIFFSHEG_OWNER_CAPS_JSON']),probe.STOP_CAPS)

    def test_real_target_mode_preserves_explicit_gpu_visibility(self):
        env=probe.worker_environment(OWNER,NONCE,10.,1000.,ROOT/'logs',probe.TARGET_CAPS,
            {'CUDA_VISIBLE_DEVICES':'GPU-actual-device'},cpu_only=False)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-actual-device')

    def test_owner_fields_and_cpu_gpu_exposure_cannot_be_overridden(self):
        for overrides in ({'DIFFSHEG_OWNER_NONCE':'b'*32},{'DIFFSHEG_OWNER_CREATE_TIME':'1'},
                          {'CUDA_VISIBLE_DEVICES':'0'},{'bad\0':'value'}):
            with self.subTest(overrides=overrides),self.assertRaises(probe.StopProbeError):
                probe.worker_environment(OWNER,NONCE,10.,1000.,ROOT/'logs',probe.STOP_CAPS,overrides)

    def test_wall_inclusive_rss_export_strict_and_priority(self):
        caps=probe.STOP_CAPS
        self.assertEqual(probe.stop_reason(12.,10.,1,0,caps),'WALL_DEADLINE')
        self.assertIsNone(probe.stop_reason(11.,10.,caps['rss_bytes'],0,caps))
        self.assertEqual(probe.stop_reason(11.,10.,caps['rss_bytes']+1,0,caps),'OWNED_RSS_LIMIT')
        ceiling=caps['export_bytes']-probe.SEAL_RESERVE_BYTES
        self.assertIsNone(probe.stop_reason(11.,10.,1,ceiling,caps))
        self.assertEqual(probe.stop_reason(11.,10.,1,ceiling+1,caps),'ENCODED_EXPORT_LIMIT')
        self.assertEqual(probe.stop_reason(12.,10.,caps['rss_bytes']+1,ceiling+1,caps),'WALL_DEADLINE')

    def test_resource_call_cuda_inclusive_caps_and_wrong_nonce(self):
        value=dict(schema=probe.RESOURCE_SCHEMA,nonce=NONCE,owner_pid=100,worker_pid=300,
            field_calls=200,cuda_allocated_bytes=2<<30,cuda_reserved_bytes=3<<30)
        self.assertIsNone(probe.check_resources(value,OWNER,WORKER,NONCE,probe.COST_CAPS))
        bad=dict(value,field_calls=201)
        self.assertEqual(probe.check_resources(bad,OWNER,WORKER,NONCE,probe.COST_CAPS),'FIELD_CALL_LIMIT')
        bad=dict(value,cuda_allocated_bytes=(2<<30)+1)
        self.assertEqual(probe.check_resources(bad,OWNER,WORKER,NONCE,probe.COST_CAPS),'CUDA_ALLOCATED_LIMIT')
        for key,val in [('nonce','c'*32),('worker_pid',200),('field_calls',True),('cuda_reserved_bytes',0)]:
            bad=dict(value);bad[key]=val
            with self.subTest(key=key),self.assertRaises(probe.StopProbeError):
                probe.check_resources(bad,OWNER,WORKER,NONCE,probe.COST_CAPS)


class StopOutcomeAndCleanup(unittest.TestCase):
    def test_synthetic_wall_and_rss_join_exact_e177_shape(self):
        for kind in ('wall','rss'):
            value=capture(kind)
            self.assertTrue(probe.validate_cpu_stop_capture(value,kind))
            admission.owned_shape(value['supervisor'],completed=False,
                stop_reason=value['supervisor']['stop_reason'],caps=probe.STOP_CAPS,issued_epoch=1003.)

    def test_wall_above_201s_is_rejected_without_cap_relaxation(self):
        value=capture()
        value['supervisor']['execution_elapsed_seconds']=2.010001
        value['supervisor']['elapsed_seconds']=2.013001
        with self.assertRaises(probe.StopProbeError):
            probe.validate_cpu_stop_capture(value,'wall')
        self.assertEqual(probe.STOP_CAPS['poll_seconds'],.01)

    def test_rss_trigger_cannot_be_a_late_wall_or_below_threshold(self):
        for update in ({'execution_elapsed_seconds':2.},{'observed_worker_tree_peak_rss_bytes':64<<20},
                       {'stop_reason':'WALL_DEADLINE'}):
            value=capture('rss');value['supervisor'].update(update)
            with self.subTest(update=update),self.assertRaises(probe.StopProbeError):
                probe.validate_cpu_stop_capture(value,'rss')

    def test_cleanup_missing_source_error_or_fixture_relabel_rejected(self):
        for update in ({'cleanup_verified':False},{'worker':None},{'completed':True},
                       {'cleanup_elapsed_seconds':2.0001},{'elapsed_seconds':4.011}):
            value=capture();value['supervisor'].update(update)
            with self.subTest(update=update),self.assertRaises(probe.StopProbeError):
                probe.validate_cpu_stop_capture(value,'wall')
        for key, val in [('fixture_only',False),('cpu_only',False),('source_unchanged',False),
                         ('supervision_error','missing')]:
            value=capture();value[key]=val
            with self.subTest(key=key),self.assertRaises(probe.StopProbeError):
                probe.validate_cpu_stop_capture(value,'wall')

    def test_cleanup_empty_native_members_needs_no_signal(self):
        helpers=types.SimpleNamespace(_tree_members=mock.Mock(return_value=([],[],0,0)),
            _signal_identity=mock.Mock(),psutil=types.SimpleNamespace(NoSuchProcess=LookupError))
        job=types.SimpleNamespace(members=mock.Mock(return_value={}),close=mock.Mock(),hard_stop=mock.Mock())
        ticks=iter([10.,10.001])
        result,elapsed=probe._cleanup(None,job,{},None,'owner',helpers,clock=lambda:next(ticks))
        self.assertTrue(result['cleanup_verified'])
        self.assertAlmostEqual(elapsed,.001)
        helpers._signal_identity.assert_not_called();job.hard_stop.assert_not_called();job.close.assert_called_once()

    def test_cleanup_exact_identities_and_children_first(self):
        events=[([dict(pid=200,create_time=1000.9),dict(WORKER)],[],1,2),([],[],0,0),([],[],0,0)]
        signals=[]
        helpers=types.SimpleNamespace(_tree_members=mock.Mock(side_effect=events),
            _signal_identity=lambda row,action:signals.append((row['pid'],row['create_time'],action)),
            psutil=types.SimpleNamespace(NoSuchProcess=LookupError))
        ticks=iter([10.,10.,10.,10.,10.001])
        result,_=probe._cleanup(None,None,{200:dict(pid=200,create_time=1000.9),300:dict(WORKER)},
            200,'owner',helpers,clock=lambda:next(ticks),sleep=lambda _:None)
        self.assertTrue(result['cleanup_verified'])
        self.assertEqual(signals,[(300,1001.,'terminate'),(200,1000.9,'terminate')])

    def test_cleanup_observation_error_never_passes_empty_claim(self):
        helpers=types.SimpleNamespace(_tree_members=mock.Mock(side_effect=OSError('observation unavailable')),
            _signal_identity=mock.Mock(),psutil=types.SimpleNamespace(NoSuchProcess=LookupError))
        ticks=iter([10.,12.,12.001])
        result,_=probe._cleanup(None,None,{300:dict(WORKER)},300,'owner',helpers,clock=lambda:next(ticks))
        self.assertFalse(result['cleanup_verified'])
        self.assertEqual(result['native_owned_members_after_cleanup'],-1)
        self.assertTrue(result['cleanup_errors'])


class FilesAndProductionBoundary(unittest.TestCase):
    def test_frozen_containment_code_is_checked_before_import(self):
        self.assertEqual(probe.verify_dependencies(),probe.DEPENDENCIES)
        with mock.patch.object(probe,'binding',return_value=dict(path='bad',bytes=1,sha256='0'*64)):
            with self.assertRaises(probe.StopProbeError):
                probe.verify_dependencies()

    def test_duplicate_nonfinite_and_oversized_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metadata'
            for raw in ('{"a":1,"a":2}','{"a":NaN}','{"a":1e999}','{"a":'+('1'*21)+'}',
                        '"'+('x'*4097)+'"'):
                path.write_text(raw,encoding='utf8')
                with self.subTest(size=len(raw)),self.assertRaises(probe.StopProbeError):
                    probe._strict_load(path,4096)

    def test_encoded_artifacts_count_all_files_and_reject_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            (output/'one').write_bytes(b'123');(output/'two').write_bytes(b'45')
            self.assertEqual(probe._encoded_bytes(output),5)
            info=types.SimpleNamespace(st_mode=0o120777,st_size=0)
            with mock.patch.object(Path,'lstat',return_value=info),self.assertRaises(probe.StopProbeError):
                probe._encoded_bytes(output)

    def test_exclusive_write_never_replaces_existing_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'proof.json'
            probe._write_exclusive(path,dict(original=True))
            before=path.read_bytes()
            with self.assertRaises(FileExistsError):
                probe._write_exclusive(path,dict(original=False))
            self.assertEqual(path.read_bytes(),before)

    def test_capture_self_bytes_fixed_point_and_existing_receipt_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);(output/'log').write_bytes(b'12345')
            value=capture()
            probe._seal_capture(value,output,'capture.json')
            self.assertEqual(value['supervisor']['aggregate_encoded_bytes'],probe._encoded_bytes(output))
            before=(output/'capture.json').read_bytes()
            with self.assertRaises(FileExistsError):
                probe._seal_capture(copy.deepcopy(value),output,'capture.json')
            self.assertEqual((output/'capture.json').read_bytes(),before)

    def test_production_stop_rejects_fixture_target_before_launch(self):
        context=admission.fixture_context()
        target=admission.fixture_bundle(context,1790000000)['proofs']['target']
        with mock.patch.object(probe,'supervise_owned_worker') as run:
            with self.assertRaises(probe.StopProbeError):
                probe.run_stop_proof('wall',target,context,ROOT/'logs')
            run.assert_not_called()

    def test_current_target_host_boot_helper_tuple_is_joined(self):
        context=admission.fixture_context()
        now=1790000000
        target=admission.fixture_bundle(context,now)['proofs']['target']
        target['fixture_only']=False
        raw={key:value for key,value in target.items() if key!='raw_capture'}
        raw['schema']='development_sampling_admission_raw_capture_v1'
        host=types.SimpleNamespace(current_host_boot_identity=lambda:(target['identity']['host_id'],
            target['identity']['boot_id']))
        # This is a pure interface stub; no real target or host is admitted.
        with mock.patch.object(probe,'_admission',return_value=admission),\
             mock.patch.object(admission,'verify_binding'),\
             mock.patch.object(admission,'strict_json',return_value=raw),\
             mock.patch.object(probe.importlib,'import_module',return_value=host):
            self.assertEqual(probe.validate_target_seed(target,context,now_epoch=now),
                (admission.utc_epoch(target['issued_utc']),admission.utc_epoch(target['expires_utc'])))
            for pair in [('0'*64,target['identity']['boot_id']),
                         (target['identity']['host_id'],'00000000-0000-0000-0000-000000000000')]:
                host.current_host_boot_identity=lambda pair=pair:pair
                with self.subTest(pair=pair),self.assertRaises(probe.StopProbeError):
                    probe.validate_target_seed(target,context,now_epoch=now)

    def test_production_cli_refuses_noncanonical_target_path_before_reads(self):
        with mock.patch.object(admission,'strict_json') as read:
            with self.assertRaises(probe.StopProbeError):
                probe.main(['--production-stop','wall','--target-proof','other.json',
                            '--request','some.json','--output','some-output'])
            read.assert_not_called()

    def test_worker_mode_without_owned_environment_refuses_before_payload(self):
        with mock.patch.dict(os.environ,{},clear=True),mock.patch.object(probe.time,'sleep') as sleep:
            with self.assertRaises(probe.StopProbeError):
                probe._cpu_worker('rss')
            sleep.assert_not_called()


class ProductionPublicationControls(unittest.TestCase):
    def paths(self,directory):
        output=Path(directory)
        return output/'stop_capture.json',output/'stop.json'

    def publish(self,raw,proof,*,post_raw=lambda:None,post=lambda:None):
        return probe.publish_stop_pair(raw,proof,b'{"scope":"synthetic_raw"}\n',
            b'{"status":"SYNTHETIC_PASS_ONLY"}\n',post_raw_validate=post_raw,post_validate=post)

    def test_success_pair_is_exclusive_and_both_bytes_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            calls=[]
            self.publish(raw,proof,post_raw=lambda:calls.append('raw'),post=lambda:calls.append('final'))
            self.assertEqual(calls,['raw','final'])
            self.assertEqual(raw.read_bytes(),b'{"scope":"synthetic_raw"}\n')
            self.assertEqual(proof.read_bytes(),b'{"status":"SYNTHETIC_PASS_ONLY"}\n')

    def test_raw_fsync_failure_revokes_only_created_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            with mock.patch.object(probe.os,'fsync',side_effect=OSError('injected raw sync')):
                with self.assertRaises(OSError):self.publish(raw,proof)
            self.assertFalse(raw.exists());self.assertFalse(proof.exists())
            rejected=list(Path(directory).glob('*.rejected.*.json'))
            self.assertEqual(len(rejected),1)
            self.assertEqual(rejected[0].read_bytes(),b'{"scope":"synthetic_raw"}\n')

    def test_proof_fsync_failure_revokes_both_created_files(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            with mock.patch.object(probe.os,'fsync',side_effect=[None,OSError('injected proof sync')]):
                with self.assertRaises(OSError):self.publish(raw,proof)
            self.assertFalse(raw.exists());self.assertFalse(proof.exists())
            self.assertEqual(len(list(Path(directory).glob('*.rejected.*.json'))),2)

    def test_full_json_write_then_error_never_leaves_canonical_pass(self):
        original=Path.open
        class FailedWrite:
            def __init__(self,stream):self.stream=stream
            def __enter__(self):return self
            def __exit__(self,*args):self.stream.close()
            def fileno(self):return self.stream.fileno()
            def write(self,payload):
                self.stream.write(payload);self.stream.flush()
                raise OSError('injected complete JSON write failure')
        for selected in ('raw','proof'):
            with self.subTest(selected=selected),tempfile.TemporaryDirectory() as directory:
                raw,proof=self.paths(directory)
                bad=raw if selected=='raw' else proof
                def open_with_failure(path,*args,**kwargs):
                    stream=original(path,*args,**kwargs)
                    return FailedWrite(stream) if path==bad and args==('xb',) else stream
                with mock.patch.object(Path,'open',open_with_failure),self.assertRaises(OSError):
                    self.publish(raw,proof)
                self.assertFalse(raw.exists());self.assertFalse(proof.exists())
                self.assertEqual(len(list(Path(directory).glob('*.rejected.*.json'))),1 if selected=='raw' else 2)

    def test_raw_final_source_or_clock_failure_revokes_raw_before_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            def fail():raise probe.StopProbeError('source or target lifetime changed')
            with self.assertRaises(probe.StopProbeError):self.publish(raw,proof,post_raw=fail)
            self.assertFalse(raw.exists());self.assertFalse(proof.exists())
            self.assertEqual(len(list(Path(directory).glob('*.rejected.*.json'))),1)

    def test_parent_final_check_failure_revokes_both_and_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            def fail():raise probe.StopProbeError('parent raw/proof/source/clock check')
            with self.assertRaises(probe.StopProbeError):self.publish(raw,proof,post=fail)
            self.assertFalse(raw.exists());self.assertFalse(proof.exists())
            values=[p.read_bytes() for p in Path(directory).glob('*.rejected.*.json')]
            self.assertIn(b'{"status":"SYNTHETIC_PASS_ONLY"}\n',values)
            self.assertIn(b'{"scope":"synthetic_raw"}\n',values)

    def test_existing_raw_or_proof_is_never_changed(self):
        for selected in ('raw','proof'):
            with self.subTest(selected=selected),tempfile.TemporaryDirectory() as directory:
                raw,proof=self.paths(directory)
                existing=raw if selected=='raw' else proof
                existing.write_bytes(b'foreign existing bytes')
                with self.assertRaises(probe.StopProbeError):self.publish(raw,proof)
                self.assertEqual(existing.read_bytes(),b'foreign existing bytes')
                self.assertEqual(len(list(Path(directory).iterdir())),1)

    def test_foreign_replacement_inode_is_untouched_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            raw,proof=self.paths(directory)
            original_inode=Path(directory)/'original-producer-inode.json'
            def replace_then_fail():
                proof.rename(original_inode)
                proof.write_bytes(b'foreign replacement')
                raise probe.StopProbeError('replacement during final check')
            with self.assertRaises(probe.StopProbeError):self.publish(raw,proof,post=replace_then_fail)
            self.assertEqual(proof.read_bytes(),b'foreign replacement')
            self.assertEqual(original_inode.read_bytes(),b'{"status":"SYNTHETIC_PASS_ONLY"}\n')
            self.assertFalse(raw.exists())


    def test_keyboard_interrupt_at_raw_and_final_check_revokes_created_pair(self):
        for selected in ('raw', 'proof'):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as directory:
                raw, proof = self.paths(directory)
                def interrupt(): raise KeyboardInterrupt('synthetic publication interrupt')
                with self.assertRaises(KeyboardInterrupt):
                    self.publish(raw, proof, post_raw=interrupt if selected == 'raw' else lambda: None,
                        post=interrupt if selected == 'proof' else lambda: None)
                self.assertFalse(raw.exists()); self.assertFalse(proof.exists())
                rejected = [path.read_bytes() for path in Path(directory).glob('*.rejected.*.json')]
                self.assertEqual(len(rejected), 1 if selected == 'raw' else 2)
                self.assertIn(b'{"scope":"synthetic_raw"}\n', rejected)
                if selected == 'proof': self.assertIn(b'{"status":"SYNTHETIC_PASS_ONLY"}\n', rejected)

    def test_system_exit_at_raw_and_final_check_revokes_created_pair(self):
        for selected in ('raw', 'proof'):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as directory:
                raw, proof = self.paths(directory)
                def interrupt(): raise SystemExit(19)
                with self.assertRaises(SystemExit):
                    self.publish(raw, proof, post_raw=interrupt if selected == 'raw' else lambda: None,
                        post=interrupt if selected == 'proof' else lambda: None)
                self.assertFalse(raw.exists()); self.assertFalse(proof.exists())
                rejected = [path.read_bytes() for path in Path(directory).glob('*.rejected.*.json')]
                self.assertEqual(len(rejected), 1 if selected == 'raw' else 2)
                self.assertIn(b'{"scope":"synthetic_raw"}\n', rejected)
                if selected == 'proof': self.assertIn(b'{"status":"SYNTHETIC_PASS_ONLY"}\n', rejected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
