"""Twelve independent producer IO controls; these are independent of the current 54-case catalog.

Only source/JSON metadata is read from the project. Public capture/build/stage
functions use scripted IO providers. No DLL load, payload decode, native API,
process, model, private registry patch, or historical test method is invoked.
"""
import ast
import base64
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import sys
import types
import unittest
from unittest import mock

from assets import development_sampling_native_protocol_producer_v5 as producer
from assets import development_sampling_current_native_protocol_v9 as compiler
from assets import development_sampling_native_reader_adapter_v7 as adapter
from assets import development_sampling_native_model_init_bootstrap_v19 as boot
from assets import probe_development_sampling_native_model_init_v19 as outer
from tests.regression import development_sampling_native_executor_integration_v4_checks as main_controls

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e237_native_entry_wiring_cpu_r2_20261012'
PRODUCER_CASE_FACTS = {}


def saved(case, **facts):
    PRODUCER_CASE_FACTS[case] = json.loads(json.dumps(dict(synthetic_only=True,
        producer_IO_CPU_only=True, current54_catalog_member=False, actual_authority=False,
        native_calls=0, gpu_queries=0, model_calls=0, arrays_decoded=False,
        material_payload_read=False, can_launch=False, **facts), allow_nan=False))


def identity(size):
    return dict(device=1, inode=2, size=size, mtime_ns=3, ctime_ns=4)


class CaptureFixture:
    def __init__(self):
        self.matrix = main_controls.MatrixFixture(); self.trace = []; self.checks = 0
        self.shell_raw = b'# synthetic subprocess source\n'; self.dll_raw = b'synthetic DLL bytes, never loaded'
        self.shell_path = 'C:/synthetic/subprocess.py'
        self.expected = dict(runtime_snapshot=copy.deepcopy(self.matrix.contract['runtime_snapshot']),
            stdlib_shell_source_snapshot=dict(binding=producer.binding(self.shell_path,self.shell_raw),
                identity=identity(len(self.shell_raw))),
            gpu_target_snapshot=dict(path=producer.DLL_PATH,identity=identity(len(self.dll_raw)),
                bytes=len(self.dll_raw),sha256=hashlib.sha256(self.dll_raw).hexdigest()),
            target_gpu=dict(gpu_name='SCRIPTED GPU POLICY',gpu_uuid='GPU-00000000-0000-0000-0000-000000000001'),
            material_profile=producer.material.trusted_profile())
        self.rows = [dict(role=item['role'],path=item['path'],exists=False,identity=None,
            size_matches=False,raw_hash_checked=False,error_type='FileNotFoundError')
            for item in self.expected['material_profile']['materials']]
        self.failures = {}; self.after_veto = None
    def leaf(self, name, value):
        self.trace.append(name)
        if name in self.failures: raise self.failures[name]
        return copy.deepcopy(value)
    def check(self):
        self.checks += 1
        if self.after_veto is not None and self.checks == self.after_veto[0]: raise self.after_veto[1]
    def read(self, path, maximum):
        name = 'shell_read' if str(path).replace('\\','/') == self.shell_path else 'nvml_file_read'
        raw = self.shell_raw if name == 'shell_read' else self.dll_raw
        return self.leaf(name,(raw,identity(len(raw))))
    def capture(self, **changes):
        kwargs = dict(check=self.check,environment={'COMSPEC':producer.SHELL},read_bound=self.read,
            runtime_capture=lambda profile:self.leaf('runtime_snapshot',self.expected['runtime_snapshot']),
            observe_directory=lambda path:self.leaf('debug_directory_identity',identity(0)),
            material_stat=lambda profile:self.leaf('material_stat_declarations',self.rows))
        kwargs.update(changes)
        return producer.capture_prelaunch_inputs(self.expected,**kwargs)


class BuildFixture:
    def __init__(self):
        self.matrix = main_controls.MatrixFixture()
        self.preflight = json.loads((OUT/'prelaunch_inputs_v1.json').read_bytes())
        self.template_raw = (ROOT/producer.TEMPLATE_PATH).read_bytes()
        self.bundle = dict(current_contract=copy.deepcopy(self.matrix.contract),
            control_receipt=copy.deepcopy(self.matrix.receipt),marker_raw=self.matrix.raw_marker,
            stderr_raw=self.matrix.rawstderr,stdout_raw=self.matrix.raw_stdout,
            protocol_binding=self.matrix.protocol_binding,stderr_binding=self.matrix.log_binding,
            stdout_binding=self.matrix.stdout_binding,marker_binding=self.matrix.marker_binding,
            source_review_raw=self.matrix.raw_peer,source_review_binding=self.matrix.peer_binding,
            operational_envelope=adapter.operational_envelope(self.matrix.contract),
            reader_source_binding=self.matrix.contract['current_canonical_bindings']['driver'],
            cpu_protocol_raw=(OUT/'protocol_v1.json').read_bytes(),
            current_preservation_baseline_raw=(OUT/'preservation_baseline_v1.json').read_bytes())
        self.bundle['operational_envelope']['current_preservation_baseline_binding']=copy.deepcopy(
            self.matrix.cpu_protocol['preservation_baseline_binding'])
        self.kwargs = dict(payloads=self.matrix.payloads,bindings=self.matrix.bindings,
            template_raw=self.template_raw,template_binding=producer.TEMPLATE_BINDING,
            preservation_baseline_binding=copy.deepcopy(producer.ORIGINAL_BASELINE_BINDING),
            current_preservation_baseline_binding=self.matrix.cpu_protocol['preservation_baseline_binding'],
            material_declaration_binding=self.matrix.cpu_protocol['material_declaration_binding'],
            control_interpreter=self.matrix.cpu_protocol['control_interpreter'],
            control_receipt_binding=producer.binding(producer.CPU_NAMESPACE+'/control_receipt_v1.json',
                producer.encoded(self.matrix.receipt)))
    def build(self, **kwargs):
        return producer.build_staged_protocol(self.bundle,self.preflight,**dict(self.kwargs,**kwargs))
    def rebind_cpu_protocol(self, value):
        """Rebind all scripted proof pointers, so scope negatives reach their actual verifier."""
        f=self.matrix;raw=producer.encoded(value)
        f.protocol_binding=producer.binding(producer.CPU_NAMESPACE+'/protocol_v1.json',raw)
        f.marker['protocol_binding']=copy.deepcopy(f.protocol_binding)
        f.peer['protocol_binding']=copy.deepcopy(f.protocol_binding)
        f.receipt['protocol_binding']=copy.deepcopy(f.protocol_binding)
        f.refresh_raw()
        self.bundle.update(cpu_protocol_raw=raw,protocol_binding=f.protocol_binding,
            control_receipt=copy.deepcopy(f.receipt),marker_raw=f.raw_marker,
            stderr_raw=f.rawstderr,stdout_raw=f.raw_stdout,stderr_binding=f.log_binding,
            stdout_binding=f.stdout_binding,marker_binding=f.marker_binding,
            source_review_raw=f.raw_peer,source_review_binding=f.peer_binding)
        self.kwargs['control_receipt_binding']=producer.binding(producer.CPU_NAMESPACE+'/control_receipt_v1.json',
            producer.encoded(f.receipt))


class StageFixture:
    """Actual stage and actual current collectors, with closed scripted leaves."""
    def __init__(self):
        self.build_fixture = BuildFixture(); f = self.build_fixture.matrix
        self.trace = []; self.outputs = {}; self.failure = None; self.failure_output = None
        self.protocol = copy.deepcopy(f.cpu_protocol)
        self.plan_raw = (OUT/'integration_plan_v1.json').read_bytes()
        self.plan = json.loads(self.plan_raw)
        self.preflight_raw = (OUT/'prelaunch_inputs_v1.json').read_bytes()
        self.declaration_raw = (OUT/'material_declaration_v1.json').read_bytes()
        c = dict(status='PASS',tests=54,fresh_tests=54,retained_tests=0,control_attempts=1,
            failures=0,errors=0,skipped=0,protocol_binding=f.protocol_binding,
            raw_log_binding=f.log_binding,raw_stdout_binding=f.stdout_binding,
            control_marker_binding=f.marker_binding,source_review_binding=f.peer_binding,
            current_contract_sha256=compiler.canonical_contract_sha256(f.contract),
            sources=copy.deepcopy(f.contract['sources']),exact_named_headers=True,
            case_facts_match_named_methods=True,case_facts={n.split(' ',1)[0]:{'scripted':True} for n in f.cases},
            native_protocol_producer_ready=True)
        for key in ('native_jobs_created','native_process_launches','native_worker_launches',
            'gpu_queries','model_calls','optimizer_updates','issued_live_capabilities'): c[key]=0
        for key in ('torch_imported','arrays_decoded','checkpoint_read','sealed_outputs_read',
            'physical_inputs_observed','default_execution_changed','actual_authority','can_launch',
            'native_activation_enabled','native_execution_authorized','real_native_completion_verified',
            'actor_loader_compatible','native_configuration_fresh_verified','physical_resource_release_certified',
            'current_adapter_controls_cover_complete_native_50'): c[key]=False
        self.control = c
        self.raws = dict(protocol_v1_json=(OUT/'protocol_v1.json').read_bytes())
        self.files = {'protocol_v1.json':self.raws['protocol_v1_json'],
            'integration_plan_v1.json':self.plan_raw,'prelaunch_inputs_v1.json':self.preflight_raw,
            'material_declaration_v1.json':self.declaration_raw,
            'preservation_baseline_v1.json':self.build_fixture.bundle['current_preservation_baseline_raw'],
            'controls_consumed_v1.json':f.raw_marker,'controls_stderr_v1.txt':f.rawstderr,
            'controls_stdout_v1.txt':f.raw_stdout,'source_peer_review_v1.json':f.raw_peer}
        self.rows = {r['binding']['path']:r for r in self.protocol['frozen_probe_sources']}
        self.readers = {}
        for module in (boot,outer):
            path = f.contract['current_canonical_bindings']['bootstrap' if module is boot else 'driver']['path']
            namespace = dict(module.__dict__)
            namespace.update(read_raw=self.reader_raw,read_source=self.reader_source)
            tree = ast.parse(f.payloads[path],filename=path)
            names = ('_capture_current_reader_evidence','_verify_current_reader_metadata','_read_current_reader_metadata')
            nodes = [copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)) for name in names]
            exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),namespace)
            self.readers[module] = namespace['_read_current_reader_metadata']
    def load(self, name):
        self.trace.append(('load',name))
        raw = producer.encoded(self.control) if name=='control_receipt_v1.json' else self.files[name]
        return compiler._json_review(raw),producer.binding(producer.CPU_NAMESPACE+'/'+name,raw)
    def reader_raw(self, path, maximum):
        name = Path(path).name; self.trace.append(('reader_raw',name))
        raw = producer.encoded(self.control) if name=='control_receipt_v1.json' else self.files[name]
        return raw,identity(len(raw))
    def reader_source(self, row):
        path=row['binding']['path'];self.trace.append(('reader_source',path))
        return self.build_fixture.matrix.payloads[path]
    def read(self, path, maximum):
        path = Path(path); name=path.name
        if str(path)==str(ROOT/producer.TEMPLATE_PATH):
            self.trace.append(('template',producer.TEMPLATE_PATH));return self.build_fixture.template_raw,identity(len(self.build_fixture.template_raw))
        relative=path.relative_to(ROOT).as_posix()
        if relative in self.rows:
            self.trace.append(('producer_source',relative))
            return self.build_fixture.matrix.payloads[relative],copy.deepcopy(self.rows[relative]['identity'])
        self.trace.append(('proof_raw',name))
        raw=self.files[name];return raw,identity(len(raw))
    def plain(self, path, directory=False):
        relative=Path(path).relative_to(ROOT).as_posix()
        self.trace.append(('producer_source',relative));return copy.deepcopy(self.rows[relative]['identity'])
    def lstat(self, path):
        self.trace.append(('exists',str(path)))
        if Path(path).parent==OUT and Path(path).name in self.outputs:return types.SimpleNamespace()
        raise FileNotFoundError(str(path))
    def publish(self, name, value):
        self.trace.append(('publish',name))
        if name==self.failure_output:raise self.failure
        raw=producer.encoded(value)
        self.outputs[name]=raw
        return producer.binding(producer.CPU_NAMESPACE+'/'+name,raw)
    def invoke(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(producer,'_load',side_effect=self.load))
            stack.enter_context(mock.patch.object(producer,'read_bound',side_effect=self.read))
            stack.enter_context(mock.patch.object(producer,'_plain',side_effect=self.plain))
            stack.enter_context(mock.patch.object(producer,'_publish',side_effect=self.publish))
            stack.enter_context(mock.patch.object(Path,'lstat',lambda path:self.lstat(path)))
            for module,function in self.readers.items():
                stack.enter_context(mock.patch.object(module,'_read_current_reader_metadata',function))
            return producer.stage_protocol()


class NativeProtocolProducerIOChecks(unittest.TestCase):
    def test_capture_closed_providers_preserve_original_operation_order_and_deferred_inputs(self):
        f=CaptureFixture();value=f.capture()
        self.assertEqual(f.trace,['runtime_snapshot','debug_directory_identity','shell_read','nvml_file_read','material_stat_declarations'])
        self.assertEqual(f.checks,10);self.assertEqual(value['origin'],'SCRIPTED_EXPLICIT_IO_PROVIDERS')
        self.assertFalse(value['target_gpu_freshly_queried']);self.assertFalse(value['material_raw_payload_read'])
        self.assertFalse(value['resource_ready']);self.assertEqual(len(value['material_stat_declarations']),16)
        saved(self._testMethodName,operation_order=f.trace,budget_observations=f.checks,declared_material_rows=16)

    def test_capture_parent_shell_observation_is_separate_from_canonical_child_declaration(self):
        f=CaptureFixture();observed=producer.SHELL.lower().replace('\\','/')
        value=f.capture(environment={'COMSPEC':observed,'PATH':'SCRIPTED ONLY'})
        self.assertEqual(value['observed_parent_comspec'],observed)
        self.assertEqual(value['closed_shell_environment'],{'COMSPEC':producer.SHELL})
        self.assertNotEqual(value['observed_parent_comspec'],value['declared_child_comspec'])
        f=CaptureFixture()
        with self.assertRaises(ValueError):f.capture(environment={'COMSPEC':'C:/wrong/cmd.exe'})
        self.assertEqual(f.trace,['runtime_snapshot'])
        f=CaptureFixture();f.expected['authority']=True
        with self.assertRaises(ValueError):f.capture()
        self.assertEqual(f.trace,[])
        saved(self._testMethodName,parent_observation_not_child_authority=True,wrong_parent_shell_prefix=['runtime_snapshot'])

    def test_capture_original_provider_error_preserves_completed_prefix_and_stops_later_IO(self):
        results=[]
        for stage,prefix in (('runtime_snapshot',[]),('shell_read',['runtime_snapshot','debug_directory_identity']),
            ('nvml_file_read',['runtime_snapshot','debug_directory_identity','shell_read'])):
            f=CaptureFixture();error=OSError(stage);f.failures[stage]=error
            with self.assertRaises(OSError) as caught:f.capture()
            self.assertIs(caught.exception,error)
            self.assertEqual(f.trace,prefix+[stage]);partial=error.prelaunch_partial
            self.assertEqual(list(partial['returned_before_veto']),prefix)
            self.assertFalse(partial['resource_ready']);json.dumps(partial,allow_nan=False)
            results.append(dict(stage=stage,returned_prefix=prefix,original_error_preserved=True))
        saved(self._testMethodName,failure_prefixes=results,no_repeated_provider_operations=True)

    def test_capture_after_budget_veto_keeps_returned_raw_metadata_without_raw_payload(self):
        f=CaptureFixture();error=RuntimeError('scripted after-shell veto');f.after_veto=(6,error)
        with self.assertRaises(RuntimeError) as caught:f.capture()
        self.assertIs(caught.exception,error);self.assertEqual(f.checks,6)
        self.assertEqual(f.trace,['runtime_snapshot','debug_directory_identity','shell_read'])
        shell=error.prelaunch_partial['returned_before_veto']['shell_read']
        self.assertEqual(shell[0],dict(bytes=len(f.shell_raw),sha256=hashlib.sha256(f.shell_raw).hexdigest(),raw_bytes_saved=False))
        self.assertEqual(shell[1],identity(len(f.shell_raw)));json.dumps(error.prelaunch_partial,allow_nan=False)
        saved(self._testMethodName,returned_before_veto=list(error.prelaunch_partial['returned_before_veto']),raw_payload_saved=False,repeated_reads=0)

    def test_capture_changed_raw_or_typed_identity_cannot_be_relabelled_original_custody(self):
        scenarios=[]
        for mode in ('shell_bytes','nvml_bytes','shell_bool_identity','directory_bool_identity'):
            f=CaptureFixture()
            if mode=='shell_bytes':f.shell_raw+=b'changed'
            elif mode=='nvml_bytes':f.dll_raw+=b'changed'
            elif mode=='shell_bool_identity':
                original=f.read
                def bad(path,maximum,original=original):
                    raw,ident=original(path,maximum);ident['device']=True;return raw,ident
                f.read=bad
            else:
                with self.assertRaises(ValueError):f.capture(observe_directory=lambda path:dict(identity(0),device=True))
                scenarios.append(mode);continue
            with self.assertRaises(ValueError):f.capture()
            self.assertNotIn('material_stat_declarations',f.trace);scenarios.append(mode)
        saved(self._testMethodName,raw_and_identity_negative_scenarios=scenarios,original_custody_not_inferred=True)

    def test_capture_sixteen_stat_declarations_never_grant_material_payload_custody(self):
        f=CaptureFixture();item=f.expected['material_profile']['materials'][0]
        f.rows[0]=dict(role=item['role'],path=item['path'],exists=True,identity=identity(item['bytes']+1),
            size_matches=False,raw_hash_checked=False,error_type=None)
        value=f.capture();self.assertFalse(value['material_stat_declarations'][0]['size_matches'])
        self.assertTrue(all(row['raw_hash_checked'] is False for row in value['material_stat_declarations']))
        f=CaptureFixture();f.rows[0]['raw_hash_checked']=True
        with self.assertRaises(ValueError):f.capture()
        f=CaptureFixture();f.rows.pop()
        with self.assertRaises(ValueError):f.capture()
        saved(self._testMethodName,stat_rows=16,missing_and_size_mismatch_remain_declarations=True,material_custody_token_issued=False)

    def test_builder_current_fifty_four_proof_emits_complete_six_evidence_flat_false_protocol(self):
        f=BuildFixture();value=f.build();descriptor=value['current_reader_descriptor']
        self.assertEqual(set(descriptor),{'current_reader_contract','reader_evidence','operational_envelope'})
        self.assertEqual(set(descriptor['reader_evidence']),adapter.PRODUCER_EVIDENCE_KEYS)
        self.assertEqual(descriptor['reader_evidence']['control_receipt_binding'],f.kwargs['control_receipt_binding'])
        self.assertEqual(value['control_tests'],54);self.assertEqual(value['fresh_control_tests'],54)
        self.assertEqual(value['retained_control_tests'],0);self.assertTrue(value['current_complete_CPU_controls_verified'])
        for key in ('native_execution_authorized','resource_ready','physical_inputs_observed','live_registration_verified'):
            self.assertIs(value[key],False)
        self.assertTrue({'owner','worker','query_handle','job_name','context'}.isdisjoint(value))
        self.assertEqual(value['preservation_baseline_binding'],producer.ORIGINAL_BASELINE_BINDING)
        self.assertEqual(value['current_preservation_baseline_binding'],
            f.matrix.cpu_protocol['preservation_baseline_binding'])
        reader=adapter.validate_reader_metadata(f.bundle,reader_role='outer_run',
            payloads=f.kwargs['payloads'],bindings=f.kwargs['bindings'])
        current=json.loads(f.bundle['current_preservation_baseline_raw'])
        self.assertTrue(reader['derived_scope_current_verified'])
        self.assertEqual(reader['current_preservation_scope_files'],len(current['protected_snapshots']))
        self.assertEqual(reader['current_preservation_scope_files'],
            f.matrix.cpu_protocol['preservation_scope_contract']['scope_files'])
        self.assertTrue(reader['current_preservation_scope_is_CPU_metadata_only'])
        prior=json.loads(base64.b64decode(
            f.matrix.cpu_protocol['preservation_scope_evidence']['prior_baseline_raw_base64'],validate=True))
        inherited_external=[row for row in prior['protected_snapshots']
            if PureWindowsPath(row['binding']['path']).is_absolute()]
        self.assertTrue(inherited_external)
        current_rows={row['binding']['path']:row for row in current['protected_snapshots']}
        self.assertTrue(all(current_rows[row['binding']['path']]==row for row in inherited_external))
        saved(self._testMethodName,descriptor_evidence_fields=sorted(descriptor['reader_evidence']),fresh_current_CPU_catalog=54,
            inherited_windows_absolute_rows_preserved_exactly=len(inherited_external),
            derived_scope_files=reader['current_preservation_scope_files'],live_context_fabricated=False)

    def test_builder_rejects_historical_counts_current_source_tamper_and_wrong_template_binding(self):
        rejected=[]
        for mode in ('old32','retained42','source_tamper','template_raw','control_pointer',
            'current_baseline_raw','current_baseline_pointer'):
            f=BuildFixture()
            if mode=='old32':f.bundle['control_receipt']['tests']=32
            elif mode=='retained42':f.bundle['control_receipt']['retained_tests']=42
            elif mode=='source_tamper':f.kwargs['payloads'][main_controls.BOOT]+=b'\n'
            elif mode=='template_raw':f.kwargs['template_raw']+=b'\n'
            elif mode=='control_pointer':f.kwargs['control_receipt_binding']=dict(
                f.kwargs['control_receipt_binding'],path='logs/old/control_receipt_v1.json')
            elif mode=='current_baseline_raw':f.bundle['current_preservation_baseline_raw']+=b'changed'
            else:f.kwargs['current_preservation_baseline_binding']=dict(
                f.kwargs['current_preservation_baseline_binding'],path='logs/old/preservation_baseline_v1.json')
            with self.assertRaises(ValueError):f.build()
            rejected.append(mode)
        scope_rejected=[]
        for mode in ('scope_count','scope_manifest','prior_final_raw','prior_artifact_omitted',
                'prior_record_identity','prior_final_pointer','current_scope_extra_row',
                'current_scope_docswap','inherited_absolute_identity','scope_physical_flag_alias',
                'scope_native_flag_alias','unknown_windows_history_expansion'):
            f=BuildFixture();cpu=json.loads(f.bundle['cpu_protocol_raw'])
            if mode=='scope_count':cpu['preservation_scope_contract']['scope_files']-=1
            elif mode=='scope_manifest':cpu['preservation_scope_contract']['manifest_sha256']='0'*64
            elif mode=='prior_final_raw':cpu['preservation_scope_evidence']['prior_final_raw_base64']='e30='
            elif mode=='prior_artifact_omitted':cpu['preservation_scope_evidence']['prior_artifact_snapshots'].pop()
            elif mode=='prior_record_identity':
                cpu['preservation_scope_evidence']['prior_record_snapshot']['identity']['inode']+=1
            elif mode=='prior_final_pointer':cpu['prior_final_binding']['sha256']='0'*64
            elif mode=='scope_physical_flag_alias':cpu['preservation_scope_contract']['physical_custody_verified']=0
            elif mode=='scope_native_flag_alias':cpu['preservation_scope_contract']['native_authority']=0
            else:
                baseline=json.loads(f.bundle['current_preservation_baseline_raw'])
                if mode in ('current_scope_extra_row','unknown_windows_history_expansion'):
                    new=copy.deepcopy(baseline['protected_snapshots'][-1])
                    new['binding']['path']='zz_extra_unrepresented_history.py' if mode=='current_scope_extra_row' \
                        else r'Z:\unrepresented\extra.py'
                    baseline['protected_snapshots'].append(new)
                    baseline['protected_snapshots'].sort(key=lambda row:row['binding']['path'])
                    baseline['protected_files']=[copy.deepcopy(row['binding']) for row in baseline['protected_snapshots']]
                elif mode=='current_scope_docswap':
                    docs=baseline['mutable_workbench_before'];docs[0],docs[1]=docs[1],docs[0]
                else:
                    external=next(row for row in baseline['protected_snapshots']
                        if PureWindowsPath(row['binding']['path']).is_absolute())
                    external['identity']['inode']+=1
                raw=producer.encoded(baseline)
                bound=producer.binding(producer.CPU_NAMESPACE+'/preservation_baseline_v1.json',raw)
                f.bundle['current_preservation_baseline_raw']=raw
                f.bundle['operational_envelope']['current_preservation_baseline_binding']=copy.deepcopy(bound)
                f.kwargs['current_preservation_baseline_binding']=copy.deepcopy(bound)
                cpu['preservation_baseline_binding']=copy.deepcopy(bound)
            f.rebind_cpu_protocol(cpu)
            original_verify=adapter.preservation_scope.verify_scope
            with mock.patch.object(adapter.preservation_scope,'verify_scope',wraps=original_verify) as invoked:
                with self.assertRaises(ValueError) as caught:f.build()
                self.assertEqual(invoked.call_count,1)
            scope_rejected.append(dict(mode=mode,scope_verifier_invocations=invoked.call_count,
                error_type=type(caught.exception).__name__,error_message=str(caught.exception)))
        saved(self._testMethodName,blocked_evidence_scenarios=rejected,
            scope_provenance_negative_cases=scope_rejected,scope_negatives_rebound_to_reach_verifier=True,
            historical_cases_not_current_fresh=True)

    def test_builder_preserves_original_policies_and_rejects_authority_or_extra_fresh_claims(self):
        f=BuildFixture();value=f.build();old=json.loads(f.template_raw)
        for key in producer.ORIGINAL_FIELDS:self.assertEqual(value[key],old[key])
        contract=f.matrix.contract
        for key in ('caps','diagnostic_caps','outer_watchdog','model_init','phase_contract','export_observation_policy'):
            self.assertEqual(value[key],contract[key])
        for mutation in (dict(native_authority_issued=True),dict(physical_inputs_observed=True),dict(undeclared_fresh_GPU=True)):
            f=BuildFixture();f.preflight.update(mutation)
            with self.assertRaises(ValueError):f.build()
        saved(self._testMethodName,original_policies_preserved=list(producer.ORIGINAL_FIELDS),owner900_init240_outer270_cleanup2_unrelaxed=True)

    def test_stage_actual_four_current_reader_bodies_follow_marker_and_selected_recapture_once(self):
        f=StageFixture();value=f.invoke()
        self.assertEqual(value['status'],'PREPARED_CURRENT_NATIVE_PROTOCOL_STAGED')
        self.assertEqual(set(value['reader_results']),set(adapter.READER_ROLES))
        self.assertTrue(all(row['current_complete_CPU_controls_verified'] is True and row['can_launch'] is False
            for row in value['reader_results'].values()))
        self.assertTrue(all(row['current_preservation_baseline_CPU_raw_join_verified'] is True
            for row in value['reader_results'].values()))
        marker=f.trace.index(('publish','stage_protocol_consumed_v1.json'))
        first_source=next(i for i,row in enumerate(f.trace) if row[0]=='producer_source')
        self.assertLess(marker,first_source)
        self.assertEqual(sum(row[0]=='producer_source' for row in f.trace),len(f.rows))
        self.assertEqual(sum(row[0]=='reader_source' for row in f.trace),4*len(f.rows))
        self.assertEqual(sum(row[0]=='reader_raw' for row in f.trace),28)
        self.assertEqual(set(f.outputs),{'stage_protocol_consumed_v1.json','staged_native_protocol_v1.json'})
        saved(self._testMethodName,actual_current_reader_roles=sorted(value['reader_results']),producer_source_reads=len(f.rows),reader_source_reads=4*len(f.rows),raw_reader_evidence_reads=28,marker_before_recapture=True,
            current_baseline_raw_CPU_join_verified=True)

    def test_stage_failed_original_control_or_reader_keeps_first_error_and_consumed_attempt(self):
        f=StageFixture();f.control['retained_tests']=42
        with self.assertRaises(ValueError):f.invoke()
        self.assertEqual(set(f.outputs),{'stage_protocol_consumed_v1.json'})
        self.assertEqual(sum(row[0]=='reader_raw' for row in f.trace),0)
        f=StageFixture();error=OSError('scripted current reader IO failure')
        original=f.readers[boot]
        def reader(protocol,*,reader_role):
            if reader_role=='worker_registration':raise error
            return original(protocol,reader_role=reader_role)
        f.readers[boot]=reader
        with self.assertRaises(OSError) as caught:f.invoke()
        self.assertIs(caught.exception,error)
        self.assertEqual(set(f.outputs),{'stage_protocol_consumed_v1.json'})
        prefix=list(f.trace)
        with self.assertRaises(ValueError):f.invoke()
        self.assertEqual(f.trace[len(prefix):],[('exists',str(OUT/'stage_protocol_consumed_v1.json'))])
        saved(self._testMethodName,failed_stage_marker_preserved=True,original_reader_error_identity=True,repeat_raw_or_source_capture=0,repeat_existence_checks=1)

    def test_stage_final_publication_failure_is_not_retried_and_default_paths_have_no_IO(self):
        f=StageFixture();error=OSError('scripted final publication failure')
        f.failure_output='staged_native_protocol_v1.json';f.failure=error
        with self.assertRaises(OSError) as caught:f.invoke()
        self.assertIs(caught.exception,error);self.assertEqual(set(f.outputs),{'stage_protocol_consumed_v1.json'})
        self.assertEqual(f.trace.count(('publish','staged_native_protocol_v1.json')),1)
        from assets import development_sampling_export_size_v2 as export
        stream=mock.MagicMock();stream.__enter__.return_value=stream;stream.write.side_effect=lambda raw:len(raw)
        stream.fileno.return_value=123;fsync_error=OSError('scripted fsync failure')
        with mock.patch.object(Path,'open',return_value=stream),mock.patch.object(export,'export_bytes',return_value=0),mock.patch.object(producer.os,'fsync',side_effect=fsync_error):
            with self.assertRaises(OSError) as caught:producer._publish('staged_native_protocol_v1.json',{'scripted':True})
        self.assertIs(caught.exception,fsync_error);self.assertEqual(stream.write.call_count,1);self.assertEqual(stream.flush.call_count,1)
        for args,status in (([],0),(['--describe'],0),(['--unknown'],2)):
            with mock.patch.object(producer,'stage_protocol',side_effect=AssertionError('No automatic stage')),mock.patch.object(producer,'read_bound',side_effect=AssertionError('No default IO')),mock.patch.object(sys,'argv',['producer']+args),redirect_stdout(io.StringIO()):
                self.assertEqual(producer.main(),status)
        saved(self._testMethodName,final_publish_attempts=1,fsync_error_preserved=True,publication_success_unknown_after_fsync_error=True,default_paths_NO_IO=True)
