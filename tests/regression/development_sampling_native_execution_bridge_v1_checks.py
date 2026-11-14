"""E227 CPU controls: exact original baseline and explicit native handoff gaps."""
import copy
import hashlib
import functools
import json
import tempfile
import unittest
from pathlib import Path
from assets import development_sampling_native_execution_bridge_v1 as bridge

CASE_FACTS={}


def passed_case(method):
    @functools.wraps(method)
    def wrapped(self):
        result=method(self)
        CASE_FACTS[method.__name__]=dict(CPU_control_only=True,actual_authority=False,
            native_calls=0,gpu_calls=0,model_calls=0,can_launch=False,
            physical_resource_release_certified=False,
            real_saved_CPU_inputs_read=method.__name__ not in (
                'test_duplicate_or_nonfinite_json_is_rejected','test_raw_mutation_has_no_successful_return',
                'test_description_does_not_resolve_files_or_issue_authority',
                'test_arbitrary_absolute_history_pointer_is_rejected'))
        return result
    return wrapped


class NativeExecutionBridgeChecks(unittest.TestCase):
    def staged(self):
        return bridge.strict_json((bridge.ROOT/bridge.CPU_NAMESPACE/'staged_native_protocol_v1.json').read_bytes())

    @passed_case
    def test_original_cpu_baseline_resolves_without_native_copy(self):
        calls=[];capture=bridge.capture_cpu_baseline(self.staged(),check=lambda:calls.append(1))
        self.assertEqual(capture['binding'],bridge.BASELINE)
        self.assertEqual(len(capture['baseline']['protected_snapshots']),827)
        self.assertGreater(len(calls),3)
        self.assertEqual(capture['identity_provenance'],'CURRENT_E227_OBSERVATION_NOT_E226_SELF_IDENTITY')
        self.assertFalse(capture['can_launch'])
        history=bridge.verify_protected_history(capture,check=lambda:None)
        self.assertEqual((history['files'],history['bytes']),(827,36725134))

    @passed_case
    def test_native_baseline_copy_pointer_is_rejected_before_io(self):
        value=self.staged();value['preservation_baseline_binding']['path']=bridge.NATIVE_NAMESPACE+'/preservation_baseline_v1.json'
        calls=[]
        with self.assertRaises(ValueError):bridge.capture_cpu_baseline(value,check=lambda:calls.append(1))
        self.assertEqual(calls,[])

    @passed_case
    def test_bool_byte_count_cannot_replace_integer(self):
        value=self.staged();value['preservation_baseline_binding']['bytes']=True
        with self.assertRaises(ValueError):bridge.capture_cpu_baseline(value,check=lambda:self.fail('No IO'))

    @passed_case
    def test_frozen_identity_mutation_denies_current_capture(self):
        value=self.staged();capture=bridge.capture_cpu_baseline(value,check=lambda:None)
        bad=copy.deepcopy(capture['observed_identity']);bad['inode']+=1
        with self.assertRaises(ValueError):bridge.capture_cpu_baseline(value,check=lambda:None,expected_identity=bad)

    @passed_case
    def test_protected_declarations_typed_join_cannot_be_changed(self):
        capture=bridge.capture_cpu_baseline(self.staged(),check=lambda:None)
        bad=copy.deepcopy(capture['baseline']);bad['protected_files'][0]['bytes']=True
        with self.assertRaises(ValueError):bridge.validate_baseline(bad)

    @passed_case
    def test_duplicate_or_nonfinite_json_is_rejected(self):
        for raw in (b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":Infinity}'):
            with self.assertRaises(ValueError):bridge.strict_json(raw)

    @passed_case
    def test_raw_mutation_has_no_successful_return(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).absolute();file=root/'bound.json';file.write_bytes(b'original')
            bound=dict(path='bound.json',bytes=8,sha256=hashlib.sha256(b'original').hexdigest())
            file.write_bytes(b'changed!')
            with self.assertRaises(ValueError):bridge.read_bound(bound,root=root,check=lambda:None)

    @passed_case
    def test_first_budget_exception_identity_is_preserved(self):
        error=RuntimeError('first budget veto')
        def deny():raise error
        with self.assertRaises(RuntimeError) as caught:bridge.capture_cpu_baseline(self.staged(),check=deny)
        self.assertIs(caught.exception,error)

    @passed_case
    def test_all_current_handoff_gaps_are_reported_without_activation(self):
        staged=self.staged();payloads={}
        for bound in staged['current_reader_descriptor']['current_reader_contract']['current_canonical_bindings'].values():
            payloads[bound['path']]=(bridge.ROOT/bound['path']).read_bytes()
        result=bridge.audit_staged_entry(staged,payloads=payloads)
        self.assertEqual(result['status'],'BLOCKED_NATIVE_EXECUTION_HANDOFF')
        self.assertEqual(len(result['blocking_findings']),7)
        self.assertEqual(sum(r['code']=='UNCONDITIONAL_ENTRY_REJECTION' for r in result['blocking_findings']),4)
        self.assertEqual(result['blocking_findings'][-1]['code'],'BASELINE_NAMESPACE_BINDING_CONFLICT')
        self.assertFalse(result['resolver_integrated_into_frozen_native_actor'])
        self.assertFalse(result['can_launch'])

    @passed_case
    def test_actor_source_mutation_cannot_be_audited_as_original(self):
        staged=self.staged();bounds=staged['current_reader_descriptor']['current_reader_contract']['current_canonical_bindings']
        payloads={b['path']:(bridge.ROOT/b['path']).read_bytes() for b in bounds.values()}
        payloads[bounds['parent']['path']]+=b'\n'
        with self.assertRaises(ValueError):bridge.audit_staged_entry(staged,payloads=payloads)

    @passed_case
    def test_staged_authorization_bool_cannot_be_promoted(self):
        staged=self.staged();staged['native_execution_authorized']=True
        with self.assertRaises(ValueError):bridge.audit_staged_entry(staged,payloads={})

    @passed_case
    def test_description_does_not_resolve_files_or_issue_authority(self):
        value=bridge.describe()
        self.assertEqual(value['status'],'DESCRIBE_ONLY_NO_IO_NO_NATIVE')
        self.assertFalse(value['actor_activation_implemented']);self.assertFalse(value['can_launch'])

    @passed_case
    def test_arbitrary_absolute_history_pointer_is_rejected(self):
        bound=dict(path='C:\\untrusted\\python39.dll',bytes=4527096,sha256='0'*64)
        with self.assertRaises(ValueError):bridge.validate_binding(bound,historical=True)

    @passed_case
    def test_coordinated_actor_pointer_and_digest_mutation_is_rejected(self):
        staged=self.staged();bounds=staged['current_reader_descriptor']['current_reader_contract']['current_canonical_bindings']
        payloads={b['path']:(bridge.ROOT/b['path']).read_bytes() for b in bounds.values()}
        changed=payloads[bounds['parent']['path']]+b'\n';new_path='assets/untrusted_parent.py'
        bounds['parent']=dict(path=new_path,bytes=len(changed),sha256=hashlib.sha256(changed).hexdigest())
        payloads[new_path]=changed
        with self.assertRaises(ValueError):bridge.audit_staged_entry(staged,payloads=payloads)
