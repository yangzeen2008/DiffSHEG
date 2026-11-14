"""Meaningful negative controls for the frozen metadata-only sampling entry."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import prepare_development_sampling_v1 as contract


class ContractControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=contract.strict_json(ROOT/contract.LOG_REL/'protocol_v2.json')

    def rejected(self,change):
        plan=copy.deepcopy(self.plan);change(plan)
        with self.assertRaises(contract.PreparationError):contract.validate_protocol(plan)

    def test_default_is_metadata_only(self):
        self.assertEqual(contract.validate_protocol(self.plan),self.plan)
        self.assertNotIn('numpy',sys.modules)
        self.assertNotIn('torch',sys.modules)
        self.assertFalse((ROOT/contract.OUT_REL).exists())

    def test_execution_boolean_cannot_be_upgraded(self):
        self.rejected(lambda p:p.update(execution_ready=True))

    def test_actual_execute_refusal_precedes_missing_protocol_and_imports(self):
        result=subprocess.run([sys.executable,'-B',str(ROOT/'assets/prepare_development_sampling_v1.py'),
            '--execute','--protocol','deliberately_missing_protocol.json'],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Real GPU entry is not admitted',result.stderr)
        self.assertNotIn('FileNotFoundError',result.stderr)

    def test_numeric_speaker_cannot_be_bool(self):
        self.rejected(lambda p:p['clips'][0].update(speaker=False))

    def test_launcher_and_actual_descendant_pid_can_differ(self):
        proto={'inputs':{'bank':{'path':'bank.npz'}}};stamp={'sha256':'fixture'}
        adapter=dict(status='CPU_BANK_ADAPTER_VERIFIED_REQUIRES_PARENT_CLEANUP',schema=contract.SCHEMA,
            bank=proto['inputs']['bank'],protocol=stamp,nonce='fixture-nonce',worker_pid=202)
        sup=dict(completed=True,cleanup_verified=True,nonce='fixture-nonce',worker_pid=101,
            native_owned_members_after_cleanup=0,remaining_running=[],remaining_zombie=[],
            owned_identities=[dict(pid=101,create_time=1.0),dict(pid=202,create_time=2.0)])
        contract.validate_owned_adapter(adapter,sup,stamp,proto)
        for changes in [dict(worker_pid=303),dict(worker_pid=True),dict(nonce='wrong')]:
            with self.subTest(changes=changes),self.assertRaises(contract.PreparationError):
                contract.validate_owned_adapter(dict(adapter,**changes),sup,stamp,proto)

    def test_owned_terminal_state_and_creation_time_required(self):
        proto={'inputs':{'bank':{'path':'bank.npz'}}};stamp={'sha256':'fixture'}
        adapter=dict(status='CPU_BANK_ADAPTER_VERIFIED_REQUIRES_PARENT_CLEANUP',schema=contract.SCHEMA,
            bank=proto['inputs']['bank'],protocol=stamp,nonce='fixture-nonce',worker_pid=202)
        sup=dict(completed=True,cleanup_verified=True,nonce='fixture-nonce',native_owned_members_after_cleanup=0,
            remaining_running=[],remaining_zombie=[],owned_identities=[dict(pid=202,create_time=2.0)])
        for changes in [dict(cleanup_verified=False),dict(native_owned_members_after_cleanup=1),
                        dict(owned_identities=[dict(pid=202,create_time=float('nan'))])]:
            with self.subTest(changes=changes),self.assertRaises(contract.PreparationError):
                contract.validate_owned_adapter(adapter,dict(sup,**changes),stamp,proto)

    def test_numeric_zero_does_not_become_false_scope(self):
        self.rejected(lambda p:p['scope'].update(training_authorized=0))

    def test_bool_cannot_be_rss_budget(self):
        self.rejected(lambda p:p['cpu_caps'].update(rss_bytes=True))

    def test_quality_policy_cannot_grant_generalization(self):
        self.rejected(lambda p:p['quality_policy'].update(generalization_claim=True))

    def test_gt_tolerance_cannot_be_quality_margin(self):
        self.rejected(lambda p:p['quality_policy'].update(numerical_quality_margin=1e-4))

    def test_prior_seal_cannot_be_replaced(self):
        self.rejected(lambda p:p['prior'].update(sha256='0'*64))

    def test_selected_source_order_cannot_change(self):
        self.rejected(lambda p:p['clips'].reverse())

    def test_source_whitelist_cannot_expand(self):
        self.rejected(lambda p:p['source_bindings'].update(extra=p['prior']))

    def test_bank_binding_cannot_point_at_prediction(self):
        self.rejected(lambda p:p['inputs']['bank'].update(path='archives/predictions.npz'))

    def test_scope_extra_field_rejected(self):
        self.rejected(lambda p:p['scope'].update(quality_pass=True))

    def test_unknown_protocol_field_rejected(self):
        self.rejected(lambda p:p.update(auto_retry=True))

    def test_field_call_budget_cannot_expand(self):
        self.rejected(lambda p:p['resource_caps'].update(field_calls=10001))

    def test_gt_prefix_cannot_be_enabled(self):
        self.rejected(lambda p:p['spec'].update(gt_prefix=True))

    def test_timing_call_count_cannot_omit_replay(self):
        self.rejected(lambda p:p['mode_counts']['timing'].update(field_calls=5100))

    def test_path_traversal_and_absolute_windows_paths_rejected(self):
        for value in ['../outside.json','C:/outside.json','safe/../outside.json','safe\\outside.json']:
            with self.subTest(value=value),self.assertRaises(contract.PreparationError):contract.confined(value)

    def test_typed_binding_rejects_bool_size(self):
        item=dict(self.plan['prior'],bytes=True)
        with self.assertRaises(contract.PreparationError):contract.verify(item)

    def test_duplicate_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.json'
            for value in ['{"x":1,"x":2}','{"x":NaN}','{"x":Infinity}','{"x":1e999}']:
                path.write_text(value,encoding='utf8')
                with self.subTest(value=value),self.assertRaises(contract.PreparationError):contract.strict_json(path)


if __name__=='__main__':unittest.main(verbosity=2)
