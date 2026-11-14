"""Negative controls for the new CPU-only VJP path design contract."""
from copy import deepcopy
import unittest

from assets.rollout_vjp_path_plan_contract import validate_plan


class PlanChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        cls.plan = json.loads((Path(__file__).resolve().parents[2] /
            'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_vjp_path_cpu_v1/protocol.json'
            ).read_text(encoding='utf-8'))

    def test_cpu_contract_positive_is_not_gpu_authorization(self):
        result = validate_plan(self.plan)
        self.assertTrue(result['valid'])
        self.assertFalse(result['gpu_execution_authorized'])

    def test_execution_or_science_promotion_rejects(self):
        for field in ('gpu_execution_authorized', 'training_authorized', 'accepted', 'scientific_passed',
                      'automatic_retry_or_extension', 'executable_gpu_runner_present'):
            with self.subTest(field=field):
                plan = deepcopy(self.plan); plan[field] = True
                with self.assertRaises(ValueError): validate_plan(plan)

    def test_scope_and_tolerance_changes_reject(self):
        for mutation in ('schema', 'gate', 'coverage', 'coefficient', 'order', 'operator'):
            with self.subTest(mutation=mutation):
                plan = deepcopy(self.plan)
                if mutation == 'schema': plan['schema'] = 'unknown'
                if mutation == 'gate': plan['comparison_gate']['atol_float32'] = 1e-3
                if mutation == 'coverage': plan['inherited_e163_coverage']['parameters'] = 551
                if mutation == 'coefficient': plan['coefficient'] = .25
                if mutation == 'order': plan['component_order'].reverse()
                if mutation == 'operator': plan['unique_operator_root_cause'] = 'identified'
                with self.assertRaises(ValueError): validate_plan(plan)

    def test_missing_binding_or_escape_rejects(self):
        plan = deepcopy(self.plan); plan['input_bindings'] = {}
        with self.assertRaises(ValueError): validate_plan(plan)
        plan = deepcopy(self.plan); plan['input_bindings']['../escape'] = {'sha256': 'a'*64, 'bytes': 1}
        with self.assertRaises(ValueError): validate_plan(plan)

    def test_call_vjp_budget_or_optimizer_drift_rejects(self):
        for field in ('field_calls', 'parameter_vjps', 'wall_seconds', 'export_bytes'):
            with self.subTest(field=field):
                plan = deepcopy(self.plan); plan['proposed_gpu_stages'][1]['budget'][field] += 1
                with self.assertRaises(ValueError): validate_plan(plan)
        plan = deepcopy(self.plan); plan['proposed_gpu_stages'][1]['optimizer_instantiated'] = True
        with self.assertRaises(ValueError): validate_plan(plan)

    def test_unknown_topology_or_resource_stop_export_rejects(self):
        for field in ('none_zero_missing_topology_distinct', 'sticky_resource_stop',
                      'no_export_after_resource_stop', 'owned_process_hard_deadline'):
            with self.subTest(field=field):
                plan = deepcopy(self.plan); plan['required_future_executor_controls'][field] = False
                with self.assertRaises(ValueError): validate_plan(plan)

    def test_missing_native_cotangent_or_full_parameter_controls_rejects(self):
        plan = deepcopy(self.plan)
        plan['proposed_gpu_stages'][1]['native_incoming_cotangent_observation']['hook_returns_none'] = False
        with self.assertRaises(ValueError): validate_plan(plan)
        for field in ('repeat_parameters_full_coverage_required', 'repeat_parameter_bitwise_required_for_attribution',
                      'native_injected_full_coverage_required',
                      'comparison_failures_block_attribution'):
            with self.subTest(field=field):
                plan = deepcopy(self.plan); plan['proposed_gpu_stages'][1][field] = False
                with self.assertRaises(ValueError): validate_plan(plan)


if __name__ == '__main__':
    unittest.main()
