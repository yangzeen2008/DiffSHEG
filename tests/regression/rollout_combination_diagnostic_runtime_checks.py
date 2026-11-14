"""Bounded CPU-only E162 observation checks; no research weights or CUDA."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets import rollout_combination_diagnostic_runtime as runtime
from tests.regression.rollout_combination_gpu_runtime_checks import make_fixture
from utils.rollout_stage0_runtime import ResourceGuard, ResourceStop, execution_state_hash, nested_tensor_hash


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_v1/protocol.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DiagnosticRuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.forbidden_load = patch('torch.load', side_effect=AssertionError('Research checkpoint load is forbidden'))
        cls.forbidden_load.start()
        cls.cuda_init = patch('torch.cuda.init', side_effect=AssertionError('CUDA is forbidden'))
        cls.cuda_lazy = patch('torch.cuda._lazy_init', side_effect=AssertionError('CUDA is forbidden'))
        cls.cuda_init.start()
        cls.cuda_lazy.start()
        protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
        cls.scientific_bindings = protocol['source_bindings']
        if len(cls.scientific_bindings) != 86:
            raise AssertionError('E161 source binding count changed')
        for name, expected in cls.scientific_bindings.items():
            if digest(ROOT / name) != expected:
                raise AssertionError('E161 scientific source changed: ' + name)
        cls.historical_paths = [PROTOCOL, PROTOCOL.with_name('protocol.sha256'),
            ROOT / 'paper-workbench/records/2026-10-10-gpu-combination-target-execution.md',
            ROOT / 'logs/rollout_combination_remote_20261010/operations_manifest.json',
            ROOT / 'logs/rollout_combination_remote_20261010/operations_and_cpu_evidence_v1.zip',
            ROOT / 'logs/rollout_combination_remote_20261010/operations_manifest_v2.json',
            ROOT / 'logs/rollout_combination_remote_20261010/operations_and_cpu_evidence_v2.zip']
        cls.history = {str(path): digest(path) for path in cls.historical_paths}

    @classmethod
    def tearDownClass(cls):
        try:
            for name, expected in cls.scientific_bindings.items():
                if digest(ROOT / name) != expected:
                    raise AssertionError('E161 scientific source changed during CPU checks: ' + name)
            if cls.history != {str(path): digest(path) for path in cls.historical_paths}:
                raise AssertionError('E161 protocol/R006/operations history changed')
            if torch.cuda.is_initialized():
                raise AssertionError('CUDA initialized during CPU-only checks')
        finally:
            cls.cuda_lazy.stop()
            cls.cuda_init.stop()
            cls.forbidden_load.stop()

    def invoke(self, values, guard=None):
        model, optimizer, sampler, opt, bank, unit, budget = values
        return runtime.evaluate_combination_case(model, optimizer, sampler, opt, bank, unit, budget,
            guard or ResourceGuard(budget, opt.device), epoch=10, expected_adam_step=0,
            tolerances={'rtol': 1e-4, 'atol': 1e-6})

    def state(self, values):
        model, optimizer, _, opt, *_ = values
        return (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                execution_state_hash(model, opt.device))

    def test_success_cold_self_complete_math_counts_vjps_and_legacy_schema(self):
        cold = None
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode):
                values = make_fixture(mode)
                before = self.state(values)
                guard = ResourceGuard(values[-1], 'cpu')
                original_grad = torch.autograd.grad
                with patch('torch.autograd.grad', wraps=original_grad) as all_vjps, \
                        patch.object(runtime, '_vjp_cpu', wraps=runtime._vjp_cpu) as vjp:
                    report, generated, entry, raw = self.invoke(values, guard)
                self.assertEqual(vjp.call_count, 11)
                self.assertEqual(all_vjps.call_count, 27)  # 11 parameter + 16 frozen direct-ownership probes.
                self.assertEqual(guard.calls, runtime.FIELD_COUNTS[mode]['total'])
                self.assertEqual(report['schema'], runtime.REPORT_SCHEMA)
                self.assertEqual(raw['schema'], runtime.RAW_SCHEMA)
                self.assertEqual(report['state_observations']['before'], report['state_observations']['after'])
                self.assertTrue(report['state_unchanged'])
                self.assertEqual(before, self.state(values))
                self.assertTrue(all(p.grad is None for p in values[0].parameters()))
                self.assertLessEqual(guard.peak_gradient_bytes, report['raw_gradient_storage']['estimated_peak_bytes'])
                for stage in runtime.STAGES:
                    self.assertTrue(report['gradient_comparison'][stage]['matches'])
                    for row in report['gradient_comparison'][stage]['parameters']:
                        self.assertNotIn('reference_observation', row)
                for branch in ('combined', 'reference'):
                    for stage in runtime.STAGES:
                        vector = raw['gradients'][branch][stage]
                        self.assertIsNone(vector['unused'])
                        self.assertIsNotNone(vector['connected_zero'])
                        self.assertEqual(float(vector['connected_zero']), 0.)
                        self.assertTrue(all(g is None or g.device.type == 'cpu' and not g.requires_grad
                                            for g in vector.values()))
                if mode == 'cold_start':
                    self.assertIsNone(entry)
                    cold = generated
                else:
                    np.testing.assert_array_equal(entry, cold[:, 10:30])
                    np.testing.assert_array_equal(generated[:, :30], cold[:, 30:60])

    def test_joint_failure_exports_six_raw_vectors_and_both_outputs_without_more_work(self):
        values = make_fixture()
        before = self.state(values)
        guard = ResourceGuard(values[-1], 'cpu')
        compare = runtime._compare_diagnostic
        changed = False

        def perturb(named, expected, actual, tolerances, check, storage):
            nonlocal changed
            if not changed:
                name = next(name for name, value in expected.items() if value is not None and bool(torch.count_nonzero(value)))
                expected[name].add_(.1)  # CPU synthetic fault; no model/Adam or field computation.
                changed = True
            return compare(named, expected, actual, tolerances, check, storage)

        original_grad = torch.autograd.grad
        with patch.object(runtime, '_compare_diagnostic', side_effect=perturb), \
                patch('torch.autograd.grad', wraps=original_grad) as all_vjps, \
                patch.object(runtime, '_vjp_cpu', wraps=runtime._vjp_cpu) as vjp:
            with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                self.invoke(values, guard)
        failure = caught.exception
        report, raw, outputs = (failure.payload[key] for key in
                               ('diagnostic_report', 'raw_gradient_payload', 'outputs_by_path'))
        self.assertEqual(vjp.call_count, 11)
        self.assertEqual(all_vjps.call_count, 27)
        self.assertFalse(failure.resource_stopped)
        self.assertIs(report['resource_stopped'], False)
        self.assertEqual(guard.calls, 9600)
        self.assertEqual(report['status'], 'FAILED_DIAGNOSTIC')
        self.assertFalse(report['passed'])
        self.assertIn('tolerances are unchanged', failure.primary_error['message'])
        self.assertFalse(report['gates']['gradient.original_total']['matches'])
        self.assertTrue(all(g['evaluated'] for g in report['gates'].values()))
        self.assertTrue(report['gates']['state_unchanged']['matches'])
        self.assertTrue(report['gates']['field_counts_exact']['matches'])
        for branch in ('combined', 'reference'):
            self.assertTrue(outputs[branch]['completed'])
            self.assertIsNone(outputs[branch]['entry'])
            self.assertTrue(outputs[branch]['entry_is_none'])
            self.assertEqual(set(raw['gradients'][branch]), set(runtime.STAGES))
            for stage in runtime.STAGES:
                self.assertEqual(report['raw_availability'][branch][stage]['status'], 'available')
        failed_rows = [row for row in report['gradient_comparison']['original_total']['parameters'] if not row['matches']]
        self.assertTrue(failed_rows[0]['first_failing_coordinates'])
        json.dumps(report, allow_nan=False)
        self.assertEqual(before, self.state(values))

    def test_primary_error_survives_state_after_hash_error(self):
        values = make_fixture()
        state_hashes = runtime._state_hashes
        calls = 0

        def hashes(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ResourceStop('secondary state hash deadline')
            return state_hashes(*args)

        with patch.object(runtime, 'run_stage0_rollout_optimized', side_effect=ValueError('first executor error')), \
                patch.object(runtime, '_state_hashes', side_effect=hashes):
            with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                self.invoke(values)
        failure = caught.exception
        self.assertEqual(failure.primary_error['type'], 'ValueError')
        self.assertEqual(failure.primary_error['message'], 'first executor error')
        self.assertEqual(failure.secondary_errors[0]['message'], 'secondary state hash deadline')
        self.assertIs(failure.resource_stopped, True)
        self.assertIs(failure.payload['diagnostic_report']['resource_stopped'], True)
        self.assertFalse(failure.payload['diagnostic_report']['state_observations']['evaluated'])
        self.assertFalse(failure.payload['diagnostic_report']['gates']['state_unchanged']['matches'])

    def test_primary_error_survives_mutation_and_no_full_restore_is_claimed(self):
        values = make_fixture()
        parameter = next(values[0].parameters())
        before = parameter.detach().clone()

        def fail(*args, **kwargs):
            with torch.no_grad():
                parameter.add_(1.)
            raise ValueError('first mutation executor failure')

        with patch.object(runtime, 'run_stage0_rollout_optimized', side_effect=fail):
            with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                self.invoke(values)
        failure = caught.exception
        self.assertEqual(failure.primary_error['message'], 'first mutation executor failure')
        self.assertIn('without full parameter/Adam restore', failure.secondary_errors[0]['message'])
        self.assertFalse(failure.payload['diagnostic_report']['state_observations']['unchanged'])
        torch.testing.assert_close(parameter, before + 1.)

    def test_nonfinite_gradient_observation_is_not_dropped_or_repaired(self):
        values = make_fixture()
        parameter = next(values[0].parameters())

        def cfm(*args, **kwargs):
            return {'original_total': (parameter - parameter.detach()).sqrt().sum()}, {}

        with patch.object(runtime, 'cfm_diagnostic_losses', side_effect=cfm):
            with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                self.invoke(values)
        failure = caught.exception
        report = failure.payload['diagnostic_report']
        name = next(values[0].named_parameters())[0]
        gradient = failure.payload['raw_gradient_payload']['partial_gradients']['combined']['original_total'][name]
        self.assertFalse(bool(torch.isfinite(gradient).all()))
        self.assertEqual(report['anomalies'][0]['classification'], 'nonfinite')
        self.assertEqual(report['anomalies'][0]['nonfinite_coordinates'][0]['value'], '+inf')
        self.assertEqual(report['raw_availability']['combined']['original_total']['status'], 'partial')
        self.assertEqual(failure.payload['raw_gradient_payload']['gradients'], {})
        self.assertFalse(report['gates']['gradient.original_total']['evaluated'])
        json.dumps(report, allow_nan=False)

    def test_early_resource_stop_preserves_partial_counts_and_b0_state(self):
        values = make_fixture()
        before = self.state(values)

        class StopGuard(ResourceGuard):
            def before_forward(self):
                if self.stage == 'combined.vjp':
                    # Inject a smaller cap only after frozen preflight accepts
                    # the recipe, exercising the actual field_before rejection.
                    values[-1]['max_field_calls'] = 1603
                super().before_forward()

        guard = StopGuard(values[-1], 'cpu')
        with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
            self.invoke(values, guard)
        report = caught.exception.payload['diagnostic_report']
        self.assertEqual(caught.exception.primary_error['message'],
                         'Field-call cap reached before the next forward/recompute')
        self.assertEqual(guard.calls, 1603)
        self.assertEqual(report['field_call_phases']['combined.vjp'], 3)
        self.assertEqual(report['counts_actual']['total_field_calls'], 1603)
        self.assertFalse(report['gates']['field_counts_exact']['matches'])
        self.assertIs(caught.exception.resource_stopped, True)
        self.assertIs(report['resource_stopped'], True)
        guard.check()  # A later successful check cannot clear the earlier stop.
        self.assertEqual(before, self.state(values))

    def test_early_reference_endpoint_partial_is_never_a_complete_weighted_vector(self):
        values = make_fixture()

        class StopGuard(ResourceGuard):
            def before_forward(self):
                if self.stage == 'reference.vjp.' + runtime.COMPONENTS[0] and self.calls >= 3203:
                    raise ResourceStop('early reference endpoint stop')
                super().before_forward()

        guard = StopGuard(values[-1], 'cpu')
        with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
            self.invoke(values, guard)
        raw = caught.exception.payload['raw_gradient_payload']
        report = caught.exception.payload['diagnostic_report']
        self.assertEqual(guard.calls, 3203)
        self.assertEqual(set(raw['gradients']['reference']), {'original_total'})
        self.assertEqual(raw['partial_gradients']['reference']['rollout_weighted'], {})
        self.assertEqual(report['raw_availability']['reference']['rollout_weighted'],
                         {'status': 'partial', 'parameters_captured': 0, 'semantics': 'partial_accumulator'})
        self.assertFalse(report['gates']['gradient.rollout_weighted']['evaluated'])
        self.assertFalse(report['state_observations']['evaluated'])
        self.assertEqual(report['state_observations']['not_evaluated_reason'], 'resource_stop_no_recovery_hash')
        self.assertIs(caught.exception.resource_stopped, True)

    def test_failed_reference_endpoint_keeps_already_copied_nonfinite_cpu_observation(self):
        values = make_fixture()
        guard = ResourceGuard(values[-1], 'cpu')
        consume = runtime._vjp_cpu
        name, parameter = next(iter(values[0].named_parameters()))

        def nonfinite_reference(loss, named, check, storage, destination, diagnostic, counter):
            if counter == 'reference_rollout_parameter_vjps':
                loss = (parameter - parameter.detach()).sqrt().sum()
            return consume(loss, named, check, storage, destination, diagnostic, counter)

        with patch.object(runtime, '_vjp_cpu', side_effect=nonfinite_reference):
            with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                self.invoke(values, guard)
        failure = caught.exception
        raw, report = failure.payload['raw_gradient_payload'], failure.payload['diagnostic_report']
        component = runtime.COMPONENTS[0]
        observed = raw['endpoint_observations'][component][name]
        self.assertEqual(failure.primary_error['type'], 'FloatingPointError')
        self.assertTrue(torch.isposinf(observed).all())
        self.assertEqual(observed.device.type, 'cpu')
        self.assertFalse(observed.requires_grad)
        self.assertEqual(guard.calls, 3200)
        self.assertEqual(report['counts_actual']['reference_rollout_parameter_vjps'], 1)
        self.assertNotIn('rollout_weighted', raw['gradients']['reference'])
        self.assertEqual(raw['partial_gradients']['reference']['rollout_weighted'], {})
        self.assertIs(report['resource_stopped'], False)
        self.assertTrue(report['state_observations']['unchanged'])
        json.dumps(report, allow_nan=False)

    def test_three_stage_comparison_errors_are_observed_without_masking_or_resource_recovery(self):
        values = make_fixture()
        guard = ResourceGuard(values[-1], 'cpu')
        guard.stage = 'compare'
        storage = runtime.base._Storage(guard, 1 << 20)
        named = (('p', torch.nn.Parameter(torch.zeros(3))),)
        paths = {branch: {stage: {'p': torch.zeros(3)} for stage in runtime.STAGES}
                 for branch in ('combined', 'reference')}
        diagnostic = {'primary_error': None, 'secondary_errors': [], 'gradient_comparison': {},
                      'gates': {'gradient.' + stage: {'evaluated': False, 'matches': False} for stage in runtime.STAGES}}
        compare = runtime._compare_diagnostic
        calls = 0

        def fail_first(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError('first comparison identity error')
            return compare(*args)

        with patch.object(runtime, '_compare_diagnostic', side_effect=fail_first):
            runtime._compare_stages(named, paths, {'rtol': 1e-4, 'atol': 1e-6}, guard, storage, diagnostic)
        self.assertEqual(calls, 3)
        self.assertEqual(diagnostic['primary_error']['message'], 'first comparison identity error')
        self.assertEqual(set(diagnostic['gradient_comparison']), set(runtime.STAGES))
        self.assertFalse(diagnostic['gates']['gradient.original_total']['evaluated'])
        self.assertTrue(diagnostic['gates']['gradient.total']['matches'])
        with patch.object(runtime, '_compare_diagnostic', side_effect=ResourceStop('comparison cap')) as call:
            with self.assertRaises(ResourceStop):
                runtime._compare_stages(named, paths, {'rtol': 1e-4, 'atol': 1e-6}, guard, storage, diagnostic)
        self.assertEqual(call.call_count, 1)

    def test_preflight_no_recompute_no_checkpoint_no_cuda(self):
        for key, value in (('max_field_calls', 8800), ('cpu_gradient_storage_bytes', 1)):
            values = make_fixture()
            values[-1][key] = value
            with patch.object(runtime, 'run_stage0_rollout_optimized', side_effect=AssertionError('No rollout allowed')):
                with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
                    self.invoke(values)
            self.assertEqual(caught.exception.primary_error['type'], 'ResourceStop')
            self.assertIs(caught.exception.resource_stopped, True)
            self.assertIs(caught.exception.payload['diagnostic_report']['resource_stopped'], True)
            self.assertEqual(caught.exception.payload['diagnostic_report']['counts_actual']['total_field_calls'], 0)
            self.assertEqual(caught.exception.payload['raw_gradient_payload']['gradients'], {})
        self.assertFalse(torch.cuda.is_initialized())

    def test_none_zero_nonfinite_labels_and_frozen_coordinate_tolerance(self):
        self.assertEqual(runtime._gradient_info(None)['classification'], 'disconnected')
        self.assertEqual(runtime._gradient_info(torch.zeros(3))['classification'], 'connected_zero')
        observation = runtime._gradient_info(torch.tensor([float('nan'), float('inf'), float('-inf')]))
        self.assertEqual([row['value'] for row in observation['nonfinite_coordinates']], ['nan', '+inf', '-inf'])
        values = make_fixture()
        guard = ResourceGuard(values[-1], 'cpu')
        storage = runtime.base._Storage(guard, 1 << 20)
        named = (('p', torch.nn.Parameter(torch.zeros(3))),)
        for actual in (None, torch.tensor([0., 0., 1e-8]), torch.tensor([0., 0., .001])):
            summary = runtime._compare_diagnostic(named, {'p': torch.zeros(3)}, {'p': actual},
                                                  {'rtol': 1e-4, 'atol': 1e-6}, guard, storage)
            self.assertFalse(summary['matches'])
        with self.assertRaises(runtime.CombinationDiagnosticFailure) as caught:
            model, optimizer, sampler, opt, bank, unit, budget = values
            runtime.evaluate_combination_case(model, optimizer, sampler, opt, bank, unit, budget, guard,
                epoch=10, expected_adam_step=0, tolerances={'rtol': 1e-3, 'atol': 1e-6})
        self.assertIn('frozen dtype contract', caught.exception.primary_error['message'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
