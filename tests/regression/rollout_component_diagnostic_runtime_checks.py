"""CPU synthetic endpoint hooks; no research checkpoint/CUDA/server execution."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets import rollout_combination_diagnostic_runtime as frozen
from assets import rollout_component_diagnostic_runtime as runtime
from tests.regression.rollout_combination_gpu_runtime_checks import make_fixture
from utils.rollout_stage0_runtime import ResourceGuard, ResourceStop, execution_state_hash, nested_tensor_hash


ROOT = Path(__file__).resolve().parents[2]


class ComponentDiagnosticRuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.no_load = patch('torch.load', side_effect=AssertionError('Research weights forbidden'))
        cls.no_cuda = patch('torch.cuda._lazy_init', side_effect=AssertionError('CUDA forbidden'))
        cls.no_init = patch('torch.cuda.init', side_effect=AssertionError('CUDA forbidden'))
        cls.no_load.start(); cls.no_cuda.start(); cls.no_init.start()
        protocol_dir = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
        original = json.loads((protocol_dir / 'rollout_combination_v1/protocol.json').read_text(encoding='utf-8'))
        diagnostic = json.loads((protocol_dir / 'rollout_combination_diagnostic_v1/protocol.json').read_text(encoding='utf-8'))
        cls.bindings = dict(original['source_bindings'], **diagnostic['additional_source_bindings'])
        if len(cls.bindings) != 97:
            raise AssertionError('Frozen 97 source bindings changed')
        cls.frozen_vjp = frozen._vjp_cpu
        cls.frozen_evaluate = frozen.evaluate_combination_case
        cls.shared_grad = torch.autograd.grad
        cls.shared_base_vjp = frozen.base._vjp_cpu
        cls.frozen_objectives = frozen.compute_rollout_objectives
        cls.assert_bound_sources()

    @classmethod
    def assert_bound_sources(cls):
        for relative, expected in cls.bindings.items():
            actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise AssertionError('Frozen source changed: ' + relative)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.assert_bound_sources()
            if (frozen._vjp_cpu is not cls.frozen_vjp or frozen.evaluate_combination_case is not cls.frozen_evaluate
                    or torch.autograd.grad is not cls.shared_grad or frozen.base._vjp_cpu is not cls.shared_base_vjp
                    or frozen.compute_rollout_objectives is not cls.frozen_objectives):
                raise AssertionError('Shared computational globals changed')
            if torch.cuda.is_initialized():
                raise AssertionError('CUDA initialized')
        finally:
            cls.no_load.stop(); cls.no_cuda.stop(); cls.no_init.stop()

    def invoke(self, values, callback, guard=None):
        model, optimizer, sampler, opt, bank, case, budget = values
        return runtime.evaluate_combination_case(model, optimizer, sampler, opt, bank, case, budget,
            guard or ResourceGuard(budget, opt.device), epoch=10, expected_adam_step=0,
            tolerances={'rtol': 1e-4, 'atol': 1e-6}, endpoint_observer=callback)

    def state(self, values):
        model, optimizer, _, opt, *_ = values
        return (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                execution_state_hash(model, opt.device))

    def test_cold_self_exact_math_counts_original_tuple_and_readonly_endpoint_views(self):
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode):
                values = make_fixture(mode)
                before = self.state(values)
                guard = ResourceGuard(values[-1], 'cpu')
                captured = []

                def observe(component, endpoint, *, parameters, check):
                    check()
                    self.assertEqual(component, frozen.COMPONENTS[len(captured)])
                    self.assertEqual(set(endpoint), {p['name'] for p in parameters})
                    self.assertIsNone(endpoint['unused'])
                    self.assertIsNotNone(endpoint['connected_zero'])
                    self.assertEqual(float(endpoint['connected_zero']), 0.)
                    with self.assertRaises(TypeError):
                        endpoint['missing'] = None
                    self.assertTrue(all(value is None or not value.flags.writeable for value in endpoint.values()))
                    # This synthetic fixture is tiny; only tests retain copies.
                    captured.append({name: None if value is None else value.copy() for name, value in endpoint.items()})
                    return {'component': component, 'synthetic_cpu_receipt': True}

                private = runtime._load_private_runtime()
                original_private_vjp = private._vjp_cpu
                original_objectives = private.compute_rollout_objectives
                actual_objective_inputs = []

                def observe_objective_input(prediction, target, **kwargs):
                    result = original_objectives(prediction, target, **kwargs)
                    history = kwargs.get('prediction_history')
                    actual_objective_inputs.append((prediction.detach().cpu().numpy().copy(),
                        None if history is None else history.detach().cpu().numpy().copy()))
                    return result

                private.compute_rollout_objectives = observe_objective_input
                with patch.object(runtime, '_load_private_runtime', return_value=private), \
                        patch('torch.autograd.grad', wraps=torch.autograd.grad) as gradients:
                    report, generated, entry, raw = self.invoke(values, observe, guard)
                self.assertIs(private._vjp_cpu, original_private_vjp)
                self.assertIs(private.compute_rollout_objectives, observe_objective_input)
                self.assertIs(frozen._vjp_cpu, type(self).frozen_vjp)
                self.assertEqual(gradients.call_count, 27)  # 11 parameter + 16 ownership probes.
                self.assertEqual(guard.calls, frozen.FIELD_COUNTS[mode]['total'])
                self.assertEqual(report['counts']['reference_rollout_parameter_vjps'], 8)
                self.assertEqual(report['counts']['combined_rollout_parameter_vjps'], 1)
                self.assertEqual(report['counts']['cfm_parameter_vjps_outside_guard'], 2)
                self.assertEqual(report['schema'], frozen.REPORT_SCHEMA)
                self.assertEqual(raw['schema'], frozen.RAW_SCHEMA)
                self.assertEqual(len(captured), 8)
                observation = raw['endpoint_observation_metadata']
                self.assertEqual(observation['parameter_vjp_invocations'], 11)
                self.assertEqual(len(observation['completed_components']), 8)
                self.assertEqual(observation['additional_parameter_vjps'], 0)
                self.assertEqual(observation['additional_field_calls'], 0)
                self.assertFalse(observation['resource_stopped'])
                self.assertFalse(observation['endpoint_arrays_retained_by_runtime'])
                self.assertEqual(before, self.state(values))
                self.assertTrue(all(parameter.grad is None for parameter in values[0].parameters()))
                for name, expected in raw['gradients']['reference']['rollout_weighted'].items():
                    if expected is None:
                        self.assertTrue(all(endpoint[name] is None for endpoint in captured))
                    else:
                        actual = None
                        for endpoint in captured:
                            value = endpoint[name]
                            if value is not None:
                                tensor = torch.from_numpy(value.copy())
                                if actual is None:
                                    actual = tensor.clone().mul_(.125)
                                else:
                                    actual.add_(tensor, alpha=.125)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for branch in ('combined', 'reference'):
                    self.assertEqual(set(raw['gradients'][branch]), set(frozen.STAGES))
                self.assertLessEqual(guard.peak_gradient_bytes, report['raw_gradient_storage']['estimated_peak_bytes'])
                self.assertEqual(guard.gradient_bytes, report['raw_gradient_storage_bytes'])
                self.assertEqual(entry is None, mode == 'cold_start')
                payload = raw['component_success_payload']
                self.assertIsNot(payload['raw_gradient_payload'], raw)
                self.assertNotIn('component_success_payload', payload['raw_gradient_payload'])
                self.assertEqual(len(actual_objective_inputs), 2)
                for index, branch in enumerate(('combined', 'reference')):
                    paired = payload['outputs_by_path'][branch]
                    np.testing.assert_array_equal(paired['generated'], actual_objective_inputs[index][0])
                    if mode == 'self_history':
                        np.testing.assert_array_equal(paired['entry'], actual_objective_inputs[index][1])
                    else:
                        self.assertIsNone(paired['entry'])
                    self.assertEqual(paired['observation_source'], 'ACTUAL_' + branch.upper() + '_OBJECTIVE_INPUT')
                self.assertFalse(np.shares_memory(payload['outputs_by_path']['combined']['generated'],
                                                 payload['outputs_by_path']['reference']['generated']))
                self.assertLessEqual(observation['additional_paired_output_bytes'], runtime.MAX_PAIRED_OBSERVATION_BYTES)
                self.assertEqual(payload['diagnostic_report']['counts_actual']['reference_rollout_parameter_vjps'], 8)

    def test_success_payload_stream_writer_full_twelve_maps_and_real_paired_outputs(self):
        from assets.rollout_component_evidence import ComponentEvidenceWriter, verify_component_evidence
        values = make_fixture()
        # The new artifact schema uses positive-dimensional production shapes.
        # Give this tiny scalar synthetic field equivalent singleton shapes
        # before taking any execution state, retaining Parameter/Adam identity.
        for parameter in values[0].parameters():
            if parameter.ndim == 0:
                with torch.no_grad():
                    parameter.set_(parameter.detach().reshape(1).clone())
                for key in ('exp_avg', 'exp_avg_sq'):
                    values[1].state[parameter][key] = values[1].state[parameter][key].reshape(1).clone()
        guard = ResourceGuard(values[-1], 'cpu')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'case'
            writer = ComponentEvidenceWriter(directory, protocol_sha256='a' * 64,
                parameters=runtime._parameters(tuple(values[0].named_parameters())), check=guard.check,
                max_bytes=1 << 20, stop_exception=ResourceStop)
            result = self.invoke(values, writer.observe, guard)
            writer.finish(result[3]['component_success_payload'])
            receipt = verify_component_evidence(directory / 'component_manifest.json', protocol_sha256='a' * 64,
                                                check=guard.check, expected_case=values[-2])
        self.assertEqual(receipt['physical_gradient_maps'], 12)
        self.assertTrue(receipt['artifact_integrity_valid'])
        self.assertEqual(receipt['observed_equivalence'], 'PASSED')
        self.assertEqual(receipt['claim_disagreements'], [])
        self.assertTrue(all(receipt['derived_total_worker_hashes_match'].values()))
        self.assertTrue(all(receipt['paired_bitwise_matches'].values()))
        self.assertFalse(receipt['scientific_passed'])
        self.assertFalse(receipt['training_authorized'])

    def test_failure_preserves_six_aggregate_maps_and_completed_endpoints(self):
        values = make_fixture()
        private = runtime._load_private_runtime()
        compare = private._compare_diagnostic
        observed = []

        def reject(*args):
            result = compare(*args)
            result['matches'] = False  # Synthetic comparison rejection only.
            return result

        def observe(component, endpoint, **kwargs):
            observed.append(component)
            return {'component': component}

        with patch.object(private, '_compare_diagnostic', side_effect=reject), \
                patch.object(runtime, '_load_private_runtime', return_value=private):
            with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
                self.invoke(values, observe)
        failure = caught.exception
        self.assertIsInstance(failure, frozen.CombinationDiagnosticFailure)
        self.assertFalse(failure.resource_stopped)
        self.assertIn('tolerances are unchanged', failure.primary_error['message'])
        self.assertEqual(observed, list(frozen.COMPONENTS))
        self.assertEqual(len(failure.payload['endpoint_observation_metadata']['completed_components']), 8)
        for branch in ('combined', 'reference'):
            self.assertEqual(set(failure.payload['raw_gradient_payload']['gradients'][branch]), set(frozen.STAGES))
        self.assertEqual(failure.payload['diagnostic_report']['counts_actual']['total_field_calls'], 9600)

    def test_observer_resource_stop_is_sticky_even_when_later_guard_passes(self):
        values = make_fixture()
        guard = ResourceGuard(values[-1], 'cpu')
        observed = []

        def stop(component, endpoint, *, parameters, check):
            observed.append(component)
            raise ResourceStop('synthetic observer deadline')

        with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
            self.invoke(values, stop, guard)
        failure = caught.exception
        guard.check()
        self.assertEqual(len(observed), 1)
        self.assertIs(failure.resource_stopped, True)
        self.assertIs(failure.payload['diagnostic_report']['resource_stopped'], True)
        self.assertIs(failure.payload['endpoint_observation_metadata']['resource_stopped'], True)
        self.assertEqual(failure.payload['endpoint_observation_metadata']['completed_components'], [])
        self.assertFalse(failure.payload['diagnostic_report']['state_observations']['evaluated'])
        self.assertEqual(failure.payload['diagnostic_report']['counts_actual']['reference_rollout_parameter_vjps'], 1)

    def test_readonly_write_failure_does_not_mutate_existing_gradients_or_shared_functions(self):
        values = make_fixture()
        before = self.state(values)
        private = runtime._load_private_runtime()
        original = private._vjp_cpu

        def mutate(component, endpoint, **kwargs):
            value = next(value for value in endpoint.values() if value is not None)
            value[...] = 123.
            return {}

        with patch.object(runtime, '_load_private_runtime', return_value=private):
            with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
                self.invoke(values, mutate)
        self.assertEqual(caught.exception.primary_error['type'], 'ValueError')
        self.assertIn('read-only', caught.exception.primary_error['message'])
        self.assertIs(private._vjp_cpu, original)
        self.assertIs(frozen._vjp_cpu, type(self).frozen_vjp)
        self.assertEqual(before, self.state(values))

    def test_bypassed_readonly_mutation_fails_closed_before_endpoint_accumulation(self):
        values = make_fixture()

        def mutate(component, endpoint, **kwargs):
            value = next(value for value in endpoint.values() if value is not None)
            value.flags.writeable = True
            value[...] += .1
            return {}

        with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
            self.invoke(values, mutate)
        failure = caught.exception
        self.assertIn('mutated the already obtained CPU gradient', failure.primary_error['message'])
        self.assertEqual(failure.payload['endpoint_observation_metadata']['completed_components'], [])
        self.assertEqual(failure.payload['raw_gradient_payload']['partial_gradients']['reference']['rollout_weighted'], {})

    def test_preflight_stop_runs_no_observer_and_no_extra_parameter_vjp(self):
        values = make_fixture()
        values[-1]['max_field_calls'] = 8800
        observed = []
        with patch('torch.autograd.grad', side_effect=AssertionError('No VJP permitted')):
            with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
                self.invoke(values, lambda *a, **k: observed.append(a))
        self.assertEqual(observed, [])
        self.assertIs(caught.exception.resource_stopped, True)
        self.assertEqual(caught.exception.payload['endpoint_observation_metadata']['parameter_vjp_invocations'], 0)

    def test_missing_none_and_connected_zero_remain_distinct(self):
        parameter = torch.nn.Parameter(torch.ones(3))
        named = (('unused', parameter), ('zero', parameter))
        borrowed = runtime._readonly_map({'unused': None, 'zero': torch.zeros(3)}, named)
        self.assertIsNone(borrowed['unused'])
        np.testing.assert_array_equal(borrowed['zero'], np.zeros(3))
        with self.assertRaisesRegex(ValueError, 'missing/unknown'):
            runtime._readonly_map({'zero': torch.zeros(3)}, named)

    def test_bound_source_bytes_no_shared_namespace_or_ast_rewrite(self):
        private = runtime._load_private_runtime()
        self.assertIsNot(private, frozen)
        self.assertIsNot(private._vjp_cpu, frozen._vjp_cpu)
        self.assertEqual(private.evaluate_combination_case.__code__.co_code,
                         frozen.evaluate_combination_case.__code__.co_code)
        self.assertIs(private.base, frozen.base)
        self.assertIs(private.torch, torch)
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary) / 'changed.py'
            changed.write_text('raise AssertionError("must not execute changed source")', encoding='utf-8')
            with patch.object(runtime, '_SOURCE', changed):
                with self.assertRaisesRegex(ValueError, 'SHA differs'):
                    runtime._load_private_runtime()

    def test_missing_observer_and_unplanned_stage_reject_before_any_vjp(self):
        values = make_fixture()
        with self.assertRaisesRegex(TypeError, 'observer is required'):
            self.invoke(values, None)
        private = runtime._load_private_runtime()
        original_private_vjp = private._vjp_cpu
        guard = ResourceGuard(values[-1], 'cpu')
        guard.stage = 'reference.vjp.unknown_component'

        def invalid(*args, **kwargs):
            return private._vjp_cpu(None, tuple(values[0].named_parameters()), guard, None, {}, {},
                                    'reference_rollout_parameter_vjps')

        private.evaluate_combination_case = invalid
        with patch.object(runtime, '_load_private_runtime', return_value=private), \
                patch('torch.autograd.grad', side_effect=AssertionError('No VJP permitted')):
            with self.assertRaisesRegex(ValueError, 'Unplanned parameter VJP stage/order'):
                self.invoke(values, lambda *a, **k: {})
        self.assertIs(private._vjp_cpu, original_private_vjp)
        self.assertEqual(guard.calls, 0)

    def test_observer_metadata_and_field_counter_changes_fail_closed(self):
        for callback_kind in ('metadata', 'calls'):
            with self.subTest(kind=callback_kind):
                values = make_fixture()
                guard = ResourceGuard(values[-1], 'cpu')

                def observe(*args, **kwargs):
                    if callback_kind == 'metadata':
                        return {'bad': 'x' * (runtime.MAX_METADATA_BYTES + 1)}
                    guard.calls += 1
                    return {}

                with self.assertRaises(runtime.ComponentDiagnosticFailure) as caught:
                    self.invoke(values, observe, guard)
                self.assertEqual(caught.exception.primary_error['type'], 'ValueError')
                self.assertEqual(caught.exception.payload['endpoint_observation_metadata']['completed_components'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
