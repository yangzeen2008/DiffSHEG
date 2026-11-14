"""CPU synthetic checks for the fresh GPU-capable zero-update executor.

No saved research weights, HuBERT execution, CUDA or server access is used.
"""
from copy import deepcopy
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.flow_matching import FlowMatching
from tests.regression.rollout_stage0_executor_checks import SyntheticField, fixture, case
from utils import rollout_combination_gpu_runtime as runtime
from utils.rollout_stage0_runtime import ResourceGuard, ResourceStop, execution_state_hash, nested_tensor_hash


class FieldWithTopology(SyntheticField):
    def __init__(self, opt):
        super().__init__(opt)
        self.unused = torch.nn.Parameter(torch.tensor(.3))
        self.connected_zero = torch.nn.Parameter(torch.tensor(.4))

    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs) + self.connected_zero * 0


def make_fixture(mode='cold_start'):
    opt, bank, budget = fixture()
    budget.update(max_field_calls=runtime.FIELD_COUNTS[mode]['total'], cpu_gradient_storage_bytes=1 << 20)
    model = FieldWithTopology(opt).eval()
    model.dropout.train()  # Preserve a caller with mixed module modes.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for parameter in model.parameters():
        optimizer.state[parameter] = {'step': torch.tensor(0.), 'exp_avg': torch.zeros_like(parameter),
                                      'exp_avg_sq': torch.zeros_like(parameter)}
    return model, optimizer, FlowMatching(opt), opt, bank, case(mode), budget


class CombinationGpuRuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def invoke(self, values, guard=None):
        model, optimizer, sampler, opt, bank, unit, budget = values
        return runtime.evaluate_combination_case(model, optimizer, sampler, opt, bank, unit, budget,
            guard or ResourceGuard(budget, opt.device), epoch=10, expected_adam_step=0,
            tolerances={'rtol': 1e-4, 'atol': 1e-6})

    def test_complete_cold_and_self_fresh_coordinate_equivalence_counts_and_state(self):
        cached_cold = None
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode):
                values = make_fixture(mode)
                model, optimizer, _, opt, _, unit, budget = values
                before = (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                          execution_state_hash(model, opt.device))
                guard = ResourceGuard(budget, opt.device)
                report, generated, entry, raw = self.invoke(values, guard)
                self.assertEqual(guard.calls, runtime.FIELD_COUNTS[mode]['total'])
                for key in ('normal', 'combined', 'reference', 'total'):
                    self.assertEqual(report['counts'][key], runtime.FIELD_COUNTS[mode][key])
                self.assertEqual(report['field_call_phases']['combined.vjp'], 800)
                for component in runtime.COMPONENTS:
                    self.assertEqual(report['field_call_phases']['reference.vjp.' + component], 800)
                self.assertEqual(report['counts']['cfm_forward_calls_outside_guard'], 2)
                self.assertEqual(report['counts']['cfm_parameter_vjps_outside_guard'], 2)
                self.assertEqual(report['counts']['reference_rollout_parameter_vjps'], 8)
                self.assertFalse(report['one_shared_backward'])
                self.assertNotEqual(report['b0_sha256'], report['b1_sha256']['combined'])
                self.assertEqual(report['b1_sha256']['combined'], report['b1_sha256']['reference'])
                self.assertEqual(report['state_observations']['before'], report['state_observations']['after'])
                self.assertEqual(report['quality_admission'], 'NOT_EVALUATED')
                self.assertEqual(report['optimizer_updates'], 0)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertEqual(before, (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                                          execution_state_hash(model, opt.device)))
                self.assertLessEqual(guard.peak_gradient_bytes, report['raw_gradient_storage']['estimated_peak_bytes'])
                self.assertEqual(guard.gradient_bytes, report['raw_gradient_storage_bytes'])
                for path in ('combined', 'reference'):
                    for stage in runtime.STAGES:
                        self.assertIsNone(raw['gradients'][path][stage]['unused'])
                        zero = raw['gradients'][path][stage]['connected_zero']
                        self.assertIsNotNone(zero)
                        self.assertEqual(float(zero), 0)
                    vectors = raw['gradients'][path]
                    for name in vectors['total']:
                        if vectors['total'][name] is not None:
                            left, right = vectors['original_total'][name], vectors['rollout_weighted'][name]
                            expected = right if left is None else left if right is None else left + right
                            torch.testing.assert_close(vectors['total'][name], expected, rtol=0, atol=0)
                for stage in runtime.STAGES:
                    self.assertTrue(report['gradient_comparison'][stage]['matches'])
                if mode == 'cold_start':
                    self.assertIsNone(entry)
                    cached_cold = generated
                else:
                    np.testing.assert_array_equal(entry, cached_cold[:, 10:30])
                    np.testing.assert_array_equal(generated[:, :30], cached_cold[:, 30:60])

    def test_budget_preflight_rejects_storage_and_incomplete_eight_vjp_allowance(self):
        for field, value in (('cpu_gradient_storage_bytes', 1), ('max_field_calls', 8800)):
            values = make_fixture()
            values[-1][field] = value
            with patch.object(runtime, 'cfm_diagnostic_losses', side_effect=AssertionError('must not start CFM')):
                with self.assertRaises(ResourceStop):
                    self.invoke(values)

    def test_recompute_resource_stop_restores_b0_rng_and_mixed_modes(self):
        values = make_fixture()
        model, optimizer, _, opt, _, _, budget = values
        before = (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                  execution_state_hash(model, opt.device))

        class StopGuard(ResourceGuard):
            def before_forward(self):
                if self.stage == 'combined.vjp' and self.calls >= 1603:
                    raise ResourceStop('synthetic recompute stop')
                super().before_forward()

        with self.assertRaisesRegex(ResourceStop, 'synthetic recompute stop'):
            self.invoke(values, StopGuard(budget, opt.device))
        self.assertEqual(before, (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                                  execution_state_hash(model, opt.device)))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_parameter_or_adam_mutation_fails_closed_without_claiming_full_restore(self):
        for mutation in ('parameter', 'adam'):
            values = make_fixture()
            model, optimizer = values[:2]
            parameter = next(model.parameters())
            old = parameter.detach().clone() if mutation == 'parameter' else optimizer.state[parameter]['exp_avg'].clone()

            def fail(*args, **kwargs):
                with torch.no_grad():
                    target = parameter if mutation == 'parameter' else optimizer.state[parameter]['exp_avg']
                    target.add_(1)
                raise RuntimeError('synthetic executor failure')

            with patch.object(runtime, 'run_stage0_rollout_optimized', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'without full parameter/Adam restore'):
                    self.invoke(values)
            target = parameter if mutation == 'parameter' else optimizer.state[parameter]['exp_avg']
            torch.testing.assert_close(target, old + 1)

    def test_none_zero_shape_dtype_and_every_coordinate_negative_controls(self):
        values = make_fixture()
        named = (('p', torch.nn.Parameter(torch.zeros(3))),)
        guard = ResourceGuard(values[-1], 'cpu')
        tolerance = {'rtol': 1e-4, 'atol': 1e-6}
        for actual in (None, torch.tensor([0., 0., .001]), torch.tensor([0., 0., 1e-8])):
            result = runtime._compare(named, {'p': torch.zeros(3)}, {'p': actual}, tolerance, guard)
            self.assertFalse(result['matches'])
        self.assertFalse(runtime._compare(named, {'p': None}, {'p': torch.zeros(3)}, tolerance, guard)['matches'])
        for bad in (torch.zeros(2), torch.zeros(3, dtype=torch.float64), torch.full((3,), float('nan'))):
            with self.assertRaises(ValueError):
                runtime._compare(named, {'p': torch.zeros(3)}, {'p': bad}, tolerance, guard)

    def test_nonfinite_parameter_gradient_rejected_even_when_loss_is_finite(self):
        values = make_fixture()
        guard = ResourceGuard(values[-1], 'cpu')
        storage = runtime._Storage(guard, 1 << 20)
        parameter = torch.nn.Parameter(torch.tensor(0.))
        with self.assertRaisesRegex(FloatingPointError, 'Nonfinite parameter gradient'):
            runtime._vjp_cpu(parameter.sqrt(), (('p', parameter),), guard, storage)

    def test_dtype_tolerances_are_frozen_and_float64_coordinate_gate_is_available_on_cpu(self):
        values = make_fixture()
        model, optimizer, _, opt, _, unit, budget = values
        with self.assertRaisesRegex(ValueError, 'frozen dtype contract'):
            runtime._validate(model, optimizer, opt, unit, budget, ResourceGuard(budget, 'cpu'), 0,
                              {'rtol': 1e-3, 'atol': 1e-6})
        parameter = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64))
        result = runtime._compare((('p', parameter),), {'p': parameter.detach()},
                                  {'p': parameter.detach() + 1e-10}, {'rtol': 1e-9, 'atol': 1e-8},
                                  ResourceGuard(budget, 'cpu'))
        self.assertTrue(result['matches'])

    def test_cross_window_generated_history_remains_differentiable_on_cpu(self):
        values = make_fixture('self_history')
        model, _, sampler, opt, bank, unit, budget = values
        guard = ResourceGuard(budget, 'cpu')
        with runtime.isolated_model_state(model, seed=unit['seed'], training=False, device='cpu'):
            result = runtime.run_stage0_rollout_optimized(sampler, model,
                runtime.case_features(bank, unit, opt, opt.device), shape=(1, 34, 192),
                branch='self_history', mode='grad', seed=unit['seed'], device='cpu',
                before_forward=guard.before_forward)
            derivatives = torch.autograd.grad(result['outputs'][-1][:, 20:30].square().mean(),
                                                result['outputs'][:-1], allow_unused=True)
            self.assertTrue(all(value is not None and torch.isfinite(value).all()
                                and float(value[:, 10:30].abs().sum()) > 0 for value in derivatives))
        self.assertEqual(guard.calls, 1000)


if __name__ == '__main__':
    unittest.main(verbosity=2)
