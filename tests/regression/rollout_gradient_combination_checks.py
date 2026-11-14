"""CPU composition, actual RK4/50 toy integration and state-failure controls."""
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets.audit_rollout_gradient_combination_cpu import (
    SyntheticCombinationField, make_rollout_builder, original_loss_builder, run_cpu_case, synthetic_adam,
)
from utils.rollout_gradient_combination import (
    ENGINEERING_COEFFICIENTS, add_weighted_gradients, compare_parameter_gradients,
    cpu_state_hash, cpu_zero_update_transaction, evaluate_two_branch_zero_update,
    parameter_vjp, weighted_scalar,
)
from utils.rollout_objectives import COMPONENTS
from utils.rollout_stage0_runtime import isolated_model_state, nested_tensor_hash


class GradientAlgebraChecks(unittest.TestCase):
    def setUp(self):
        self.used = torch.nn.Parameter(torch.tensor([.3, -.4], dtype=torch.float64))
        self.zero = torch.nn.Parameter(torch.tensor([.6], dtype=torch.float64))
        self.unused = torch.nn.Parameter(torch.tensor([.9], dtype=torch.float64))
        self.named = (('used', self.used), ('connected_zero', self.zero), ('unused', self.unused))

    def test_weighted_scalar_equals_fresh_individual_parameter_vjps(self):
        losses = {'positive': self.used.square().sum() + self.zero.sum() * 0,
                  'negative': self.used.sin().sum(), 'constant': torch.tensor(2., dtype=torch.float64)}
        coefficients = {'positive': .125, 'negative': -.25, 'constant': .5}
        parts = {name: parameter_vjp(loss, self.named, retain_graph=True) for name, loss in losses.items()}
        reference = add_weighted_gradients(self.named, parts, coefficients)
        actual = parameter_vjp(weighted_scalar(losses, coefficients), self.named)
        report = compare_parameter_gradients(self.named, reference, actual, rtol=1e-14, atol=1e-14)
        self.assertTrue(report['matches'])
        self.assertEqual(report['connected_zero_tensors'], 1)
        self.assertEqual(report['disconnected_tensors'], 1)
        self.assertIsNone(actual[2]); self.assertTrue(torch.equal(actual[1], torch.zeros(1, dtype=torch.float64)))
        self.assertTrue(all(parameter.grad is None for _, parameter in self.named))

    def test_zero_coefficient_excludes_graph_connection(self):
        losses = {'used': self.used.square().sum(), 'excluded': self.zero.square().sum()}
        actual = parameter_vjp(weighted_scalar(losses, {'used': 1., 'excluded': 0.}), self.named)
        self.assertIsNone(actual[1]); self.assertIsNone(actual[2])
        parts = {'used': (torch.ones_like(self.used), None, None),
                 'excluded': (None, torch.ones_like(self.zero), None)}
        result = add_weighted_gradients(self.named, parts, {'used': 1., 'excluded': 0.})
        self.assertIsNone(result[1])

    def test_exact_cancellation_stays_connected_zero(self):
        gradients = parameter_vjp(self.used.sum(), self.named, retain_graph=True)
        result = add_weighted_gradients(self.named, {'a': gradients, 'b': gradients}, {'a': 1., 'b': -1.})
        self.assertTrue(torch.equal(result[0], torch.zeros_like(self.used)))
        self.assertIsNone(result[1]); self.assertIsNone(result[2])

    def test_constant_objective_has_no_fake_connections(self):
        result = parameter_vjp(torch.tensor(3., dtype=torch.float64), self.named)
        self.assertEqual(result, (None, None, None))

    def test_missing_boolean_nonfinite_and_all_zero_coefficients_reject(self):
        losses = {'a': self.used.sum()}
        for coefficients in ({}, {'a': True}, {'a': float('nan')}, {'a': float('inf')}, {'a': 0.}):
            with self.subTest(coefficients=coefficients), self.assertRaises(ValueError):
                weighted_scalar(losses, coefficients)
        with self.assertRaises(FloatingPointError):
            weighted_scalar({'a': self.used.sum() * float('nan')}, {'a': 1.})
        with self.assertRaises(ValueError):
            weighted_scalar({'a': self.used}, {'a': 1.})

    def test_comparison_rejects_same_norm_wrong_coordinates_and_none_to_zero(self):
        correct = (torch.tensor([1., -2.], dtype=torch.float64), torch.zeros_like(self.zero), None)
        swapped = (torch.tensor([-1., 2.], dtype=torch.float64), torch.zeros_like(self.zero), None)
        self.assertFalse(compare_parameter_gradients(self.named, correct, swapped, rtol=0, atol=0)['matches'])
        fake = (correct[0], None, torch.zeros_like(self.unused))
        self.assertFalse(compare_parameter_gradients(self.named, correct, fake, rtol=0, atol=0)['matches'])

    def test_gradient_count_dtype_and_nonfinite_are_not_silent(self):
        with self.assertRaises(ValueError):
            add_weighted_gradients(self.named, {'a': (torch.ones_like(self.used),)}, {'a': 1.})
        with self.assertRaises(ValueError):
            add_weighted_gradients(self.named, {'a': (torch.ones(2), None, None)}, {'a': 1.})
        with self.assertRaises(FloatingPointError):
            add_weighted_gradients(self.named, {'a': (torch.full_like(self.used, float('inf')), None, None)}, {'a': 1.})


class BranchLifecycleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.model = SyntheticCombinationField()
        self.optimizer = synthetic_adam(self.model)
        self.before = cpu_state_hash(self.model, self.optimizer)

    @staticmethod
    def small_rollout(model):
        state = torch.arange(16, dtype=torch.float64).reshape(1, 8, 2) / 10
        prefix = {'gt': torch.zeros_like(state), 'outpainting_mask': torch.zeros_like(state, dtype=torch.bool)}
        value = model(state, audio_emb=torch.ones(1, 8, 1), y=prefix)
        return {'losses': {name: (index + 1) * value.square().mean() for index, name in enumerate(COMPONENTS)}}

    def evaluate(self, original=original_loss_builder, rollout=None, method='combined'):
        return evaluate_two_branch_zero_update(self.model, self.optimizer, original,
                                               self.small_rollout if rollout is None else rollout,
                                               coefficients=dict(ENGINEERING_COEFFICIENTS), seed=17, method=method)

    def test_train_bn_dropout_consumed_before_restore_and_two_vjps_only(self):
        with patch.object(self.optimizer, 'step', side_effect=AssertionError('No optimizer update is allowed')):
            combined = self.evaluate()
            reference = self.evaluate(method='reference')
        self.assertNotEqual(combined['report']['b0_sha256'], combined['report']['b1_sha256'])
        self.assertEqual(combined['report']['b1_sha256'], reference['report']['b1_sha256'])
        self.assertEqual(combined['report']['total_parameter_vjps'], 2)
        self.assertEqual(reference['report']['total_parameter_vjps'], 9)
        self.assertFalse(combined['report']['one_shared_backward'])
        for name in ('original_total', 'rollout_weighted', 'total'):
            comparison = compare_parameter_gradients(tuple(self.model.named_parameters()), reference['gradients'][name],
                                                      combined['gradients'][name], rtol=1e-12, atol=1e-12)
            self.assertTrue(comparison['matches'])
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))

    def test_exception_after_train_bn_forward_restores_all_rng_and_buffers(self):
        def failing(model):
            original_loss_builder(model)
            raise RuntimeError('deliberate original failure')
        with self.assertRaisesRegex(RuntimeError, 'deliberate original failure'):
            self.evaluate(original=failing)
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))

    def test_rollout_failure_restores_options_mixed_modes_and_rng(self):
        def failing(model):
            model.opt.gesture_only = True; model.bn.train()
            random.random(); np.random.rand(); torch.rand(4)
            raise RuntimeError('deliberate rollout failure')
        with self.assertRaisesRegex(RuntimeError, 'deliberate rollout failure'):
            self.evaluate(rollout=failing)
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))

    def test_parameter_adam_and_grad_mutations_are_restored_and_rejected(self):
        buffer_versions = {name: value._version for name, value in self.model.named_buffers()}
        mutations = [lambda: self.model.scale.add_(1),
                     lambda: self.optimizer.state[self.model.scale]['exp_avg'].add_(1),
                     lambda: setattr(self.model.scale, 'grad', torch.ones_like(self.model.scale))]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                with self.assertRaisesRegex(RuntimeError, 'state changed'):
                    with cpu_zero_update_transaction(self.model, self.optimizer):
                        with torch.no_grad():
                            mutate()
                self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))
                self.assertEqual(buffer_versions, {name: value._version for name, value in self.model.named_buffers()})

    def test_complete_adam_existing_grad_and_snapshot_budget_fail_before_forward(self):
        state = self.optimizer.state.pop(self.model.scale)
        with self.assertRaisesRegex(ValueError, 'Complete Adam'):
            self.evaluate(original=lambda model: self.fail('must not forward'))
        self.optimizer.state[self.model.scale] = state
        self.model.scale.grad = torch.zeros_like(self.model.scale)
        with self.assertRaisesRegex(ValueError, 'Existing .grad'):
            self.evaluate(original=lambda model: self.fail('must not forward'))
        self.model.scale.grad = None
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            with cpu_zero_update_transaction(self.model, self.optimizer, max_snapshot_bytes=1):
                self.fail('must not enter')

    def test_fractional_adam_step_is_rejected(self):
        self.optimizer.state[self.model.scale]['step'] = torch.tensor(1.5)
        with self.assertRaisesRegex(ValueError, 'integer Adam step'):
            self.evaluate(original=lambda model: self.fail('must not forward'))

    def test_delayed_train_bn_vjp_after_buffer_restore_is_a_negative_control(self):
        # This explicitly shows why the selected lifecycle consumes train first.
        with isolated_model_state(self.model, seed=17, training=True, device='cpu'):
            retained = original_loss_builder(self.model)
        with self.assertRaisesRegex(RuntimeError, 'modified by an inplace operation'):
            parameter_vjp(retained, tuple(self.model.named_parameters()))
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))

    def test_checkpoint_recompute_exception_restores_shared_state(self):
        calls = [0]
        def stop_on_recompute(module, inputs):
            calls[0] += 1
            if calls[0] == 802:  # train forward + 800 field forward + first replay
                raise RuntimeError('deliberate checkpoint replay failure')
        hook = self.model.register_forward_pre_hook(stop_on_recompute)
        try:
            with self.assertRaisesRegex(RuntimeError, 'deliberate checkpoint replay failure'):
                self.evaluate(rollout=make_rollout_builder('cold_start', seed=17))
        finally:
            hook.remove()
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))
        self.assertEqual(calls[0], 802)

    def test_cuda_is_never_initialized_by_cpu_lifecycle(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.evaluate()
        self.assertFalse(torch.cuda.is_initialized())

    def test_ambient_no_grad_cannot_turn_the_contract_into_a_false_pass(self):
        with torch.no_grad():
            result = self.evaluate()
        self.assertTrue(any(gradient is not None for gradient in result['gradients']['total']))
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))

    def test_detached_or_fake_leaf_endpoint_and_original_losses_reject(self):
        with self.assertRaisesRegex(ValueError, 'no model-parameter connection'):
            self.evaluate(original=lambda model: torch.tensor(1., requires_grad=True))
        def detached(model):
            branch = self.small_rollout(model)
            branch['losses']['gesture_pose'] = branch['losses']['gesture_pose'].detach()
            return branch
        with self.assertRaisesRegex(ValueError, 'graphs must be live'):
            self.evaluate(rollout=detached)
        def fake(model):
            return {'losses': {name: torch.tensor(1., requires_grad=True) for name in COMPONENTS}}
        with self.assertRaisesRegex(ValueError, 'no model-parameter connection'):
            self.evaluate(rollout=fake)
        self.assertEqual(self.before, cpu_state_hash(self.model, self.optimizer))


class FullRK450CompositionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_actual_rk4_50_cold_and_self_eight_physical_objectives_raw_equivalence(self):
        default_dtype = torch.get_default_dtype()
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode):
                report, raw = run_cpu_case(mode)
                self.assertTrue(report['matches'])
                self.assertTrue(report['post_original_bn_changed'])
                self.assertTrue(report['post_original_b1_equal'])
                expected = 800 if mode == 'cold_start' else 1000
                for method in ('combined', 'reference'):
                    counts = report['methods'][method]['metadata']['sampler_counts']
                    self.assertEqual(counts['forward_network_calls'], expected)
                    self.assertEqual(counts['model_forward_calls_total'], expected + (800 if method == 'combined' else 6400))
                    self.assertFalse(report['methods'][method]['metadata']['warmup_requires_grad'] or False)
                    self.assertIsNone(raw[method]['total']['unused'])
                    self.assertEqual(raw[method]['total']['connected_zero']['values'], 0.)
                self.assertEqual(report['gradient_comparisons']['total']['disconnected_tensors'], 1)
                self.assertEqual(report['gradient_comparisons']['total']['connected_zero_tensors'], 1)
                self.assertEqual(torch.get_default_dtype(), default_dtype)


if __name__ == '__main__':
    unittest.main()
