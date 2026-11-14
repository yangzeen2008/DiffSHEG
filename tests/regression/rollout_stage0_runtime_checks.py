"""CPU state/gradient/resource contracts; no research checkpoint is loaded."""
from types import SimpleNamespace
import random
import unittest

import numpy as np
import torch

from utils.rollout_stage0_runtime import (
    GradientBank, ResourceGuard, ResourceStop, isolated_model_state, nested_tensor_hash,
)


class Stage0RuntimeChecks(unittest.TestCase):
    def test_rng_modes_buffers_and_flags_restore_on_exception(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(.5))
        model.eval(); model[1].train()
        model.opt = SimpleNamespace(expression_only=False, expCondition_gesture_only=None, gesture_only=False)
        state = nested_tensor_hash(model.state_dict())
        modes = [m.training for m in model.modules()]
        rng = torch.random.get_rng_state().clone()
        py, np_rng = random.getstate(), np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with isolated_model_state(model, seed=99, training=True, device='cpu'):
                model(torch.ones(4, 2))
                model.opt.expression_only = True
                random.random(); np.random.rand()
                raise RuntimeError('deliberate')
        self.assertEqual(nested_tensor_hash(model.state_dict()), state)
        self.assertEqual([m.training for m in model.modules()], modes)
        self.assertFalse(model.opt.expression_only)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertEqual(random.getstate(), py)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_rng[1]))

    def test_eval_buffer_restore_does_not_break_retained_graph(self):
        model = torch.nn.BatchNorm1d(2).eval()
        value = torch.randn(4, 2, requires_grad=True)
        with isolated_model_state(model, seed=123, training=False, device='cpu'):
            result = model(value)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(value.grad).all())

    def test_gradient_groups_conflicts_and_unused_are_explicit(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        unused = torch.nn.Parameter(torch.tensor([3.]))
        bank = GradientBank([('encoder_ges.weight', p), ('encoder_exp.unused', unused)], 1024)
        bank.add('positive', p.sum())
        bank.add('negative', -2 * p.sum(), retain_graph=False)
        report = bank.report()
        self.assertAlmostEqual(report['pairwise'][0]['groups']['all']['cosine'], -1.)
        self.assertAlmostEqual(report['pairwise'][0]['groups']['all']['right_to_left_norm_ratio'], 2.)
        self.assertIsNone(report['pairwise'][0]['groups']['expression']['cosine'])
        self.assertEqual(report['components']['positive']['groups']['expression']['connected_tensors'], 0)
        self.assertIsNone(p.grad); self.assertIsNone(unused.grad)

    def test_gradient_cap_and_nonfinite_are_not_silent(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        with self.assertRaises(ResourceStop):
            GradientBank([('weight', p)], 4).add('large', p.sum())
        with self.assertRaises(FloatingPointError):
            GradientBank([('weight', p)], 100).add('nan', p.sum() * float('nan'))

    def test_resource_guard_stops_before_next_forward(self):
        now = [1.]
        budget = {'wall_time_seconds': 3, 'host_rss_bytes': 100, 'cuda_allocated_bytes': 100}
        guard = ResourceGuard(budget, 'cpu', clock=lambda: now[0], rss_reader=lambda: 10)
        guard.before_forward(); self.assertEqual(guard.calls, 1)
        now[0] = 4.
        with self.assertRaises(ResourceStop): guard.before_forward()
        guard = ResourceGuard(budget, 'cpu', rss_reader=lambda: 101)
        with self.assertRaisesRegex(ResourceStop, 'Host'): guard.check()

    def test_hash_binds_every_optimizer_tensor_and_scalar(self):
        data = {'state': {0: {'step': torch.tensor(3.), 'exp_avg': torch.ones(2),
                               'exp_avg_sq': torch.ones(2)}}, 'param_groups': [{'lr': .01}]}
        before = nested_tensor_hash(data)
        data['state'][0]['exp_avg_sq'][1] += 1
        self.assertNotEqual(nested_tensor_hash(data), before)


if __name__ == '__main__':
    unittest.main()
