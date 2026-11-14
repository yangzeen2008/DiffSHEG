"""New executor behavior on tiny synthetic fields only, never real E9 inference.

No optimizer, training, backward, parameter-VJP or legacy interface study runs.
Nonzero residuals are fixed math fixtures, not learned checkpoints.
"""
from pathlib import Path
import copy
import json
import sys
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from utils.c010_arm_dual_executor import (
    ArmDualTrajectoryExecutor, ArmVelocityResidual, WindowNoise,
    ExecutorError, make_noise_schedule,
)
from utils.c010_arm_dual_executor import _clone_features


class TinyGesture(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.project = nn.Linear(192, 4)
        self.out = nn.Linear(4, 141)


class TinyJoint(nn.Module):
    """Synthetic nonlinear state/history coupling with production-style out/CFG."""
    total_calls = 0
    def __init__(self):
        super().__init__()
        self.opt = SimpleNamespace(fm_prefix_condition=True, split_pos=141,
            expression_only=False, expCondition_gesture_only=None, gesture_only=False,
            visualize_unify_x0_step=0, classifier_free=False, cond_scale=1.)
        self.encoder_ges = TinyGesture(self.opt)
        self.register_buffer('frozen_buffer', torch.ones(1))
        self.log = False
        self.seen = []
        self.damage = None

    def forward(self, x, timesteps, audio_emb, person_id, length, y, **kwargs):
        TinyJoint.total_calls += 1
        if self.damage == 'buffer':
            self.frozen_buffer.add_(1)
        if self.damage == 'input':
            x.add_(1)
        if self.damage == 'rng':
            torch.rand(1)
        if self.log:
            self.seen.append((x.detach().clone(), timesteps.detach().clone(),
                              y['gt'].detach().clone(), y['outpainting_mask'].clone()))
        history = y['gt'].mean(dim=(1, 2), keepdim=True)
        hidden = torch.tanh(self.encoder_ges.project(x)+.03*history+.0001*timesteps[:, None, None]
                            +.01*audio_emb.mean(-1, keepdim=True))
        if self.opt.classifier_free and self.opt.cond_scale != 1:
            out = self.encoder_ges.out(torch.cat((hidden, .25*hidden), dim=0))
            out = out[:len(x)]+self.opt.cond_scale*(out[len(x):]-out[:len(x)])
        else:
            out = self.encoder_ges.out(hidden)
        face = .1*x[..., 141:]+.02*x[..., :141].mean(-1, keepdim=True)+.02*history
        return torch.cat((out, face), dim=-1)


def parents():
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(701)
        reference = TinyJoint()
    return reference, copy.deepcopy(reference)


def inputs():
    return [dict(audio_emb=torch.zeros(1, 34, 2), person_id=torch.zeros(1, 1),
                 length=torch.tensor([34]), pe_type='learnable') for unused in range(4)]


def execute(executor, *, features=None, noises=None, cancelled=None):
    return executor.run(inputs() if features is None else features,
                        make_noise_schedule(1, 701) if noises is None else noises,
                        deadline_monotonic=time.monotonic()+60, cancelled=cancelled)


class ExecutorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_noise_schedule_and_head_initialization_leave_global_rng_unchanged(self):
        before = torch.random.get_rng_state().clone()
        head = ArmVelocityResidual(4)
        noises = make_noise_schedule(1, 701)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 64*4+1624)
        self.assertTrue(torch.count_nonzero(head.layers[0].weight) > 0)
        self.assertEqual(int(torch.count_nonzero(head.layers[-1].weight)), 0)
        for i, noise in enumerate(noises):
            generator = torch.Generator().manual_seed(701+i)
            self.assertTrue(torch.equal(noise.initial, torch.randn(1, 34, 192, generator=generator)))
            self.assertTrue(torch.equal(noise.prefix, torch.randn(1, 34, 192, generator=generator)))

    def test_zero_residual_full_chain_equal_and_exact_coverage(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        result = execute(executor)
        self.assertTrue(torch.equal(result['reference_committed'], result['candidate_committed']))
        self.assertEqual(result['reference_committed'].shape, (1, 60, 192))
        self.assertEqual(result['counts'], dict(reference=800, candidate=800, stage_protected_values=4569600,
                                              committed_protected_values=10080, history_protected_values=10080))
        self.assertFalse(result['candidate_committed'].requires_grad)
        self.assertFalse(any(p.requires_grad for p in a.parameters()))
        self.assertEqual(len(b.encoder_ges.out._forward_hooks), 0)
        self.assertEqual(result['receipt']['baseline_E9_parity'], 'NOT_TESTED')

    def test_fixed_nonzero_arm_fixture_cannot_change_reference_or_protected_state(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        before = execute(executor)
        with torch.no_grad():
            executor.residual.layers[-1].bias.fill_(.05)  # fixed synthetic fixture, no optimizer
        after = execute(executor)
        self.assertTrue(torch.equal(before['reference_committed'], after['reference_committed']))
        self.assertFalse(torch.equal(after['reference_committed'].index_select(-1, executor.arm),
                                     after['candidate_committed'].index_select(-1, executor.arm)))
        self.assertTrue(torch.equal(after['reference_committed'].index_select(-1, executor.protected),
                                    after['candidate_committed'].index_select(-1, executor.protected)))

    def test_every_stage_uses_its_own_reference_and_k2_is_not_k3(self):
        a, b = parents(); a.log = b.log = True
        executor = ArmDualTrajectoryExecutor(a, b)
        with torch.no_grad(): executor.residual.layers[-1].bias.fill_(.05)
        execute(executor)
        self.assertEqual(len(a.seen), 800)
        self.assertEqual(len(b.seen), 800)
        for reference, candidate in zip(a.seen, b.seen):
            self.assertTrue(torch.equal(reference[0].index_select(-1, executor.protected),
                                        candidate[0].index_select(-1, executor.protected)))
            self.assertTrue(torch.equal(reference[1], candidate[1]))
        self.assertTrue(torch.equal(a.seen[1][1], a.seen[2][1]))
        self.assertFalse(torch.equal(a.seen[1][0], a.seen[2][0]))

    def test_each_history_is_own_committed_10_to30_without_lookahead(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        with torch.no_grad(): executor.residual.layers[-1].bias.fill_(.05)
        result = execute(executor)
        for i in range(1, 4):
            for kind in ('reference', 'candidate'):
                prefix = result[kind+'_prefix_history'][i]
                prior = result[kind+'_windows'][i-1]
                self.assertTrue(torch.equal(prefix['gt'][:, :20], prior[:, 10:30]))
                self.assertFalse(torch.equal(prefix['gt'][:, :20], prior[:, 14:34]))
                self.assertTrue(prefix['outpainting_mask'][:, :20].all())
                self.assertFalse(prefix['outpainting_mask'][:, 20:].any())
            rp, cp = [result[k+'_prefix_history'][i]['gt'] for k in ('reference', 'candidate')]
            self.assertTrue(torch.equal(rp.index_select(-1, executor.protected), cp.index_select(-1, executor.protected)))

    def test_residual_is_applied_to_cfg_branches_before_existing_combine(self):
        a, b = parents()
        a.opt.classifier_free = b.opt.classifier_free = True
        a.opt.cond_scale = b.opt.cond_scale = 2.
        executor = ArmDualTrajectoryExecutor(a, b)
        batches = []
        hook = executor.residual.register_forward_pre_hook(lambda module, args: batches.append(len(args[0])))
        try:
            result = execute(executor)
        finally:
            hook.remove()
        self.assertEqual(set(batches), {2})
        self.assertTrue(torch.equal(result['reference_committed'], result['candidate_committed']))

    def test_shared_models_modules_storage_and_options_are_rejected(self):
        for kind in ('same', 'storage', 'nested_option'):
            a, b = parents()
            if kind == 'same': b = a
            elif kind == 'storage': b.encoder_ges.out.weight.data = a.encoder_ges.out.weight.data
            else: a.opt.extra = b.opt.extra = [1, 2]
            with self.assertRaises(ExecutorError): ArmDualTrajectoryExecutor(a, b)

    def test_different_parent_or_later_mutation_is_rejected(self):
        a, b = parents()
        with torch.no_grad(): b.encoder_ges.out.bias.add_(1)
        with self.assertRaises(ExecutorError): ArmDualTrajectoryExecutor(a, b)
        for kind in ('parameter', 'buffer', 'options', 'mode'):
            a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
            with torch.no_grad():
                if kind == 'parameter': a.encoder_ges.out.bias.add_(1)
                elif kind == 'buffer': b.frozen_buffer.add_(1)
                elif kind == 'options': b.opt.cond_scale = 3.
                else: b.train()
            with self.assertRaises(ExecutorError): execute(executor)

    def test_target_sidechannels_and_stochastic_position_encoding_rejected(self):
        for key in ('gt', 'target', 'y'):
            a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
            features = inputs(); features[0][key] = torch.zeros(1, 34, 192)
            with self.assertRaises(ValueError): execute(executor, features=features)
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        features = inputs(); features[0]['pe_type'] = 'ppe_sinu_dropout'
        with self.assertRaises(ExecutorError): execute(executor, features=features)

    def test_cancelled_candidate_call_removes_hook_and_preserves_inputs(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        noises = make_noise_schedule(1, 701); before = noises[0].initial.clone()
        calls = [0]
        def stop():
            calls[0] += 1
            return calls[0] >= 5
        with self.assertRaises(ExecutorError): execute(executor, noises=noises, cancelled=stop)
        self.assertEqual(len(b.encoder_ges.out._forward_hooks), 0)
        self.assertTrue(torch.equal(before, noises[0].initial))
        # Cleanup includes run/field lock release; use a new synthetic run, not
        # an automatic retry mechanism in the executor.
        self.assertTrue(executor._run_lock.acquire(blocking=False))
        executor._run_lock.release()

    def test_buffer_input_and_rng_side_effects_fail_and_cleanup(self):
        for damage in ('buffer', 'input', 'rng'):
            a, b = parents(); b.damage = damage
            executor = ArmDualTrajectoryExecutor(a, b)
            before = torch.random.get_rng_state().clone()
            with self.assertRaises((ExecutorError, RuntimeError)): execute(executor)
            self.assertEqual(len(b.encoder_ges.out._forward_hooks), 0)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertTrue(torch.equal(b.frozen_buffer, torch.ones(1)))

    def test_deadline_bad_noise_and_mismatched_batch_fail(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        with self.assertRaises(ExecutorError):
            executor.run(inputs(), make_noise_schedule(1, 701), deadline_monotonic=time.monotonic()-1)
        bad = list(make_noise_schedule(1, 701)); bad[0] = WindowNoise(bad[0].initial.double(), bad[0].prefix)
        with self.assertRaises(ExecutorError): execute(executor, noises=bad)
        with self.assertRaises(ExecutorError): execute(executor, noises=make_noise_schedule(2, 701))

    def test_original_float32_factories_ignore_ambient_default_dtype(self):
        a, b = parents(); executor = ArmDualTrajectoryExecutor(a, b)
        features = inputs(); noises = make_noise_schedule(1, 701)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            result = execute(executor, features=features, noises=noises)
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(result['candidate_committed'].dtype, torch.float32)
        self.assertTrue(torch.equal(result['reference_committed'], result['candidate_committed']))

    def test_audio_containers_never_share_model_mutable_defaults(self):
        row = inputs()[0]
        reference, candidate = _clone_features(row), _clone_features(row)
        self.assertIsNot(reference['add_cond'], candidate['add_cond'])
        self.assertNotIn('add_cond', row)
        candidate['add_cond']['sentinel'] = 1
        self.assertEqual(reference['add_cond'], {})
        self.assertNotEqual(reference['audio_emb'].data_ptr(), candidate['audio_emb'].data_ptr())


if __name__ == '__main__':
    program = unittest.main(verbosity=2, exit=False)
    print(json.dumps(dict(status='SYNTHETIC_EXECUTOR_BEHAVIOR_ONLY',
                          tests=program.result.testsRun, synthetic_field_calls=TinyJoint.total_calls,
                          real_E9_model_calls=0, optimizer_steps=0, backward_calls=0)))
    sys.exit(0 if program.result.wasSuccessful() else 1)
