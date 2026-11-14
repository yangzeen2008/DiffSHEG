"""Previously unexercised residual graph only: synthetic CPU, zero updates.

An independent dense RK4 implementation and finite differences check the new
checkpoint path. No real E9, cache, model quality, parent VJP or optimizer.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import time
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor, ExecutorError, make_noise_schedule

OUT = ROOT/'logs/c010_arm_residual_graph_20261024/corrected_v2'
REPORT = dict(schema='c010_arm_residual_graph_math_checks_v1', origin='synthetic_fixture', cases=[],
              actual_synthetic_executor_field_calls=0, independent_oracle_field_evaluations=0,
              real_E9_calls=0, GPU_calls=0, optimizer_updates=0, parent_parameter_VJPs=0,
              real_motion_reads=0, quality_scores=0, training_admission=False)
START = time.monotonic()


class Gesture(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(192, 4)
        self.out = nn.Linear(4, 141)


class MathParent(nn.Module):
    def __init__(self):
        super().__init__()
        self.opt = SimpleNamespace(fm_prefix_condition=True, split_pos=141,
                                  expression_only=False, expCondition_gesture_only=None, gesture_only=False,
                                  visualize_unify_x0_step=0)
        self.encoder_ges = Gesture()
        self.register_buffer('constant', torch.ones(1))

    def forward(self, x, timesteps, audio_emb, person_id, length, y, **kwargs):
        REPORT['actual_synthetic_executor_field_calls'] += 1
        history = y['gt'].mean((1, 2), keepdim=True)
        hidden = torch.tanh(self.encoder_ges.project(x)+.07*history
                            +.0001*timesteps[:, None, None]+.02*audio_emb.mean(-1, keepdim=True))
        gesture = self.encoder_ges.out(hidden)
        face = .05*x[..., 141:]+.01*history
        return torch.cat((gesture, face), -1)


def fixture(nonzero=False):
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(241025)
        parent = MathParent()
    executor = ArmDualTrajectoryExecutor(parent, copy.deepcopy(parent))
    if nonzero:
        # Fixed mathematical fixture initialization, not a learned update.
        with torch.no_grad():
            weight = executor.residual.layers[-1].weight
            weight.copy_(.01*torch.sin(torch.arange(weight.numel()).reshape_as(weight)))
            executor.residual.layers[-1].bias.fill_(.02)
    features = [dict(audio_emb=torch.full((1, 34, 2), .1*i), person_id=torch.ones(1, 1),
                     length=torch.tensor([34]), pe_type='pe_sinu') for i in range(4)]
    return executor, features, make_noise_schedule(1, 241025)


def oracle(executor, features, noises, weights):
    """Dense graph, functional field, explicit RK tableaux, own history copies.

    Does not call executor.run/field/checkpoint or the parent nn.Module forward.
    The only reused definition is the fixed arm coordinate list/noise fixture.
    """
    p = executor.reference.encoder_ges
    arm = executor.arm
    outputs_r, outputs_a = [], []
    history_r = torch.zeros(1, 34, 192)
    history_a = torch.zeros_like(history_r)
    mask = torch.zeros_like(history_r, dtype=torch.bool)
    clock = torch.linspace(1., 0., 51)
    def evaluate(full, history, t, audio, candidate):
        REPORT['independent_oracle_field_evaluations'] += 1
        hidden = torch.tanh(F.linear(full, p.project.weight, p.project.bias)
                            +.07*history.mean((1, 2), keepdim=True)+.0001*(t*1000.)
                            +.02*audio.mean(-1, keepdim=True))
        gesture = F.linear(hidden, p.out.weight, p.out.bias)
        if candidate:
            delta = F.linear(F.silu(F.linear(hidden, weights[0], weights[1])), weights[2], weights[3])
            gesture = gesture.index_add(-1, arm, delta)
        return torch.cat((gesture, .05*full[..., 141:]+.01*history.mean((1, 2), keepdim=True)), -1)
    for wi, noise in enumerate(noises):
        r = noise.initial.clone()
        a = r.index_select(-1, arm).clone()
        arm_mask = mask.index_select(-1, arm)
        arm_history = history_a.index_select(-1, arm)
        for si in range(50):
            t, end = clock[si].item(), clock[si+1].item()
            dt = end-t
            rbase = torch.where(mask, (1-t)*history_r+t*noise.prefix, r)
            abase = torch.where(arm_mask, (1-t)*arm_history+t*noise.prefix.index_select(-1, arm), a)
            kr, ka = [], []
            for stage, fraction in enumerate((0., .5, .5, 1.)):
                ts = t+fraction*dt
                rs = rbase if stage == 0 else rbase+fraction*dt*kr[-1]
                aa = abase if stage == 0 else abase+fraction*dt*ka[-1]
                rs = torch.where(mask, (1-ts)*history_r+ts*noise.prefix, rs)
                aa = torch.where(arm_mask, (1-ts)*arm_history+ts*noise.prefix.index_select(-1, arm), aa)
                with torch.no_grad():
                    kr.append(evaluate(rs, history_r, ts, features[wi]['audio_emb'], False))
                full = rs.clone().index_copy(-1, arm, aa)
                ka.append(evaluate(full, history_a, ts, features[wi]['audio_emb'], True).index_select(-1, arm))
            r = rbase+(dt/6)*(kr[0]+2*kr[1]+2*kr[2]+kr[3])
            a = abase+(dt/6)*(ka[0]+2*ka[1]+2*ka[2]+ka[3])
        r = torch.where(mask, history_r, r)
        a = torch.where(arm_mask, arm_history, a)
        full = r.clone().index_copy(-1, arm, a)
        outputs_r.append(r)
        outputs_a.append(full)
        if wi < 3:
            history_r = torch.cat((r[:, 10:30], torch.zeros(1, 14, 192)), 1)
            history_a = torch.cat((full[:, 10:30], torch.zeros(1, 14, 192)), 1)
            mask = torch.cat((torch.ones(1, 20, 192, dtype=torch.bool), torch.zeros(1, 14, 192, dtype=torch.bool)), 1)
    return outputs_r, outputs_a


def objective(windows, arm):
    # Only the final window's new committed frames. Earlier-window derivatives
    # therefore must traverse the actual generated-history connections.
    x = windows[-1][:, 20:30].index_select(-1, arm)
    weights = torch.linspace(.3, 1.3, 24)
    return (x.square()*weights).mean()+.03*x.mean()


class GraphChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def check_graph(self, nonzero):
        executor, features, noises = fixture(nonzero)
        snapshots = {key: value.detach().clone() for key, value in executor.residual.state_dict().items()}
        params = tuple(executor.residual.parameters())
        result = executor.run(features, noises, deadline_monotonic=START+120, build_graph=True)
        self.assertEqual(result['counts']['reference'], 800)
        self.assertEqual(result['counts']['candidate'], 800)
        self.assertFalse(result['reference_committed'].requires_grad)
        inputs = params+tuple(result['candidate_windows'][:3])
        grads = torch.autograd.grad(objective(result['candidate_windows'], executor.arm), inputs)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertEqual(result['counts']['reference'], 800)
        self.assertEqual(result['counts']['candidate'], 1600)
        self.assertFalse(any(p.grad is not None for p in params))
        for model in (executor.reference, executor.candidate):
            self.assertFalse(any(p.requires_grad or p.grad is not None for p in model.parameters()))
        self.assertTrue(all(torch.equal(value, snapshots[key]) for key, value in executor.residual.state_dict().items()))
        # Nonzero derivative only through committed10:30; neither discarded
        # lookahead nor the first window's non-reused0:10 may feed history.
        history_norms, protected_condition_norms = [], []
        for gradient in grads[4:]:
            self.assertEqual(torch.count_nonzero(gradient[:, :10]).item(), 0)
            self.assertEqual(torch.count_nonzero(gradient[:, 30:]).item(), 0)
            # Protected histories are constant conditioning, so a downstream
            # arm loss MAY have a partial derivative with respect to their
            # intermediate values. They have no path to residual parameters;
            # the separate protected-output test checks that actual ownership.
            protected_condition_norms.append(gradient.index_select(-1, executor.protected).norm().item())
            norm = gradient[:, 10:30].index_select(-1, executor.arm).norm().item()
            self.assertGreater(norm, 0)
            history_norms.append(norm)
        dense_weights = tuple(p.detach().clone().requires_grad_(True) for p in params)
        dense_r, dense_a = oracle(executor, features, noises, dense_weights)
        dense_grads = torch.autograd.grad(objective(dense_a, executor.arm), dense_weights)
        output_error = max((a-b).abs().max().item() for a, b in zip(result['candidate_windows'], dense_a))
        gradient_error = max((a-b).abs().max().item() for a, b in zip(grads[:4], dense_grads))
        self.assertLessEqual(output_error, 2e-6)
        for actual, expected in zip(grads[:4], dense_grads):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)
        if not nonzero:
            self.assertEqual(grads[0].count_nonzero().item()+grads[1].count_nonzero().item(), 0)
            self.assertGreater(grads[2].norm().item(), 0)
            self.assertGreater(grads[3].norm().item(), 0)
        else:
            self.assertGreater(grads[0].norm().item(), 0)
            self.assertGreater(grads[1].norm().item(), 0)
        # One fixed whole-small-head direction; not a parent-parameter VJP map.
        direction = [torch.cos(torch.arange(p.numel()).reshape_as(p)*.37) for p in params]
        scale = torch.sqrt(sum(d.square().sum() for d in direction))
        direction = [d/scale for d in direction]
        derivative = sum((g*d).sum() for g, d in zip(grads[:4], direction)).item()
        values = []
        with torch.no_grad():
            for sign in (-1., 1.):
                weights = [p.detach()+sign*.002*d for p, d in zip(params, direction)]
                unused, perturbed = oracle(executor, features, noises, weights)
                values.append(objective(perturbed, executor.arm).item())
        difference = (values[1]-values[0])/.004
        self.assertLessEqual(abs(difference-derivative), 2e-5+abs(derivative)*.03)
        self.assertFalse(executor.candidate.encoder_ges.out._forward_hooks)
        self.assertFalse(executor._field_lock.locked())
        REPORT['cases'].append(dict(nonzero_fixture=nonzero, executor_counts=dict(result['counts']),
            candidate_window_max_abs_vs_dense=output_error, head_gradient_max_abs_vs_dense=gradient_error,
            head_parameter_gradient_norms=[g.norm().item() for g in grads[:4]], earlier_window_history_gradient_norms=history_norms,
            protected_history_condition_partial_norms=protected_condition_norms,
            fixed_direction_autodiff=derivative, fixed_direction_finite_difference=difference,
            params_unchanged=True, reference_no_graph=True, parent_gradients_absent=True))

    def test_zero_initialization_checkpoint_dense_and_history_gradients(self):
        self.check_graph(False)

    def test_nonzero_fixture_checkpoint_dense_and_history_gradients(self):
        self.check_graph(True)

    def test_protected_only_loss_has_exactly_zero_head_gradients(self):
        executor, features, noises = fixture(True)
        result = executor.run(features, noises, deadline_monotonic=START+120, build_graph=True)
        loss = result['candidate_committed'].index_select(-1, executor.protected).square().mean()
        grads = torch.autograd.grad(loss, tuple(executor.residual.parameters()))
        self.assertTrue(all(g.count_nonzero().item() == 0 for g in grads))
        REPORT['protected_only_loss_zero_head_gradients'] = True
        REPORT['protected_case_counts'] = dict(result['counts'])

    def test_cancel_after_forward_stops_recomputation_and_cleans_hook(self):
        executor, features, noises = fixture(True)
        cancelled = [False]
        result = executor.run(features, noises, deadline_monotonic=START+120,
                              cancelled=lambda: cancelled[0], build_graph=True)
        cancelled[0] = True
        with self.assertRaisesRegex(ExecutorError, 'cancelled'):
            torch.autograd.grad(objective(result['candidate_windows'], executor.arm), tuple(executor.residual.parameters()))
        self.assertEqual(result['counts']['candidate'], 800)
        self.assertFalse(executor.candidate.encoder_ges.out._forward_hooks)
        self.assertFalse(executor._field_lock.locked())
        REPORT['cancelled_backward_before_next_model_call'] = True
        REPORT['cancelled_case_counts'] = dict(result['counts'])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=False)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GraphChecks)
    with (OUT/'test_output_v1.txt').open('x', encoding='utf8') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    REPORT.update(status='PASS_SYNTHETIC_RESIDUAL_GRAPH_ONLY' if result.wasSuccessful() else 'STOP_SYNTHETIC_RESIDUAL_GRAPH_CHECK',
                  tests_run=result.testsRun, errors=len(result.errors), failures=len(result.failures),
                  CPU_seconds=time.monotonic()-START, CUDA_initialized=torch.cuda.is_initialized(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  executor_sha256=hashlib.sha256((ROOT/'utils/c010_arm_dual_executor.py').read_bytes()).hexdigest())
    with (OUT/'current_handoff_and_result_v1.json').open('x', encoding='utf8') as stream:
        json.dump(REPORT, stream, indent=2, allow_nan=False)
    print(json.dumps(REPORT, indent=2))
    sys.exit(not result.wasSuccessful())
