"""Actual RK4/50 CPU graphs on a tiny field; no trained model or dataset."""
import copy
import inspect
from types import SimpleNamespace
import unittest

import torch

from models.flow_matching import FlowMatching
from utils.rollout_stage0 import run_stage0_rollout


class ToyField(torch.nn.Module):
    def __init__(self, channels=2):
        super().__init__()
        self.opt = SimpleNamespace(expression_only=False, expCondition_gesture_only=None,
                                   gesture_only=False)
        self.scale = torch.nn.Parameter(torch.tensor(0.08))
        self.history_gain = torch.nn.Parameter(torch.tensor(0.15))
        self.bias = torch.nn.Parameter(torch.tensor(0.03))
        self.bn = torch.nn.BatchNorm1d(channels)
        self.dropout = torch.nn.Dropout(0.7)
        self.seen_eval = []

    def forward(self, state, timesteps, audio_emb, y, **unused):
        self.seen_eval.append(not self.training and not self.bn.training and not self.dropout.training)
        # The guard must restore shared options even if a field doesn't reset.
        self.opt.expression_only = True
        normalized = self.bn(state.transpose(1, 2)).transpose(1, 2)
        history = torch.where(y["outpainting_mask"], y["gt"], 0).sum(dim=1, keepdim=True) / 20
        return self.scale * self.dropout(normalized) + self.history_gain * history + self.bias + 0.01 * audio_emb[..., :1]


def sampler():
    return FlowMatching(SimpleNamespace(fm_sample_steps=50, fm_solver="rk4",
                                        fm_prefix_condition=True, fm_transition_blend=0,
                                        fm_rotation_speed_limit_deg=0,
                                        fm_rotation_smoothing_strength=0))


def features(count):
    return [{"audio_emb": torch.full((1, 34, 1), float(index)),
             "length": torch.tensor([34]), "person_id": torch.ones(1, 1),
             "add_cond": {"pretrain_aud_feat": torch.zeros(1, 34, 1)}, "pe_type": "test"}
            for index in range(count)]


class RolloutStage0Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_50_step_normal_grad_checkpoint_forward_and_gradient_parity(self):
        original = ToyField()
        baseline_buffers = {name: value.clone() for name, value in original.named_buffers()}
        original.train()
        original.dropout.eval()  # Restore mixed modes, not only root.training.
        before_modes = [part.training for part in original.modules()]
        before_rng = torch.random.get_rng_state().clone()
        normal = run_stage0_rollout(sampler(), original, features(4), shape=(1, 34, 2), seed=317)
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        self.assertFalse(normal["committed"].requires_grad)
        self.assertEqual(normal["counts"]["forward_network_calls"], 800)
        self.assertEqual(normal["committed"].shape, (1, 60, 2))
        gradients = []
        for mode in ("grad", "checkpoint"):
            model = copy.deepcopy(original)
            callback = {"calls": 0}
            def before():
                callback["calls"] += 1
            # Explicit differentiable mode must also work under ambient no_grad.
            with torch.no_grad():
                result = run_stage0_rollout(sampler(), model, features(4), shape=(1, 34, 2),
                                           mode=mode, seed=317, before_forward=before)
            self.assertTrue(torch.equal(result["committed"], normal["committed"]))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(result["outputs"], normal["outputs"])))
            self.assertEqual(callback["calls"], 800)
            self.assertEqual([part.training for part in model.modules()], before_modes)
            result["committed"].square().mean().backward()
            gradients.append([p.grad.clone() for p in model.parameters()])
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients[-1]))
            self.assertEqual([part.training for part in model.modules()], before_modes)
            self.assertEqual(vars(model.opt), vars(original.opt))
            self.assertTrue(all(model.seen_eval))
            for name, value in model.named_buffers():
                self.assertTrue(torch.equal(value, baseline_buffers[name]))
            self.assertEqual(callback["calls"], result["counts"]["model_forward_calls_total"])
            if mode == "checkpoint":
                self.assertGreater(callback["calls"], 800)
            self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        for plain, rematerialized in zip(*gradients):
            torch.testing.assert_close(plain, rematerialized, rtol=0, atol=0)

    def test_prefix_ownership_tail_direct_loss_and_cross_window_gradient(self):
        result = run_stage0_rollout(sampler(), ToyField(), features(4), shape=(1, 34, 2),
                                   mode="checkpoint", seed=918)
        self.assertFalse(result["prefix_history"][0]["outpainting_mask"].any())
        self.assertEqual(result["commit_slices"], [(0, 30), (20, 30), (20, 30), (20, 30)])
        for index in range(1, 4):
            prefix = result["prefix_history"][index]
            self.assertTrue(torch.equal(prefix["gt"][:, :20], result["outputs"][index - 1][:, 10:30]))
            self.assertFalse(prefix["outpainting_mask"][:, 20:].any())
            self.assertFalse(prefix["gt"][:, 20:].any())
        last_loss = result["outputs"][-1][:, 20:30].square().mean()
        to_outputs = torch.autograd.grad(last_loss, result["outputs"], retain_graph=True)
        for gradient in to_outputs:
            self.assertEqual(float(gradient[:, 30:].abs().sum()), 0.0)
        self.assertGreater(float(to_outputs[0][:, 10:30].abs().sum()), 0.0)
        direct = torch.autograd.grad(result["committed"].sum(), result["outputs"], retain_graph=True)
        self.assertTrue(all(float(gradient[:, 30:].abs().sum()) == 0 for gradient in direct))

    def test_self_history_warmup_is_generated_constant_and_four_windows_stay_live(self):
        model = ToyField()
        normal = run_stage0_rollout(sampler(), model, features(5), shape=(1, 34, 2),
                                   branch="self_history", mode="normal", seed=182)
        result = run_stage0_rollout(sampler(), model, features(5), shape=(1, 34, 2),
                                   branch="self_history", mode="checkpoint", seed=182)
        self.assertEqual(result["committed"].shape, (1, 40, 2))
        self.assertEqual(result["counts"]["forward_network_calls"], 1000)
        self.assertEqual(result["commit_slices"], [(20, 30)] * 4)
        self.assertFalse(result["warmup_output"].requires_grad)
        self.assertFalse(result["prefix_history"][0]["gt"].requires_grad)
        self.assertTrue(torch.equal(result["prefix_history"][0]["gt"][:, :20], result["warmup_output"][:, 10:30]))
        self.assertTrue(torch.equal(normal["committed"], result["committed"]))
        gradient = torch.autograd.grad(result["outputs"][-1][:, 20:30].square().mean(), result["outputs"][0])[0]
        self.assertGreater(float(gradient[:, 10:30].abs().sum()), 0.0)
        self.assertEqual(float(gradient[:, 30:].abs().sum()), 0.0)

    def test_source_window_noise_and_outputs_are_paired_across_history_branches(self):
        class NoiseSpy(ToyField):
            def __init__(self):
                super().__init__()
                self.window_initial_states = []

            def forward(self, state, *args, **kwargs):
                if len(self.seen_eval) % 200 == 0:
                    self.window_initial_states.append(state.detach().clone())
                return super().forward(state, *args, **kwargs)

        cold_model, self_model = NoiseSpy(), NoiseSpy()
        before_rng = torch.random.get_rng_state().clone()
        cold = run_stage0_rollout(sampler(), cold_model, features(4), shape=(1, 34, 2),
                                 branch="cold_start", mode="checkpoint", seed=381)
        continuation = run_stage0_rollout(sampler(), self_model, features(5), shape=(1, 34, 2),
                                         branch="self_history", mode="checkpoint", seed=381)
        self.assertEqual(cold["source_window_indices"], [0, 1, 2, 3])
        self.assertEqual(cold["window_seeds"], [381, 382, 383, 384])
        self.assertEqual(continuation["source_window_indices"], [0, 1, 2, 3, 4])
        self.assertEqual(continuation["window_seeds"], [381, 382, 383, 384, 385])
        self.assertTrue(torch.equal(cold["outputs"][0], continuation["warmup_output"]))
        for source_index in range(4):
            self.assertTrue(torch.equal(cold_model.window_initial_states[source_index],
                                        self_model.window_initial_states[source_index]))
            # Bind the captured actual sampler inputs to the declared per-window
            # RNG, including its second draw for the known-prefix noise path.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(381 + source_index)
                expected = torch.randn(1, 34, 2)
                known_noise = torch.randn_like(expected)
                if source_index:
                    expected[:, :20] = known_noise[:, :20]
            self.assertTrue(torch.equal(cold_model.window_initial_states[source_index], expected))
            if source_index:
                self.assertTrue(torch.equal(cold["outputs"][source_index],
                                            continuation["outputs"][source_index - 1]))
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))

    def test_no_target_argument_or_feature_side_channel_and_no_short_proxy(self):
        self.assertNotIn("gt", inspect.signature(run_stage0_rollout).parameters)
        for key in ("gt", "target", "motion", "y"):
            rows = features(4)
            rows[0][key] = torch.ones(1, 34, 2)
            with self.assertRaisesRegex(ValueError, "forbidden"):
                run_stage0_rollout(sampler(), ToyField(), rows, shape=(1, 34, 2))
        rows = features(4)
        rows[0]["add_cond"]["gt"] = torch.ones(1, 34, 2)
        with self.assertRaisesRegex(ValueError, "forbidden"):
            run_stage0_rollout(sampler(), ToyField(), rows, shape=(1, 34, 2))
        short = sampler()
        short.sample_steps = 4
        with self.assertRaisesRegex(ValueError, "RK4/50"):
            run_stage0_rollout(short, ToyField(), features(4), shape=(1, 34, 2))

    def test_eval_options_and_rng_restore_when_resource_callback_raises(self):
        model = ToyField()
        before_modes = [part.training for part in model.modules()]
        before_options = vars(model.opt).copy()
        before_rng = torch.random.get_rng_state().clone()
        calls = {"count": 0}
        def abort():
            calls["count"] += 1
            if calls["count"] == 3:
                raise RuntimeError("bounded resource guard")
        with self.assertRaisesRegex(RuntimeError, "bounded resource guard"):
            run_stage0_rollout(sampler(), model, features(4), shape=(1, 34, 2),
                               mode="checkpoint", seed=27, before_forward=abort)
        self.assertEqual([part.training for part in model.modules()], before_modes)
        self.assertEqual(vars(model.opt), before_options)
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))

    def test_checkpoint_replay_callback_abort_restores_callers_current_state(self):
        model = ToyField()
        calls = {"count": 0}
        def abort_on_replay():
            calls["count"] += 1
            if calls["count"] == 801:
                raise RuntimeError("bounded replay guard")
        result = run_stage0_rollout(sampler(), model, features(4), shape=(1, 34, 2),
                                   mode="checkpoint", seed=29, before_forward=abort_on_replay)
        # Backward happens after returning the graph, possibly under different
        # caller modes/options. Replay must restore that current caller state.
        model.train()
        model.dropout.eval()
        model.opt.gesture_only = True
        before_modes = [part.training for part in model.modules()]
        before_options = vars(model.opt).copy()
        before_buffers = {name: value.clone() for name, value in model.named_buffers()}
        before_rng = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, "bounded replay guard"):
            result["committed"].square().mean().backward()
        self.assertEqual(calls["count"], 801)
        self.assertEqual(result["counts"]["model_forward_calls_total"], 800)
        self.assertEqual([part.training for part in model.modules()], before_modes)
        self.assertEqual(vars(model.opt), before_options)
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        for name, value in model.named_buffers():
            self.assertTrue(torch.equal(value, before_buffers[name]))

    def test_unexpected_eval_buffer_write_is_restored_and_rejected(self):
        class MutatingField(ToyField):
            def forward(self, *args, **kwargs):
                self.bn.running_mean.add_(1)
                return super().forward(*args, **kwargs)
        model = MutatingField()
        before_modes = [part.training for part in model.modules()]
        before_options = vars(model.opt).copy()
        before_buffers = {name: value.clone() for name, value in model.named_buffers()}
        before_rng = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, "modified model buffers; restored and rejected"):
            run_stage0_rollout(sampler(), model, features(4), shape=(1, 34, 2),
                               mode="checkpoint", seed=31)
        self.assertEqual([part.training for part in model.modules()], before_modes)
        self.assertEqual(vars(model.opt), before_options)
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        for name, value in model.named_buffers():
            self.assertTrue(torch.equal(value, before_buffers[name]))


if __name__ == "__main__":
    unittest.main()
