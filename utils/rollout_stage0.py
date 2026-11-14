"""Zero-update four-window RK4/50 graphs with generated history only.

The production sampler remains unchanged. Ordinary mode uses its decorated
entry point; differentiable modes use its original __wrapped__ implementation.
Targets belong to the external loss and are never accepted by this API.
"""
from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral
import sys

import torch
from torch.utils.checkpoint import checkpoint

from utils.window_stitching import make_prefix_inpaint


WINDOW_FRAMES = 34
PREFIX_FRAMES = 20
LOOKAHEAD_FRAMES = 4
ROLLOUT_WINDOWS = 4
RK4_STEPS = 50
_MODE_OPTIONS = ("expression_only", "expCondition_gesture_only", "gesture_only")
_FEATURE_KEYS = {"audio_emb", "person_id", "length", "add_cond", "pe_type"}


def _copy_features(features):
    """Copy containers without accepting a hidden motion/GT side channel."""
    copied = []
    for item in features:
        if not isinstance(item, dict) or set(item) - _FEATURE_KEYS:
            raise ValueError("Rollout accepts only audio/style features; y, gt and targets are forbidden")
        local = dict(item)
        if "add_cond" in local:
            if not isinstance(local["add_cond"], dict) or set(local["add_cond"]) - {"pretrain_aud_feat"}:
                raise ValueError("Only pretrained audio is supported in add_cond; motion targets are forbidden")
            local["add_cond"] = dict(local["add_cond"])
        for key, value in local.items():
            values = value.values() if key == "add_cond" else [value]
            for tensor in values:
                if torch.is_tensor(tensor):
                    if tensor.requires_grad:
                        raise ValueError("Stage-0 audio/style inputs must be constant tensors")
                    if not torch.isfinite(tensor).all():
                        raise ValueError("Stage-0 features must be finite")
        copied.append(local)
    return copied


class _EvaluationGuard:
    """Keep recomputation in eval mode even after the rollout function returns.

    Buffer copies are made once when the graph is created, not at every field
    evaluation. Read-only calls do not copy buffers back or bump their version
    counters. An unexpected buffer write is restored and rejects that call.
    """
    def __init__(self, model, before_forward, counts):
        self.model = model
        self.modules = tuple(model.modules())
        self.before_forward = before_forward
        self.counts = counts
        self.options = []
        seen = set()
        for module in self.modules:
            opt = getattr(module, "opt", None)
            if opt is not None and id(opt) not in seen:
                seen.add(id(opt))
                self.options.append((opt, {key: getattr(opt, key) for key in _MODE_OPTIONS if hasattr(opt, key)}))
        self.buffers = []
        for module in self.modules:
            for name, tensor in module._buffers.items():
                self.buffers.append((module, name, tensor,
                                     None if tensor is None else tensor.detach().clone(),
                                     None if tensor is None else tensor._version))

    def _changed_buffers(self):
        changed = []
        for module, name, original, value, version in self.buffers:
            current = module._buffers.get(name)
            if current is not original or (current is not None and current._version != version):
                changed.append((module, name, original, value))
        return changed

    @staticmethod
    def _restore_buffers(changed):
        with torch.no_grad():
            for module, name, original, value in changed:
                module._buffers[name] = original
                # Never copy an unchanged BN/PE buffer: autograd may have saved
                # the original tensor and its version for a later backward.
                if original is not None and not torch.equal(original, value):
                    original.copy_(value)

    @contextmanager
    def evaluation(self):
        if self._changed_buffers():
            raise RuntimeError("Model buffers changed outside the zero-update stage-0 scope")
        modes = [(module, module.training) for module in self.modules]
        current_options = [(opt, {key: getattr(opt, key) for key in values}) for opt, values in self.options]
        for module, _ in modes:
            module.training = False
        for opt, values in self.options:
            for key, value in values.items():
                setattr(opt, key, value)
        try:
            yield
        finally:
            error_in_flight = sys.exc_info()[0] is not None
            changed = self._changed_buffers()
            self._restore_buffers(changed)
            for opt, values in current_options:
                for key, value in values.items():
                    setattr(opt, key, value)
            for module, mode in modes:
                module.training = mode
            if changed and not error_in_flight:
                raise RuntimeError("Eval-mode stage-0 forward modified model buffers; restored and rejected")

    def __call__(self, state, timesteps, **kwargs):
        with self.evaluation():
            if self.before_forward is not None:
                self.before_forward()
            self.counts["model_forward_calls_total"] += 1
            return self.model(state, timesteps=timesteps, **kwargs)


def _validate_sampler(sampler):
    if sampler.sample_steps != RK4_STEPS or not sampler.use_rk4:
        raise ValueError("Stage 0 requires the unchanged complete RK4/50 sampler")
    if not sampler.prefix_condition:
        raise ValueError("Stage 0 requires explicit prefix conditioning")
    if any(getattr(sampler, key, 0) != 0 for key in (
            "transition_blend", "rotation_speed_limit_deg", "rotation_smoothing_strength")):
        raise ValueError("Stage 0 requires pure output without release blend or motion repair")
    if not hasattr(type(sampler).sample_with_inpaint, "__wrapped__"):
        raise ValueError("The production sampler's differentiable implementation is unavailable")


def run_stage0_rollout(sampler, model, features, *, shape, branch="cold_start",
                       mode="normal", seed=0, device=None, before_forward=None):
    """Build or replay a four-window generated-history chain, without targets.

    cold_start consumes four feature windows and commits 0:30, then 20:30
    three times (60 frames). self_history consumes five: a same-model no-grad
    warm-up followed by four differentiable 20:30 commits (40 frames). The
    warm-up is constant; every history connection inside those four is live.

    Returned tensors retain their graphs in grad/checkpoint modes. The mutable
    counts dict includes checkpoint replay calls after a later backward. Model
    weights/buffers must not be updated between building and using that graph.
    Each physical source window resets its noise RNG to seed + window index:
    cold windows are 0..3; self_history warms up 0, then differentiates 1..4.
    """
    _validate_sampler(sampler)
    if branch not in {"cold_start", "self_history"}:
        raise ValueError("branch must be cold_start or self_history")
    if mode not in {"normal", "grad", "checkpoint"}:
        raise ValueError("mode must be normal, grad or checkpoint")
    if len(shape) != 3 or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in shape) or shape[1] != WINDOW_FRAMES:
        raise ValueError("shape must be positive (batch, 34, channels)")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    shape = tuple(int(v) for v in shape)
    features = _copy_features(features)
    required = ROLLOUT_WINDOWS + (branch == "self_history")
    if len(features) != required:
        raise ValueError(f"{branch} requires exactly {required} feature windows")
    device = torch.device(sampler._infer_device(features[0], device))
    for row in features:
        if "audio_emb" not in row or row["audio_emb"].shape[:2] != shape[:2]:
            raise ValueError("Every window needs audio_emb with matching batch and 34 frames")
        for key in ("audio_emb", "person_id", "length"):
            if key in row and torch.is_tensor(row[key]) and row[key].device != device:
                raise ValueError("All feature tensors must be on the explicit rollout device")
        if "pretrain_aud_feat" in row.get("add_cond", {}):
            feat = row["add_cond"]["pretrain_aud_feat"]
            if feat.shape[:2] != shape[:2] or feat.device != device:
                raise ValueError("HuBERT feature shape/device disagrees with the rollout")
    counts = {"model_forward_calls_total": 0, "forward_network_calls": 0,
              "rk4_steps_per_window": RK4_STEPS, "nfe_per_complete_window": 200,
              "gradient_windows": 0 if mode == "normal" else 4,
              "warmup_windows": int(branch == "self_history")}
    guarded_model = _EvaluationGuard(model, before_forward, counts)

    def rematerialized(state, timesteps, **model_kwargs):
        explicit_gt = model_kwargs["y"]["gt"]

        def velocity(x, prefix_gt):
            local = dict(model_kwargs)
            local["y"] = {"gt": prefix_gt,
                          "outpainting_mask": model_kwargs["y"]["outpainting_mask"]}
            return guarded_model(x, timesteps=timesteps, **local)

        return checkpoint(velocity, state, explicit_gt, use_reentrant=False,
                          preserve_rng_state=True)

    def empty_prefix():
        template = torch.zeros(shape, device=device)
        return {"gt": template, "outpainting_mask": torch.zeros_like(template, dtype=torch.bool)}

    def sample(row, prefix, differentiable, source_window_index):
        window_seed = int(seed) + source_window_index
        torch.random.default_generator.manual_seed(window_seed)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(window_seed)
        kwargs = dict(row)
        kwargs["y"] = prefix
        if differentiable:
            velocity = rematerialized if mode == "checkpoint" else guarded_model
            with torch.enable_grad():
                return type(sampler).sample_with_inpaint.__wrapped__(
                    sampler, velocity, shape, kwargs, prefix, progress=False, device=device)
        return sampler.sample_with_inpaint(guarded_model, shape, kwargs, prefix,
                                          progress=False, device=device)

    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    outputs, prefixes, commit_slices, pieces = [], [], [], []
    warmup = None
    with torch.random.fork_rng(devices=cuda_devices, enabled=True), torch.set_grad_enabled(mode != "normal"):
        prefix = empty_prefix()
        if branch == "self_history":
            warmup = sample(features[0], prefix, False, 0).detach()
            prefix = make_prefix_inpaint(torch.zeros_like(warmup), warmup, PREFIX_FRAMES,
                                         lookahead_frames=LOOKAHEAD_FRAMES)
            active_features = features[1:]
        else:
            active_features = features
        for index, row in enumerate(active_features):
            prefixes.append(prefix)
            source_window_index = index + int(branch == "self_history")
            output = sample(row, prefix, mode != "normal", source_window_index)
            if not torch.isfinite(output).all():
                raise RuntimeError("Stage-0 sampler returned nonfinite output")
            known = prefix["outpainting_mask"]
            if not torch.equal(output[known], prefix["gt"][known]):
                raise RuntimeError("Stage-0 sampler did not preserve generated-history identity")
            outputs.append(output)
            start, end = (0, 30) if branch == "cold_start" and index == 0 else (20, 30)
            commit_slices.append((start, end))
            pieces.append(output[:, start:end])
            if index < ROLLOUT_WINDOWS - 1:
                prefix = make_prefix_inpaint(torch.zeros_like(output), output, PREFIX_FRAMES,
                                             lookahead_frames=LOOKAHEAD_FRAMES)
        committed = torch.cat(pieces, dim=1)
    counts["forward_network_calls"] = counts["model_forward_calls_total"]
    if counts["forward_network_calls"] != 200 * required:
        raise RuntimeError("Stage-0 forward did not execute every expected RK4/50 field call")
    return {"outputs": outputs, "prefix_history": prefixes,
            "committed": committed, "commit_slices": commit_slices,
            "warmup_output": warmup, "branch": branch, "mode": mode,
            "seed": int(seed), "source_window_indices": list(range(required)),
            "window_seeds": [int(seed) + index for index in range(required)],
            "seed_rule": "seed + source_window_index; reset per window in both paired paths",
            "counts": counts}
