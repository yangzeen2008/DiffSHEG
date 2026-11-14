"""Frozen-v1-compatible RK4/50 graph with direct commit ownership probes.

The rollout body is deliberately copied from E154 v1 so its 68 hash-bound source
files stay unchanged. Its only structural extension is exposing the actual four
views supplied to torch.cat as ``commit_pieces``. Sampling, seeds, history,
evaluation guards and checkpoint behavior are inherited without modification.

The ownership proof is split at those actual views: committed chunk -> pieces,
then each piece -> its own full output. This preserves the local Jacobian proof
while avoiding v1's zero-gradient traversal through later rollout windows.
"""
from __future__ import annotations

from numbers import Integral

import torch
from torch.utils.checkpoint import checkpoint

from utils.rollout_stage0 import (
    _copy_features, _EvaluationGuard, _validate_sampler,
    LOOKAHEAD_FRAMES, PREFIX_FRAMES, RK4_STEPS, ROLLOUT_WINDOWS, WINDOW_FRAMES,
)
from utils.window_stitching import make_prefix_inpaint


def run_stage0_rollout_optimized(sampler, model, features, *, shape, branch="cold_start",
                               mode="normal", seed=0, device=None, before_forward=None):
    """Run the frozen v1 rollout, additionally returning its actual cat inputs."""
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
            "commit_pieces": pieces,
            "warmup_output": warmup, "branch": branch, "mode": mode,
            "seed": int(seed), "source_window_indices": list(range(required)),
            "window_seeds": [int(seed) + index for index in range(required)],
            "seed_rule": "seed + source_window_index; reset per window in both paired paths",
            "counts": counts}


@torch.enable_grad()
def verify_direct_commit_ownership(result):
    """Prove both local Jacobians on the actual retained graph, with no replay.

    For each chunk, d(chunk.sum)/d(all cat inputs) must be one on exactly its
    own input and zero on all other inputs. Then d(piece.sum)/d(own output)
    must be one exactly on the frozen committed slice and zero everywhere else.
    Detached, reordered or merely value-matching replacement tensors fail.
    Existing parameter gradients, model state and the retained graph are kept.
    """
    branch = result.get("branch")
    if branch not in {"cold_start", "self_history"}:
        raise ValueError("Ownership proof needs an explicit frozen history branch")
    outputs = result.get("outputs", [])
    pieces = result.get("commit_pieces", [])
    slices = result.get("commit_slices", [])
    expected_slices = [(0, 30), (20, 30), (20, 30), (20, 30)] if branch == "cold_start" else [(20, 30)] * 4
    if len(outputs) != 4 or len(pieces) != 4 or list(slices) != expected_slices:
        raise ValueError("Ownership proof requires the exact four frozen commit slices")
    committed = result.get("committed")
    if (not torch.is_tensor(committed) or committed.ndim != 3 or not committed.requires_grad
            or committed.shape[0] < 1 or committed.shape[2] < 1
            or committed.shape[1] != (60 if branch == "cold_start" else 40)):
        raise ValueError("Ownership proof requires the complete differentiable committed tensor")
    shape = (committed.shape[0], WINDOW_FRAMES, committed.shape[2])
    for output, piece, (start, end) in zip(outputs, pieces, slices):
        if (not torch.is_tensor(output) or not torch.is_tensor(piece)
                or tuple(output.shape) != shape or tuple(piece.shape) != (shape[0], end-start, shape[2])
                or not output.requires_grad or not piece.requires_grad
                or output.device != committed.device or piece.device != committed.device
                or output.dtype != committed.dtype or piece.dtype != committed.dtype):
            raise ValueError("Ownership inputs must be the live, shape-matched outputs and commit pieces")
        if not torch.isfinite(output).all() or not torch.equal(piece, output[:, start:end]):
            raise RuntimeError("Commit piece values differ from the required output slice")
    if not torch.equal(committed, torch.cat(pieces, dim=1)):
        raise RuntimeError("Committed values differ from the actual declared pieces")
    counts = result.get("counts", {})
    before_calls = counts.get("model_forward_calls_total")
    if not isinstance(before_calls, int) or before_calls < 0:
        raise ValueError("Ownership proof requires the rollout field-call counter")
    checks, offset = [], 0
    try:
        for index, (output, piece, (start, end)) in enumerate(zip(outputs, pieces, slices)):
            width = end - start
            local_loss = committed[:, offset:offset+width].sum()
            routes = torch.autograd.grad(local_loss, pieces, allow_unused=True, retain_graph=True)
            for target_index, (value, target) in enumerate(zip(routes, pieces)):
                expected = torch.ones_like(target) if target_index == index else torch.zeros_like(target)
                if value is None or not torch.equal(value, expected):
                    raise RuntimeError("Committed chunk does not route exclusively to its actual cat input")
            value = torch.autograd.grad(piece.sum(), output, allow_unused=True, retain_graph=True)[0]
            expected = torch.zeros_like(output)
            expected[:, start:end] = 1
            if value is None or not torch.equal(value, expected):
                raise RuntimeError("Commit piece does not own exactly the required full-output slice")
            checks.append({"local_gradient_l1": float(value.abs().sum()),
                           "lookahead_output_gradient_max": float(value[:, 30:].abs().max()),
                           "piece_route_gradient_l1": [float(gradient.abs().sum()) for gradient in routes],
                           "commit_slice": [start, end], "extra_field_calls": 0})
            offset += width
    finally:
        if counts["model_forward_calls_total"] != before_calls:
            raise RuntimeError("Direct ownership proof unexpectedly recomputed rollout fields")
    return checks
