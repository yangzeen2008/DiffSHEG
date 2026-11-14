"""Layout-aware temporal weighting for long-form gesture training."""

from __future__ import annotations

import math

import torch

from datasets.beat_bvh_layout import (
    CANONICAL_SPINE_NECK_141_JOINTS,
    SYNC_V1_141_JOINTS,
)


ARM_CHAIN_NAMES = {
    "RShoulder", "RArm", "RArm1", "RHand",
    "LShoulder", "LArm", "LArm1", "LHand",
}
FOREARM_NAMES = {"RArm1", "LArm1"}


def validate_auxiliary_options(opt):
    """Reject invalid/ineffective v5 settings before a training run starts."""
    weights = [float(getattr(opt, 'expression_' + name + '_loss_weight', 0.))
               for name in ('vel','acc','jerk')]
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('Expression temporal weights must be finite and nonnegative')
    interval = int(getattr(opt,'gradient_diagnostics_every',0))
    maximum = int(getattr(opt,'gradient_diagnostics_max_batches',3))
    if interval < 0 or maximum < 0:
        raise ValueError('Gradient diagnostic bounds cannot be negative')
    if interval and maximum:
        if not getattr(opt,'flow_matching',False) or getattr(opt,'multiprocessing_distributed',False):
            raise ValueError('Gradient diagnostics require single-process Flow Matching')
    joint = (getattr(opt,'net_dim_pose',0) > getattr(opt,'split_pos',0)
             and not getattr(opt,'expression_only',False)
             and not getattr(opt,'gesCondition_expression_only',False))
    if (joint and getattr(opt,'flow_matching',False)
            and getattr(opt,'fm_joint_expression_temporal',False) and any(weights)
            and not getattr(opt,'add_vel_loss',False)):
        raise ValueError('Joint expression temporal supervision requires add_vel_loss')


def expression_temporal_errors(prediction, target, split_pos, std):
    """Per-frame derivative MSE in raw coefficient units, never angular units.

    Mean cancels under differentiation. Use the exact normalization std, without
    rotation's std floor, since expression preprocessing has a different contract.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching [batch,time,features] tensors')
    if not 0 < split_pos < prediction.shape[-1]:
        raise ValueError('Joint expression loss requires gesture and expression channels')
    scale = torch.as_tensor(std, dtype=prediction.dtype, device=prediction.device)
    if (scale.shape != (prediction.shape[-1] - split_pos,)
            or not torch.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('Expression normalization std must be finite, positive and match expression channels')
    pred = prediction[..., split_pos:] * scale
    truth = target[..., split_pos:] * scale
    errors = []
    for order in range(1, 4):
        pred, truth = pred[:,1:] - pred[:,:-1], truth[:,1:] - truth[:,:-1]
        errors.append((pred-truth).square().mean(dim=-1))
    return errors


def gesture_joint_names(cache_name: str, joint_count: int) -> tuple[str, ...]:
    if joint_count != 47:
        return tuple(f"joint_{index}" for index in range(joint_count))
    if str(cache_name).endswith("_sync_v1"):
        return SYNC_V1_141_JOINTS
    return CANONICAL_SPINE_NECK_141_JOINTS


def temporal_joint_weights(
    cache_name: str,
    joint_count: int,
    *,
    arm_weight: float,
    forearm_weight: float,
    device,
    dtype,
) -> torch.Tensor:
    if arm_weight <= 0 or forearm_weight <= 0:
        raise ValueError("Temporal joint weights must be positive")
    names = gesture_joint_names(cache_name, joint_count)
    weights = torch.ones(joint_count, device=device, dtype=dtype)
    for index, name in enumerate(names):
        if name in ARM_CHAIN_NAMES:
            weights[index] = float(arm_weight)
        if name in FOREARM_NAMES:
            weights[index] = float(forearm_weight)
    return weights


def temporal_frame_weights(
    frame_count: int,
    *,
    free_tail_frames: int,
    free_tail_weight: float,
    boundary_prefix_frames: int,
    boundary_radius: int,
    boundary_weight: float,
    derivative_order: int = 1,
    device,
    dtype,
) -> torch.Tensor:
    """Weight the actual 24-known/10-free inference boundary during training."""
    if min(free_tail_weight, boundary_weight) <= 0:
        raise ValueError("Temporal frame weights must be positive")
    weights = torch.ones(frame_count, device=device, dtype=dtype)
    if free_tail_frames > 0:
        weights[max(0, frame_count - int(free_tail_frames)):] *= float(free_tail_weight)
    if boundary_prefix_frames > 0 and frame_count:
        center = min(
            frame_count - 1,
            max(0, int(boundary_prefix_frames) - int(derivative_order)),
        )
        radius = max(0, int(boundary_radius))
        weights[max(0, center - radius):min(frame_count, center + radius + 1)] *= float(
            boundary_weight
        )
    return weights


def weighted_vector_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    joint_weights: torch.Tensor,
) -> torch.Tensor:
    """Return one weighted angular-vector MSE per batch item and frame."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Expected matching [batch,time,joint,xyz] tensors")
    if joint_weights.shape != (prediction.shape[2],):
        raise ValueError("joint_weights do not match the joint dimension")
    per_joint = torch.square(prediction - target).mean(dim=-1)
    return (per_joint * joint_weights).sum(dim=-1) / joint_weights.sum()


def topk_temporal_tail_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    joint_indices: tuple[int, ...],
    *,
    fraction: float,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average the worst angular-vector errors instead of hiding them in the mean."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if not joint_indices:
        return prediction.new_zeros(())
    per_joint = torch.square(prediction - target).mean(dim=-1)
    selected = per_joint[:, :, list(joint_indices)]
    if frame_mask is None:
        selected = selected.flatten(start_dim=1)
        count = max(1, int(math.ceil(selected.shape[1] * float(fraction))))
        return torch.topk(selected, count, dim=1, largest=True, sorted=False).values.mean()

    if frame_mask.shape != prediction.shape[:2]:
        raise ValueError('frame_mask must match the batch/time dimensions')
    losses = []
    for batch_index in range(selected.shape[0]):
        valid = selected[batch_index, frame_mask[batch_index].bool()].flatten()
        if valid.numel() == 0:
            continue
        count = max(1, int(math.ceil(valid.numel() * float(fraction))))
        losses.append(torch.topk(valid, count, largest=True, sorted=False).values.mean())
    return torch.stack(losses).mean() if losses else prediction.new_zeros(())
