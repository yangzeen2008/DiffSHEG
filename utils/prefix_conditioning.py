"""Shared contracts for explicit known-prefix Flow Matching."""

from __future__ import annotations

import torch


def validate_prefix_configuration(
    *,
    enabled: bool,
    n_poses: int,
    stride: int,
    prefix_frames: int,
    free_only: bool,
    unconditional_probability: float,
    context_noise_std: float,
    eval_unconditional_samples: int,
    training: bool,
    no_fgd: bool,
    lookahead_frames: int = 0,
) -> None:
    """Reject prefix contracts that can silently optimize the wrong task."""
    lookahead = int(lookahead_frames)
    if lookahead < 0:
        raise ValueError("--fm_future_lookahead_frames must be non-negative")
    if not enabled:
        if free_only:
            raise ValueError(
                "--fm_prefix_loss_free_only requires --fm_prefix_condition"
            )
        if lookahead:
            raise ValueError(
                "--fm_future_lookahead_frames requires --fm_prefix_condition"
            )
        return

    expected_prefix = int(n_poses) - int(stride) - lookahead
    if not 0 < int(prefix_frames) < int(n_poses):
        raise ValueError("--fm_prefix_frames must be between 1 and n_poses - 1")
    if int(prefix_frames) != expected_prefix:
        raise ValueError(
            "--fm_prefix_frames must match n_poses - stride - lookahead so "
            "training and sequential inference share one commit boundary "
            f"({expected_prefix} expected)"
        )
    if not 0.0 <= float(unconditional_probability) <= 1.0:
        raise ValueError("--fm_prefix_unconditional_prob must be in [0, 1]")
    if float(context_noise_std) < 0.0:
        raise ValueError("--fm_prefix_context_noise_std must be non-negative")
    if int(eval_unconditional_samples) < 0:
        raise ValueError("--fm_eval_unconditional_samples must be non-negative")
    if training and not no_fgd:
        raise ValueError(
            "Prefix-future training validation requires --no_fgd; evaluate FGD "
            "separately on complete sequential rollouts"
        )


def normalize_prefix_condition(
    template: torch.Tensor,
    condition: dict | None,
) -> dict[str, torch.Tensor]:
    """Return one canonical condition, including for an unknown first window."""
    if condition is None:
        return {
            "gt": torch.zeros_like(template),
            "outpainting_mask": torch.zeros_like(template, dtype=torch.bool),
        }
    if not isinstance(condition, dict):
        raise TypeError("prefix condition must be a dict or None")
    if len(condition) == 0:
        return {
            "gt": torch.zeros_like(template),
            "outpainting_mask": torch.zeros_like(template, dtype=torch.bool),
        }
    has_gt = condition.get("gt") is not None
    has_mask = condition.get("outpainting_mask") is not None
    if has_gt != has_mask:
        raise ValueError("prefix condition requires both gt and outpainting_mask")
    if not has_gt:
        return {
            "gt": torch.zeros_like(template),
            "outpainting_mask": torch.zeros_like(template, dtype=torch.bool),
        }
    gt = condition["gt"].to(device=template.device, dtype=template.dtype)
    mask = condition["outpainting_mask"].to(device=template.device, dtype=torch.bool)
    if gt.shape != template.shape or mask.shape != template.shape:
        raise ValueError("prefix condition must match the model input shape")
    return {"gt": gt, "outpainting_mask": mask}


def make_ground_truth_prefix_condition(motion: torch.Tensor, prefix_frames: int) -> dict[str, torch.Tensor]:
    """Deterministic diagnostic prefix; do not shift the sampler's RNG stream."""
    if not 0 <= int(prefix_frames) <= motion.shape[1]:
        raise ValueError("Ground-truth prefix length is outside the window")
    mask = torch.zeros_like(motion, dtype=torch.bool)
    mask[:, :int(prefix_frames)] = True
    return {"gt": motion, "outpainting_mask": mask}


def make_training_prefix_condition(
    motion: torch.Tensor,
    *,
    prefix_frames: int,
    unconditional_probability: float,
    context_noise_std: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Mix conditional future prediction with true no-prefix first windows."""
    if not 0.0 <= unconditional_probability <= 1.0:
        raise ValueError("unconditional_probability must be in [0, 1]")
    if context_noise_std < 0:
        raise ValueError("context_noise_std must be non-negative")
    prefix = min(max(0, int(prefix_frames)), motion.shape[1])
    mask = torch.zeros_like(motion, dtype=torch.bool)
    conditional_rows = torch.rand(motion.shape[0], device=motion.device) >= float(
        unconditional_probability
    )
    if prefix > 0:
        mask[conditional_rows, :prefix] = True
    context = motion
    if context_noise_std > 0:
        noise = torch.randn_like(motion) * float(context_noise_std)
        context = torch.where(mask, motion + noise, motion)
    return {"gt": context, "outpainting_mask": mask}


def known_frame_mask(condition: dict[str, torch.Tensor]) -> torch.Tensor:
    """Frames are known only when every feature channel is constrained."""
    return condition["outpainting_mask"].all(dim=-1)


def anchor_known_prefix(
    prediction: torch.Tensor,
    target: torch.Tensor,
    condition: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    """Mirror inference clamping before computing temporal derivatives."""
    if condition is None:
        return prediction
    mask = condition["outpainting_mask"]
    return torch.where(mask, condition['gt'].detach(), prediction)


def prediction_frame_mask(
    valid_frames: torch.Tensor,
    condition: dict[str, torch.Tensor] | None,
    *,
    free_only: bool,
) -> torch.Tensor:
    weights = valid_frames.clone()
    if free_only and condition is not None:
        weights = weights * (~known_frame_mask(condition)).to(weights.dtype)
    return weights


def future_derivative_mask(
    valid_frames: torch.Tensor,
    condition: dict[str, torch.Tensor] | None,
    *,
    order: int,
) -> torch.Tensor:
    """Select derivatives whose final endpoint is generated, including boundary."""
    if order <= 0:
        raise ValueError("order must be positive")
    mask = valid_frames[:, :-order] * valid_frames[:, order:]
    if condition is not None:
        endpoint_is_free = ~known_frame_mask(condition)[:, order:]
        mask = mask * endpoint_is_free.to(mask.dtype)
    return mask
