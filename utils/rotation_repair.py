"""Bounded SO(3) safety repair for generated axis-angle motion."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import torch

import datasets.rotation_converter as rot_cvt


def parse_joint_indices(value, joint_count: int) -> tuple[int, ...]:
    """Parse a comma-separated joint list, preserving order and uniqueness."""
    if value is None or value == "":
        return tuple(range(joint_count))
    if isinstance(value, str):
        items: Iterable[int] = (int(item.strip()) for item in value.split(",") if item.strip())
    else:
        items = (int(item) for item in value)
    result = tuple(dict.fromkeys(items))
    invalid = [index for index in result if index < 0 or index >= joint_count]
    if invalid:
        raise ValueError(f"Rotation repair joint indices out of range: {invalid}")
    return result


def repair_axis_angle_motion(
    motion: torch.Tensor,
    mean: np.ndarray | torch.Tensor,
    std: np.ndarray | torch.Tensor,
    *,
    gesture_dim: int,
    max_speed_degrees: float = 0.0,
    smoothing_strength: float = 0.0,
    joint_indices: Sequence[int] | str | None = None,
    start_frames: Sequence[int] | None = None,
) -> torch.Tensor:
    """Repair implausible angular steps without touching known prefix frames.

    ``motion`` stays in the model's normalized axis-angle representation.  A
    causal geodesic speed projection is followed by one local SO(3) Laplacian
    pass.  Both operations are disabled when their corresponding value is 0.
    """
    if motion.ndim != 3:
        raise ValueError(f"Expected [batch, time, features], got {tuple(motion.shape)}")
    if gesture_dim <= 0 or gesture_dim % 3:
        raise ValueError(f"gesture_dim must be a positive multiple of 3, got {gesture_dim}")
    if gesture_dim > motion.shape[-1]:
        raise ValueError("gesture_dim exceeds motion feature width")
    if max_speed_degrees <= 0 and smoothing_strength <= 0:
        return motion
    if not 0.0 <= smoothing_strength <= 1.0:
        raise ValueError("smoothing_strength must be in [0, 1]")

    batch_size, frame_count = motion.shape[:2]
    joint_count = gesture_dim // 3
    selected = parse_joint_indices(joint_indices, joint_count)
    if not selected or frame_count < 2:
        return motion
    if start_frames is None:
        starts = [1] * batch_size
    else:
        if len(start_frames) != batch_size:
            raise ValueError("start_frames must contain one value per batch item")
        starts = [max(1, min(int(value), frame_count)) for value in start_frames]

    mean_tensor = torch.as_tensor(mean, device=motion.device, dtype=motion.dtype).reshape(
        joint_count, 3
    )
    std_tensor = torch.as_tensor(std, device=motion.device, dtype=motion.dtype).reshape(
        joint_count, 3
    ).clamp_min(1e-2)
    normalized = motion[..., :gesture_dim].reshape(batch_size, frame_count, joint_count, 3)
    matrices = rot_cvt.axis_angle_to_matrix(normalized * std_tensor + mean_tensor)
    repaired = matrices.clone()
    speed_limit = math.radians(float(max_speed_degrees))

    for batch_index, start in enumerate(starts):
        if start >= frame_count:
            continue
        if speed_limit > 0:
            for joint_index in selected:
                for frame_index in range(start, frame_count):
                    previous = repaired[batch_index, frame_index - 1, joint_index]
                    target = matrices[batch_index, frame_index, joint_index]
                    relative = previous.transpose(-1, -2) @ target
                    rotation_vector = rot_cvt.matrix_to_axis_angle(relative)
                    magnitude = torch.linalg.vector_norm(rotation_vector).clamp_min(1e-12)
                    scale = torch.clamp(
                        torch.as_tensor(speed_limit, device=motion.device, dtype=motion.dtype)
                        / magnitude,
                        max=1.0,
                    )
                    repaired[batch_index, frame_index, joint_index] = (
                        previous @ rot_cvt.axis_angle_to_matrix(rotation_vector * scale)
                    )

        if smoothing_strength > 0 and start < frame_count - 1:
            source = repaired[batch_index].clone()
            for joint_index in selected:
                for frame_index in range(start, frame_count - 1):
                    previous = source[frame_index - 1, joint_index]
                    current = source[frame_index, joint_index]
                    following = source[frame_index + 1, joint_index]
                    neighbour_delta = rot_cvt.matrix_to_axis_angle(
                        previous.transpose(-1, -2) @ following
                    )
                    midpoint = previous @ rot_cvt.axis_angle_to_matrix(0.5 * neighbour_delta)
                    correction = rot_cvt.matrix_to_axis_angle(
                        current.transpose(-1, -2) @ midpoint
                    )
                    repaired[batch_index, frame_index, joint_index] = (
                        current
                        @ rot_cvt.axis_angle_to_matrix(
                            float(smoothing_strength) * correction
                        )
                    )

    output = motion.clone()
    for batch_index, start in enumerate(starts):
        if start >= frame_count:
            continue
        axis_angle = rot_cvt.matrix_to_axis_angle(repaired[batch_index, start:])
        output[batch_index, start:, :gesture_dim] = (
            (axis_angle - mean_tensor) / std_tensor
        ).reshape(frame_count - start, gesture_dim)
    return output
