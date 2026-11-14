"""BVH export helpers for the sync-v1 cache's actual 141-channel layout."""

from __future__ import annotations

import math
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

from datasets.beat_bvh_layout import SYNC_V1_141_CHANNELS


def read_full_bvh(path: pathlib.Path) -> tuple[list[str], np.ndarray, float]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    )
    motion_index = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
    if motion_index + 3 >= len(lines):
        raise RuntimeError(f"Invalid BVH motion section: {path}")
    frame_time_line = lines[motion_index + 2].strip()
    if not frame_time_line.lower().startswith("frame time:"):
        raise RuntimeError(f"Missing BVH frame time: {path}")
    frame_time = float(frame_time_line.split(":", 1)[1].strip())
    source_fps = 1.0 / frame_time
    nearest_integer = round(source_fps)
    if nearest_integer > 0 and abs(source_fps - nearest_integer) / nearest_integer < 1e-3:
        source_fps = float(nearest_integer)
    motion = [
        np.fromstring(line, dtype=np.float64, sep=" ")
        for line in lines[motion_index + 3 :]
        if line.strip()
    ]
    if not motion:
        raise RuntimeError(f"BVH contains no motion rows: {path}")
    widths = {row.size for row in motion}
    if widths != {228}:
        raise RuntimeError(f"Expected 228 BVH channels in {path}, got {widths}")
    return lines[: motion_index + 1], np.stack(motion), source_fps


def source_frames_at_15fps(
    source_motion: np.ndarray,
    source_fps: float,
    start_frame_15fps: int,
    frame_count: int,
) -> np.ndarray:
    target_frames = start_frame_15fps + np.arange(frame_count, dtype=np.float64)
    indices = np.rint(target_frames / 15.0 * source_fps).astype(np.int64)
    if indices[-1] >= len(source_motion):
        raise RuntimeError(
            f"Requested source frame {indices[-1]}, but BVH has {len(source_motion)} frames"
        )
    return source_motion[indices].copy()


def denormalize_euler(
    normalized_euler: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    values = np.asarray(normalized_euler, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(SYNC_V1_141_CHANNELS):
        raise ValueError(f"Expected [frames, 141] Euler data, got {values.shape}")
    if mean.shape != (141,) or std.shape != (141,):
        raise ValueError(f"Expected 141-D statistics, got {mean.shape} and {std.shape}")
    degrees = values * std + mean
    # Keep equivalent Euler branches continuous for BVH consumers.
    return np.rad2deg(np.unwrap(np.deg2rad(degrees), axis=0))


def rotation_error_degrees(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape or reference.shape[-1] != 141:
        raise ValueError(
            f"Rotation comparison shape mismatch: {reference.shape} vs {candidate.shape}"
        )
    ref = Rotation.from_euler("XYZ", reference.reshape(-1, 3), degrees=True)
    cand = Rotation.from_euler("XYZ", candidate.reshape(-1, 3), degrees=True)
    errors = np.rad2deg((ref.inv() * cand).magnitude())
    return {
        "mean": float(np.mean(errors)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
    }


def write_sync_v1_bvh(
    path: pathlib.Path,
    normalized_euler: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    source_bvh: pathlib.Path,
    source_start_frame_15fps: int,
    *,
    grounded_visualization: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    hierarchy, source_motion, source_fps = read_full_bvh(source_bvh)
    euler_degrees = denormalize_euler(normalized_euler, mean, std)
    source_frames = source_frames_at_15fps(
        source_motion,
        source_fps,
        source_start_frame_15fps,
        len(euler_degrees),
    )
    channel_indices = np.asarray(SYNC_V1_141_CHANNELS, dtype=np.int64)
    expected_source_euler = source_frames[:, channel_indices].copy()
    if grounded_visualization:
        # The model does not predict root translation or lower-body channels.
        # Holding all completion-only channels at the first source frame avoids
        # injecting GT walking/swaying into a gesture comparison.  Hips rotation
        # is also held fixed because it entered sync-v1 only through the legacy
        # non-canonical layout and otherwise rotates the entire static lower body
        # around the pelvis, creating a misleading floating effect.
        base_frames = np.repeat(source_frames[:1], len(euler_degrees), axis=0)
    else:
        base_frames = source_frames.copy()
    base_frames[:, channel_indices] = euler_degrees
    if grounded_visualization:
        base_frames[:, :6] = source_frames[0, :6]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(hierarchy)
        handle.write(f"Frames: {len(base_frames)}\n")
        handle.write("Frame Time: 0.06666667\n")
        for frame in base_frames:
            handle.write(" ".join(f"{value:.6f}" for value in frame) + "\n")
    return euler_degrees, expected_source_euler


def expected_aligned_frame_count(source_motion: np.ndarray, source_fps: float) -> int:
    return int(math.floor(len(source_motion) / source_fps * 15.0 + 1e-6))
