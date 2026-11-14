"""Preview the structural full-free release without angular safety filtering."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assets.analyze_full_validation_transitions import (  # noqa: E402
    rotation_matrices,
    velocity_vectors,
)
from assets.prepare_full_validation_boundary_review import (  # noqa: E402
    GT_ROOT,
    OUTPUT_ROOT,
    PRED_ROOTS,
    STATS_ROOT,
    load_windows,
    stitch_windows,
)
from assets.sync_v1_bvh_export import write_sync_v1_bvh  # noqa: E402
from datasets.beat_bvh_layout import SYNC_V1_141_JOINTS  # noqa: E402


WINDOW_LENGTH = 34
FREE_LENGTH = 10
ARM_INDICES = tuple(
    SYNC_V1_141_JOINTS.index(name)
    for name in (
        "RShoulder", "RArm", "RArm1", "RHand",
        "LShoulder", "LArm", "LArm1", "LHand",
    )
)


def apply_full_free_release(matrices: np.ndarray) -> np.ndarray:
    """Mirror ``fm_release_mode=full_free`` over a stitched validation clip."""
    source = matrices.copy()
    released = matrices.copy()
    for boundary in range(WINDOW_LENGTH, len(released), FREE_LENGTH):
        if boundary < 2 or boundary + FREE_LENGTH > len(released):
            continue
        for joint_index in range(released.shape[1]):
            previous, last = Rotation.from_matrix(
                released[boundary - 2:boundary, joint_index]
            )
            first = last * (previous.inv() * last)
            target = Rotation.from_matrix(
                source[boundary + FREE_LENGTH - 1, joint_index]
            )
            released[boundary:boundary + FREE_LENGTH, joint_index] = Slerp(
                [0, FREE_LENGTH - 1], Rotation.concatenate([first, target])
            )(np.arange(FREE_LENGTH)).as_matrix()
    return released


def matrices_to_normalized_euler(
    matrices: np.ndarray, original: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    degrees = original * std + mean
    output = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_euler(
        "XYZ", degrees=True
    ).reshape(degrees.shape)
    output = np.rad2deg(np.unwrap(np.deg2rad(output), axis=0))
    return (output - mean) / std


def summarize(candidate: np.ndarray, target: np.ndarray) -> dict:
    relative = np.swapaxes(target, -1, -2) @ candidate
    errors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    velocity = velocity_vectors(candidate)[:, ARM_INDICES]
    speed = np.linalg.norm(velocity, axis=-1)
    acceleration = np.diff(velocity, axis=0)
    jerk = np.diff(acceleration, axis=0)
    return {
        "rotation_geodesic_mse_rad2": float(np.mean(errors ** 2)),
        "rotation_pck_at_0_5_rad": float(np.mean(errors < 0.5)),
        "arm_speed_p99_deg_per_frame": float(np.percentile(speed, 99)),
        "arm_speed_max_deg_per_frame": float(np.max(speed)),
        "arm_acceleration_p99": float(
            np.percentile(np.linalg.norm(acceleration, axis=-1), 99)
        ),
        "arm_jerk_p99": float(np.percentile(np.linalg.norm(jerk, axis=-1), 99)),
    }


def main() -> None:
    mean = np.load(STATS_ROOT / "bvh_mean.npy")
    std = np.load(STATS_ROOT / "bvh_std.npy")
    reports = []
    for case_dir in sorted(path for path in OUTPUT_ROOT.glob("window_*") if path.is_dir()):
        metadata = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
        clip_start, clip_end = metadata["clip_window_bounds"]
        raw, _ = stitch_windows(
            load_windows(PRED_ROOTS["blend7"], "gesture", clip_start, clip_end)
        )
        ground_truth, _ = stitch_windows(
            load_windows(GT_ROOT, "gesture", clip_start, clip_end)
        )
        raw_matrices = rotation_matrices(raw, mean, std)
        released_matrices = apply_full_free_release(raw_matrices)
        released = matrices_to_normalized_euler(released_matrices, raw, mean, std)
        source_info = metadata["bvh_export"]["blend7"]
        write_sync_v1_bvh(
            case_dir / "blend7_full_free.bvh",
            released,
            mean,
            std,
            pathlib.Path(source_info["source_bvh"]),
            int(source_info["source_start_frame_15fps"]),
            grounded_visualization=True,
        )
        target_matrices = rotation_matrices(ground_truth, mean, std)
        report = {
            "window_index": metadata["output_window_index"],
            "method": {
                "fm_release_mode": "full_free",
                "known_prefix_frames": 24,
                "free_stride_frames": FREE_LENGTH,
                "angular_speed_limit": None,
                "local_smoothing": None,
                "scope": "structural_long_form_release_preview",
            },
            "raw_blend7": summarize(raw_matrices, target_matrices),
            "full_free_release": summarize(released_matrices, target_matrices),
        }
        (case_dir / "root_release_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        reports.append(report)
    print(json.dumps({"cases": reports}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
