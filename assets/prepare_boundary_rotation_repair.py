"""Create bounded raw-vs-repaired blend7 BVHs for visual validation."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.spatial.transform import Rotation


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
MAX_SPEED_DEGREES = 25.0
SMOOTHING_STRENGTH = 0.35
REPAIR_JOINT_NAMES = (
    "RShoulder", "RArm", "RArm1", "RHand",
    "LShoulder", "LArm", "LArm1", "LHand",
)
REPAIR_JOINT_INDICES = tuple(
    SYNC_V1_141_JOINTS.index(name) for name in REPAIR_JOINT_NAMES
)


def repair_euler_motion(
    normalized_euler: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Apply the same bounded SO(3) policy to saved normalized Euler output."""
    matrices = rotation_matrices(normalized_euler, mean, std)
    repaired = matrices.copy()
    speed_limit = np.deg2rad(MAX_SPEED_DEGREES)
    for joint_index in REPAIR_JOINT_INDICES:
        for frame_index in range(1, len(repaired)):
            previous = Rotation.from_matrix(repaired[frame_index - 1, joint_index])
            target = Rotation.from_matrix(matrices[frame_index, joint_index])
            delta = previous.inv() * target
            rotation_vector = delta.as_rotvec()
            magnitude = np.linalg.norm(rotation_vector)
            if magnitude > speed_limit:
                delta = Rotation.from_rotvec(rotation_vector * speed_limit / magnitude)
                repaired[frame_index, joint_index] = (previous * delta).as_matrix()

    source = repaired.copy()
    for joint_index in REPAIR_JOINT_INDICES:
        for frame_index in range(1, len(repaired) - 1):
            previous = Rotation.from_matrix(source[frame_index - 1, joint_index])
            current = Rotation.from_matrix(source[frame_index, joint_index])
            following = Rotation.from_matrix(source[frame_index + 1, joint_index])
            midpoint = previous * Rotation.from_rotvec(
                0.5 * (previous.inv() * following).as_rotvec()
            )
            repaired[frame_index, joint_index] = (
                current
                * Rotation.from_rotvec(
                    SMOOTHING_STRENGTH * (current.inv() * midpoint).as_rotvec()
                )
            ).as_matrix()

    degrees = normalized_euler * std + mean
    repaired_degrees = degrees.reshape(len(degrees), -1, 3).copy()
    for joint_index in REPAIR_JOINT_INDICES:
        repaired_degrees[:, joint_index] = Rotation.from_matrix(
            repaired[:, joint_index]
        ).as_euler("XYZ", degrees=True)
        repaired_degrees[:, joint_index] = np.rad2deg(
            np.unwrap(np.deg2rad(repaired_degrees[:, joint_index]), axis=0)
        )
    return (repaired_degrees.reshape(degrees.shape) - mean) / std


def summarize(candidate: np.ndarray, target: np.ndarray) -> dict:
    relative = np.swapaxes(target, -1, -2) @ candidate
    errors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    velocity = velocity_vectors(candidate)
    selected_velocity = velocity[:, REPAIR_JOINT_INDICES]
    speed = np.linalg.norm(selected_velocity, axis=-1)
    acceleration = np.diff(selected_velocity, axis=0)
    jerk = np.diff(acceleration, axis=0)
    return {
        "rotation_geodesic_mse_rad2": float(np.mean(errors ** 2)),
        "rotation_pck_at_0_5_rad": float(np.mean(errors < 0.5)),
        "selected_speed_p99_deg_per_frame": float(np.percentile(speed, 99)),
        "selected_speed_max_deg_per_frame": float(np.max(speed)),
        "selected_acceleration_p99": float(
            np.percentile(np.linalg.norm(acceleration, axis=-1), 99)
        ),
        "selected_jerk_p99": float(
            np.percentile(np.linalg.norm(jerk, axis=-1), 99)
        ),
    }


def main() -> None:
    mean = np.load(STATS_ROOT / "bvh_mean.npy")
    std = np.load(STATS_ROOT / "bvh_std.npy")
    reports = []
    for case_dir in sorted(path for path in OUTPUT_ROOT.glob("window_*") if path.is_dir()):
        metadata_path = case_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        clip_start, clip_end = metadata["clip_window_bounds"]
        raw, _ = stitch_windows(
            load_windows(PRED_ROOTS["blend7"], "gesture", clip_start, clip_end)
        )
        ground_truth, _ = stitch_windows(
            load_windows(GT_ROOT, "gesture", clip_start, clip_end)
        )
        repaired = repair_euler_motion(raw, mean, std)
        source_info = metadata["bvh_export"]["blend7"]
        write_sync_v1_bvh(
            case_dir / "blend7_repaired.bvh",
            repaired,
            mean,
            std,
            pathlib.Path(source_info["source_bvh"]),
            int(source_info["source_start_frame_15fps"]),
            grounded_visualization=True,
        )
        target_matrices = rotation_matrices(ground_truth, mean, std)
        report = {
            "window_index": metadata["output_window_index"],
            "repair": {
                "domain": "SO(3)",
                "max_speed_degrees_per_frame": MAX_SPEED_DEGREES,
                "smoothing_strength": SMOOTHING_STRENGTH,
                "joint_names": list(REPAIR_JOINT_NAMES),
                "scope": "explicit_inference_safety_postprocess",
            },
            "raw_blend7": summarize(rotation_matrices(raw, mean, std), target_matrices),
            "repaired_blend7": summarize(
                rotation_matrices(repaired, mean, std), target_matrices
            ),
        }
        (case_dir / "rotation_repair_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        reports.append(report)
    print(json.dumps({"cases": reports}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
