"""Compare predicted-prefix and teacher-forced root-motion rollouts."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS  # noqa: E402


WINDOW = 34
PREFIX = 24
BOUNDARY_LOOKAHEAD = 7
POSE_FPS = 15
AUDIO_FPS = 16000
ARM_NAMES = (
    "RShoulder", "RArm", "RArm1", "RHand",
    "LShoulder", "LArm", "LArm1", "LHand",
)


def load_windows(root: pathlib.Path, kind: str) -> np.ndarray:
    files = sorted((root / kind).glob("*.npy"))
    if not files:
        raise RuntimeError(f"No {kind} arrays in {root}")
    values = np.stack([np.load(path) for path in files])
    if not np.isfinite(values).all():
        raise RuntimeError(f"Non-finite {kind} values in {root}")
    return values


def audio_is_consecutive(previous: np.ndarray, current: np.ndarray) -> bool:
    exact_step = 10 * AUDIO_FPS / POSE_FPS
    for step in {int(np.floor(exact_step)), int(np.ceil(exact_step))}:
        overlap = len(current) - step
        if overlap > 0 and np.array_equal(previous[-overlap:], current[:overlap]):
            return True
    return False


def chain_starts(root: pathlib.Path) -> set[int]:
    files = sorted((root / "audio").glob("*.wav"))
    starts = {0}
    previous = None
    for index, path in enumerate(files):
        audio, rate = sf.read(path, dtype="float32")
        if rate != AUDIO_FPS:
            raise RuntimeError(f"Unexpected sample rate in {path}")
        if previous is not None and not audio_is_consecutive(previous, audio):
            starts.add(index)
        previous = audio
    return starts


def rotation_matrices(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    degrees = values * std + mean
    flat = degrees.reshape(-1, 3)
    return Rotation.from_euler("XYZ", flat, degrees=True).as_matrix().reshape(
        *values.shape[:-1], 47, 3, 3
    )


def velocity_vectors(matrices: np.ndarray) -> np.ndarray:
    relative = np.matmul(
        np.swapaxes(matrices[:, :-1], -1, -2), matrices[:, 1:]
    )
    return np.rad2deg(
        Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    ).reshape(relative.shape[:-2] + (3,))


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def summarize(
    name: str,
    prediction: np.ndarray,
    target: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    boundary_indices: np.ndarray,
    *,
    prefix_frames: int = PREFIX,
    lookahead_frames: int = 0,
) -> dict:
    pred_rot = rotation_matrices(prediction, mean, std)
    gt_rot = rotation_matrices(target, mean, std)
    arm_indices = np.array([
        CANONICAL_SPINE_NECK_141_JOINTS.index(joint) for joint in ARM_NAMES
    ])

    commit_end = WINDOW - lookahead_frames
    selected_pred = pred_rot[boundary_indices, prefix_frames - 1:commit_end]
    selected_gt = gt_rot[boundary_indices, prefix_frames - 1:commit_end]
    pred_velocity = velocity_vectors(selected_pred)
    gt_velocity = velocity_vectors(selected_gt)
    pred_acceleration = np.diff(pred_velocity, axis=1)
    gt_acceleration = np.diff(gt_velocity, axis=1)
    pred_jerk = np.diff(pred_acceleration, axis=1)
    gt_jerk = np.diff(gt_acceleration, axis=1)

    pred_speed = np.linalg.norm(pred_velocity, axis=-1)
    gt_speed = np.linalg.norm(gt_velocity, axis=-1)
    pred_peaks = pred_speed[:, :BOUNDARY_LOOKAHEAD].max(axis=1)
    gt_peaks = gt_speed[:, :BOUNDARY_LOOKAHEAD].max(axis=1)
    thresholds = np.maximum(60.0, np.percentile(gt_peaks, 99.9, axis=0))
    arm_prediction = pred_peaks[:, arm_indices]
    arm_target = gt_peaks[:, arm_indices]
    arm_thresholds = thresholds[arm_indices]

    flat_order = np.argsort(arm_prediction.reshape(-1))[::-1][:20]
    top_events = []
    for flat_index in flat_order:
        event_offset, arm_offset = np.unravel_index(
            flat_index, arm_prediction.shape
        )
        top_events.append({
            "output_window_index": int(boundary_indices[event_offset]),
            "joint": ARM_NAMES[arm_offset],
            "prediction_peak_deg_per_frame": float(
                arm_prediction[event_offset, arm_offset]
            ),
            "ground_truth_peak_deg_per_frame": float(
                arm_target[event_offset, arm_offset]
            ),
            "threshold_deg_per_frame": float(arm_thresholds[arm_offset]),
        })

    free_pred = pred_rot[:, prefix_frames:commit_end]
    free_gt = gt_rot[:, prefix_frames:commit_end]
    relative = np.matmul(np.swapaxes(free_pred, -1, -2), free_gt)
    errors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()

    return {
        "mode": name,
        "window_count": int(len(prediction)),
        "conditioned_boundary_count": int(len(boundary_indices)),
        "known_prefix_rms_to_gt": rms(
            prediction[boundary_indices, :prefix_frames]
            - target[boundary_indices, :prefix_frames]
        ),
        "free_tail_fidelity": {
            "rotation_geodesic_mse_rad2": float(np.mean(np.square(errors))),
            "rotation_pck_at_0_5_rad": float(np.mean(errors < 0.5)),
        },
        "temporal_ratios_to_gt": {
            "velocity": rms(pred_velocity) / rms(gt_velocity),
            "acceleration": rms(pred_acceleration) / rms(gt_acceleration),
            "jerk": rms(pred_jerk) / rms(gt_jerk),
        },
        "arm_boundary": {
            "p95_deg_per_frame": float(np.percentile(arm_prediction, 95)),
            "p99_deg_per_frame": float(np.percentile(arm_prediction, 99)),
            "max_deg_per_frame": float(arm_prediction.max()),
            "ground_truth_p99_deg_per_frame": float(
                np.percentile(arm_target, 99)
            ),
            "abnormal_rate": float(
                np.mean(arm_prediction > arm_thresholds.reshape(1, -1))
            ),
            "top_events": top_events,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted-prefix-root", type=pathlib.Path, required=True)
    parser.add_argument("--teacher-forced-root", type=pathlib.Path, required=True)
    parser.add_argument("--ground-truth-root", type=pathlib.Path, required=True)
    parser.add_argument("--stats-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--prefix-frames", type=int, default=PREFIX)
    parser.add_argument("--lookahead-frames", type=int, default=0)
    args = parser.parse_args()
    if args.prefix_frames <= 0 or args.lookahead_frames < 0 or args.prefix_frames + 10 + args.lookahead_frames != WINDOW:
        raise ValueError("This cached protocol requires prefix + 10 + lookahead = 34")

    predicted = load_windows(args.predicted_prefix_root, "gesture")
    teacher_forced = load_windows(args.teacher_forced_root, "gesture")
    target = load_windows(args.ground_truth_root, "gesture")
    if predicted.shape != teacher_forced.shape or predicted.shape != target.shape:
        raise RuntimeError(
            f"Window shape mismatch: {predicted.shape}, "
            f"{teacher_forced.shape}, {target.shape}"
        )
    if predicted.shape[1:] != (WINDOW, 141):
        raise RuntimeError(f"Unexpected window shape {predicted.shape}")

    starts = chain_starts(args.ground_truth_root)
    # Match audio and boundaries before attributing a difference to prefixes.
    from analyze_full_validation_transitions import chain_slices
    assert chain_slices(args.predicted_prefix_root, args.ground_truth_root, len(target)) == chain_slices(args.teacher_forced_root, args.ground_truth_root, len(target))
    boundary_indices = np.array([
        index for index in range(len(target)) if index not in starts
    ])
    mean = np.load(args.stats_root / "bvh_mean.npy")
    std = np.load(args.stats_root / "bvh_std.npy")
    report = {
        "chain_starts": sorted(starts),
        "window_protocol": {"prefix": args.prefix_frames, "commit": 10, "lookahead": args.lookahead_frames},
        "predicted_prefix": summarize(
            "predicted_prefix", predicted, target, mean, std, boundary_indices,
            prefix_frames=args.prefix_frames, lookahead_frames=args.lookahead_frames,
        ),
        "teacher_forced": summarize(
            "teacher_forced", teacher_forced, target, mean, std, boundary_indices,
            prefix_frames=args.prefix_frames, lookahead_frames=args.lookahead_frames,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        key: {
            "known_prefix_rms_to_gt": value["known_prefix_rms_to_gt"],
            "free_tail_fidelity": value["free_tail_fidelity"],
            "temporal_ratios_to_gt": value["temporal_ratios_to_gt"],
            "arm_boundary": {
                item: value["arm_boundary"][item]
                for item in (
                    "p95_deg_per_frame", "p99_deg_per_frame",
                    "max_deg_per_frame", "ground_truth_p99_deg_per_frame",
                    "abnormal_rate",
                )
            },
        }
        for key, value in report.items()
        if key not in ("chain_starts", "window_protocol")
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
