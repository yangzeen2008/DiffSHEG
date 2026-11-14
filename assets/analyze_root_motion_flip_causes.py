"""Locate rare arm flips within the first free frames of sequential windows."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_full_validation_transitions as transitions


def rotation_matrices(normalized: np.ndarray, mean: np.ndarray, std: np.ndarray):
    degrees = normalized * std + mean
    joints = degrees.shape[-1] // 3
    return Rotation.from_euler(
        "XYZ", degrees.reshape(-1, 3), degrees=True
    ).as_matrix().reshape(*degrees.shape[:-1], joints, 3, 3)


def angular_steps(matrices: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(matrices[:-1], -1, -2) @ matrices[1:]
    return np.rad2deg(
        Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    ).reshape(len(matrices) - 1, matrices.shape[1])


def analyze_candidate(
    root: pathlib.Path,
    gt_root: pathlib.Path,
    mean: np.ndarray,
    std: np.ndarray,
    threshold: float,
    prefix_frames: int,
    commit_frames: int,
):
    predicted, names = transitions.load_windows(root / "gesture")
    target, target_names = transitions.load_windows(gt_root / "gesture")
    if names != target_names or predicted.shape != target.shape:
        raise RuntimeError("Prediction and GT windows do not match")
    chains = transitions.chain_slices(root, gt_root, len(predicted))
    pred_matrices = rotation_matrices(predicted, mean, std)
    gt_matrices = rotation_matrices(target, mean, std)
    arm_indices = [
        transitions.CANONICAL_SPINE_NECK_141_JOINTS.index(name)
        for name in transitions.ARM_JOINTS
    ]

    events = []
    offset_values = {offset: [] for offset in range(commit_frames)}
    for chain_index, (start, end) in enumerate(chains):
        for window_index in range(start + 1, end):
            # Velocity at prefix_frames - 1 is the prefix-to-commit release.
            # Any generated right-lookahead after the committed range is
            # intentionally excluded from deployment metrics.
            pred_steps = angular_steps(pred_matrices[window_index])
            gt_steps = angular_steps(gt_matrices[window_index])
            velocity_start = prefix_frames - 1
            velocity_end = velocity_start + commit_frames
            for free_offset, velocity_index in enumerate(
                range(velocity_start, velocity_end)
            ):
                arm_steps = pred_steps[velocity_index, arm_indices]
                offset_values[free_offset].extend(arm_steps.tolist())
                for local_index, value in enumerate(arm_steps):
                    if value < threshold:
                        continue
                    joint_index = arm_indices[local_index]
                    events.append({
                        "chain_index": chain_index,
                        "window_index": window_index,
                        "free_offset": free_offset,
                        "is_release_transition": free_offset == 0,
                        "joint": transitions.CANONICAL_SPINE_NECK_141_JOINTS[joint_index],
                        "prediction_deg_per_frame": float(value),
                        "ground_truth_deg_per_frame": float(
                            gt_steps[velocity_index, joint_index]
                        ),
                        "prediction_euler_before_deg": (
                            predicted[window_index, velocity_index]
                            * std + mean
                        ).reshape(-1, 3)[joint_index].tolist(),
                        "prediction_euler_after_deg": (
                            predicted[window_index, velocity_index + 1]
                            * std + mean
                        ).reshape(-1, 3)[joint_index].tolist(),
                    })
    events.sort(key=lambda item: item["prediction_deg_per_frame"], reverse=True)
    counts = {
        offset: sum(event["free_offset"] == offset for event in events)
        for offset in range(commit_frames)
    }
    return {
        "window_count": int(len(predicted)),
        "chain_count": len(chains),
        "threshold_deg_per_frame": threshold,
        "event_count": len(events),
        "release_event_count": counts[0],
        "events_by_free_offset": counts,
        "offset_p99_deg_per_frame": {
            offset: float(np.percentile(values, 99))
            for offset, values in offset_values.items()
        },
        "top_events": events[:40],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth-root", type=pathlib.Path, required=True)
    parser.add_argument("--stats-root", type=pathlib.Path, required=True)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("NAME", "ROOT"), required=True)
    parser.add_argument("--threshold", type=float, default=60.0)
    parser.add_argument("--prefix-frames", type=int, default=24)
    parser.add_argument("--commit-frames", type=int, default=10)
    parser.add_argument("--lookahead-frames", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if (
        args.prefix_frames <= 0
        or args.commit_frames <= 0
        or args.lookahead_frames < 0
        or args.prefix_frames + args.commit_frames + args.lookahead_frames != 34
    ):
        raise ValueError("prefix + commit + lookahead must equal 34")
    mean = np.load(args.stats_root / "bvh_mean.npy")
    std = np.load(args.stats_root / "bvh_std.npy")
    report = {
        "interpretation": (
            "SO(3) geodesic steps computed from exported Euler rotations; "
            "free_offset 0 is the known-prefix to first-committed-frame "
            "transition; generated lookahead is excluded"
        ),
        "window_protocol": {
            "prefix_frames": args.prefix_frames,
            "commit_frames": args.commit_frames,
            "lookahead_frames": args.lookahead_frames,
        },
        "candidates": {
            name: analyze_candidate(
                pathlib.Path(root),
                args.ground_truth_root,
                mean,
                std,
                args.threshold,
                args.prefix_frames,
                args.commit_frames,
            )
            for name, root in args.candidate
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
