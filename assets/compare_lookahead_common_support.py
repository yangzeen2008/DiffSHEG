"""Compare saved pure outputs on identical physical frames, not shifted boundaries.

Each candidate is NAME PREFIX LOOKAHEAD ROOT. Windows must share exact audio and
GT, with stride 10 and length 34. The common interval excludes both candidates'
initial known-prefix region and any uncommitted terminal lookahead.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_full_validation_transitions as metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="append", nargs=4, required=True)
    parser.add_argument("--ground-truth-root", type=Path, required=True)
    parser.add_argument("--stats-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gt, names = metrics.load_windows(args.ground_truth_root / "gesture")
    gt_expr, expr_names = metrics.load_windows(args.ground_truth_root / "expression")
    assert names == expr_names
    mean = np.load(args.stats_root / "bvh_mean.npy")
    std = np.load(args.stats_root / "bvh_std.npy")
    loaded = []
    reference_chains = None
    for name, prefix, lookahead, root in args.candidate:
        prefix, lookahead, root = int(prefix), int(lookahead), Path(root)
        assert prefix + 10 + lookahead == 34
        pred, pred_names = metrics.load_windows(root / "gesture")
        expr, pred_expr_names = metrics.load_windows(root / "expression")
        assert pred_names == names == pred_expr_names and pred.shape == gt.shape
        assert expr.shape == gt_expr.shape
        chains = metrics.chain_slices(root, args.ground_truth_root, len(gt))
        if reference_chains is not None:
            assert chains == reference_chains
        reference_chains = chains
        metrics.OVERLAP, metrics.LOOKAHEAD = prefix, lookahead
        loaded.append((name, metrics.stitch(pred, chains)[0], metrics.stitch(expr, chains)[0]))
    common_start = max(int(candidate[1]) for candidate in args.candidate)
    common_ends = [min(len(item[1][i]) for item in loaded) for i in range(len(reference_chains))]
    assert all(end > common_start + 3 for end in common_ends)
    metrics.OVERLAP, metrics.LOOKAHEAD = 24, 0
    gt_chains = metrics.stitch(gt, reference_chains)[0]
    gt_expr_chains = metrics.stitch(gt_expr, reference_chains)[0]
    slices = [slice(common_start, end) for end in common_ends]
    gt_rot = [metrics.rotation_matrices(chain[s], mean, std) for chain, s in zip(gt_chains, slices)]
    gt_faces = np.concatenate([chain[s] for chain, s in zip(gt_expr_chains, slices)])
    joint_names = list(metrics.CANONICAL_SPINE_NECK_141_JOINTS)
    arm_indices = [joint_names.index(name) for name in metrics.ARM_JOINTS]
    forearm_index = joint_names.index("LArm1")

    def temporal(rotations):
        velocity = [metrics.velocity_vectors(chain) for chain in rotations]
        return {"velocity": metrics.rms(velocity),
                "acceleration": metrics.rms([np.diff(v, axis=0) for v in velocity]),
                "jerk": metrics.rms([np.diff(v, n=2, axis=0) for v in velocity])}

    def spread(rotations):
        all_rot = np.concatenate(rotations)
        values = []
        for j in range(len(joint_names)):
            rotation = Rotation.from_matrix(all_rot[:, j])
            values.append(np.percentile((rotation.mean().inv() * rotation).magnitude(), 90))
        return float(np.mean(values))

    gt_temporal, gt_spread = temporal(gt_rot), spread(gt_rot)
    report = {"protocol": "identical physical frames; no postprocessing; SO(3)",
              "common_frame_ranges_exclusive": [[common_start, end] for end in common_ends],
              "frames": sum(end - common_start for end in common_ends),
              "threshold_deg_per_frame": 60, "candidates": {}}
    for name, chains, faces in loaded:
        rot = [metrics.rotation_matrices(chain[s], mean, std) for chain, s in zip(chains, slices)]
        errors = np.concatenate([Rotation.from_matrix((np.swapaxes(p, -1, -2) @ g).reshape(-1, 3, 3)).magnitude() for p, g in zip(rot, gt_rot)])
        steps = np.concatenate([np.linalg.norm(metrics.velocity_vectors(chain), axis=-1) for chain in rot])
        arm = steps[:, arm_indices]
        forearm = steps[:, forearm_index]
        face = np.concatenate([chain[s] for chain, s in zip(faces, slices)])
        report["candidates"][name] = {
            "rotation_mse_rad2": float(np.mean(errors ** 2)),
            "rotation_pck_0_5_rad": float(np.mean(errors < 0.5)),
            "temporal_ratios_to_gt": {k: metrics.safe_ratio(v, gt_temporal[k]) for k, v in temporal(rot).items()},
            "motion_spread_ratio_to_gt": metrics.safe_ratio(spread(rot), gt_spread),
            "arm_step_p99_deg": float(np.percentile(arm, 99)),
            "arm_step_max_deg": float(arm.max()),
            "arm_step_gt60_rate": float(np.mean(arm > 60)),
            "left_forearm_step_p99_deg": float(np.percentile(forearm, 99)),
            "left_forearm_step_max_deg": float(forearm.max()),
            "expression_mse": float(np.mean((face - gt_faces) ** 2)),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
