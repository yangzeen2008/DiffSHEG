"""Read-only SO(3) audit of late clean-estimate correction against GT.

The paired mid/final arrays were produced by exact replay of the archived
short-screen trajectories.  This script does not sample, train, or replace
the inference endpoint.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from analyze_v5_ode_endpoint_drift import rotations, jerk
from diagnose_principal_jitter import velocity
from probe_v5_generated_history import BASE, ROOT


SEEDS = (1234, 5678)
SCREEN = BASE / 'gesture_only_low_lr_screen'
OUT = BASE / 'gesture_only_ode_correction_alignment_full40'


def tangent(a, b):
    """Log(a.T @ b), in degrees, with the shortest SO(3) rotation."""
    relative = np.swapaxes(a, -1, -2) @ b
    shape = relative.shape[:-2]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3))
                      .as_rotvec().reshape(*shape, 3))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def mean(values):
    return float(np.mean(values, dtype=np.float64))


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    with np.load(SCREEN / 'outputs.npz', allow_pickle=False) as saved:
        middle, final, target, metadata = [], [], [], []
        for offset in range(1, 6):
            source = BASE / ('gesture_only_ode_panel8_diversity' if offset == 1
                             else f'gesture_only_ode_panel8_diversity_o{offset}')
            report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
            assert all(row['max_abs_replay_difference'] == 0 for row in report['replays'])
            with np.load(source / 'paired_stage_outputs.npz', allow_pickle=False) as stages:
                for seed in SEEDS:
                    mid = stages[f'middle_clean__{seed}'].copy()[:, 20:30]
                    end = stages[f'final__{seed}'].copy()[:, 20:30]
                    gt = saved['target'][offset, :, 20:30, :141].copy()
                    np.testing.assert_array_equal(
                        end, saved[f'gesture_only_low_lr__{seed}'][offset, :, 20:30, :141])
                    middle.append(mid)
                    final.append(end)
                    target.append(gt)
                    metadata.extend({'offset': offset, 'seed': seed, 'chain': chain + 1}
                                    for chain in range(4))
    middle, final, target = (np.concatenate(parts) for parts in (middle, final, target))
    assert middle.shape == final.shape == target.shape == (40, 10, 141)
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    norm_mean = np.load(stats / 'axis_angle_mean.npy')
    norm_std = np.maximum(np.load(stats / 'axis_angle_std.npy'), .01)
    mid, end, gt = (rotations(raw, norm_mean, norm_std)
                    for raw in (middle, final, target))
    joints = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [joints.index(name) for name in ARM_JOINTS]
    residual = tangent(mid, gt)[:, :, arms]
    correction = tangent(mid, end)[:, :, arms]
    end_residual = tangent(end, gt)[:, :, arms]
    mid_v, end_v, gt_v = (velocity(rot)[:, :, arms] for rot in (mid, end, gt))
    mid_j, end_j, gt_j = (jerk(rot)[:, :, arms] for rot in (mid, end, gt))
    rows = []
    for i, identity in enumerate(metadata):
        r, d, e = residual[i], correction[i], end_residual[i]
        rv, dv = r.reshape(-1), d.reshape(-1)
        dot = float(np.dot(rv, dv))
        cosine = dot / max(float(np.linalg.norm(rv) * np.linalg.norm(dv)), 1e-12)
        mid_pose_mse = mean(r * r)
        final_pose_mse = mean(e * e)
        row = dict(identity,
            pose_mse_mid_deg2=mid_pose_mse,
            pose_mse_final_deg2=final_pose_mse,
            pose_improves=final_pose_mse < mid_pose_mse,
            correction_to_gt_residual_cosine=cosine,
            correction_against_gt_fraction=mean(np.sum(r * d, axis=-1) < 0),
            correction_rms_deg=rms(d),
            mid_speed_rms=rms(mid_v[i]), final_speed_rms=rms(end_v[i]),
            gt_speed_rms=rms(gt_v[i]),
            velocity_error_mid_rms=rms(mid_v[i] - gt_v[i]),
            velocity_error_final_rms=rms(end_v[i] - gt_v[i]),
            jerk_error_mid_rms=rms(mid_j[i] - gt_j[i]),
            jerk_error_final_rms=rms(end_j[i] - gt_j[i]),
            jerk_mid_rms=rms(mid_j[i]), jerk_final_rms=rms(end_j[i]))
        rows.append(row)
    def tally(before, after):
        a = np.asarray([row[before] for row in rows])
        b = np.asarray([row[after] for row in rows])
        return {'mid_mean': mean(a), 'final_mean': mean(b),
                'change_pct': float(100 * (mean(b) / mean(a) - 1)),
                'improved_count': int(np.count_nonzero(b < a)),
                'median_case_change_pct': float(np.median(100 * (b / a - 1)))}
    summary = {
        'case_count': len(rows),
        'arm_pose_mse_deg2': tally('pose_mse_mid_deg2', 'pose_mse_final_deg2'),
        'arm_velocity_error_rms': tally('velocity_error_mid_rms', 'velocity_error_final_rms'),
        'arm_jerk_error_rms': tally('jerk_error_mid_rms', 'jerk_error_final_rms'),
        'arm_jerk_rms': tally('jerk_mid_rms', 'jerk_final_rms'),
        'arm_speed_rms': tally('mid_speed_rms', 'final_speed_rms'),
        'correction_to_gt_residual_cosine_mean': mean([row['correction_to_gt_residual_cosine'] for row in rows]),
        'correction_to_gt_residual_cosine_median': float(np.median([
            row['correction_to_gt_residual_cosine'] for row in rows])),
        'correction_opposes_gt_residual_fraction_mean': mean([
            row['correction_against_gt_fraction'] for row in rows]),
    }
    result = {
        'status': 'OFFLINE_FIXED_HISTORY_CORRECTION_ALIGNMENT_NO_TRAINING',
        'scope': '40 exact-replayed short-screen windows, committed frames [20,30)',
        'coordinates': 'SO(3) local tangent degrees; velocity and jerk as in project physical metrics',
        'summary': summary,
        'cases': rows,
        'limitations': [
            'GT is one valid realization; a plausible different gesture need not move toward this GT.',
            't=.22 clean estimate is not a deployable ODE endpoint or paired training label.',
            'Fixed archived histories do not test closed-loop use of a changed endpoint.',
            'No causal or perceptual conclusion from these numerical proxies alone.',
        ],
    }
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
