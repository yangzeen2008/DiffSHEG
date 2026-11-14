"""Offline stage localization for exact replay. No sampling or model modification."""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from replay_local_v5_exact import ROOT, BASE, OUT
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from diagnose_principal_jitter import velocity, rms
import local_v5_pilot as pilot

NAMES = list(CANONICAL_SPINE_NECK_141_JOINTS)
ARMS = [NAMES.index(n) for n in ('RShoulder', 'RArm', 'RArm1', 'RHand',
                                'LShoulder', 'LArm', 'LArm1', 'LHand')]


def rotations(raw, mean, std):
    aa = (raw[..., :141] * std + mean).reshape(*raw.shape[:-1], 47, 3)
    return Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(*aa.shape[:-1], 3, 3)


def stage_metrics(rot):
    vel = velocity(rot)
    jerk = np.diff(vel, n=2, axis=1)
    interior = jerk[:, 20:27]
    per_joint = np.sqrt(np.mean(interior ** 2, axis=(0, 1, 3)))
    return {'entry_step_arm_rms_deg': rms(vel[:, 19, ARMS]),
            'cross_boundary_arm_jerk_rms': rms(jerk[:, 17:20, ARMS]),
            'strict_interior_arm_jerk_rms': rms(interior[:, :, ARMS]),
            'arm_step_max_deg': float(np.linalg.norm(vel[:, 19:29, ARMS], axis=-1).max()),
            'per_joint_interior_jerk_rms': dict(zip(NAMES, map(float, per_joint)))}


def physical_delta(a, b):
    difference = Rotation.from_matrix((a.swapaxes(-1, -2) @ b).reshape(-1, 3, 3)).magnitude()
    return {'rms_deg': rms(np.rad2deg(difference)), 'max_deg': float(np.rad2deg(difference).max())}


def main():
    report = json.loads((OUT / 'report.json').read_text())
    assert report['single_window_raw_replay_bitwise_equal']
    destination = OUT / 'stage_analysis.json'
    assert not destination.exists()
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean = np.load(stats / 'axis_angle_mean.npy')
    std = np.maximum(np.load(stats / 'axis_angle_std.npy'), .01)
    arrays = np.load(OUT / 'interventions.npz', allow_pickle=False)
    parsed = {name: rotations(arrays[name], mean, std) for name in arrays.files}
    results = {name: stage_metrics(rot) for name, rot in parsed.items()}
    for row in report['rows']:
        name = f"{row['output_index']}__{row['mode']}__{row['steps']}"
        results[name]['fidelity'] = row['metrics']
    convergence = {}
    for a, b in ((50, 100), (100, 200), (50, 200)):
        convergence[f'{a}_vs_{b}'] = physical_delta(
            parsed[f'69__rolling__{a}'][:, 20:30], parsed[f'69__rolling__{b}'][:, 20:30])
    # Raw-space scoring is before any Euler export, window splice, or renderer.
    comparisons = []
    for index in (5, 69):
        baseline = results[f'{index}__rolling__50']['fidelity']
        for name, result in results.items():
            if name.startswith(f'{index}__') and 'fidelity' in result:
                comparisons.append({'name': name, 'change_percent': {
                    key: 100 * (result['fidelity'][key] / max(baseline[key], 1e-12) - 1)
                    for key in ('rotation_geodesic_mse_rad2', 'mouth_jaw_mse',
                                'arm_interior_jerk_rms_deg_per_frame3')}})
    payload = {'scope': 'Exact original histories/noise at two selected windows; local SO(3), degrees per frame at 15fps. Not proof of training cause or general naturalness.',
               'stage_metrics': results, 'solver_endpoint_convergence_generated_region': convergence,
               'relative_to_original': comparisons}
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for key, label, style in (('69__target', 'GT', '-'),
        ('69__rolling__50', 'Original model / 50 steps', '-'),
        ('69__gt_gesture__50', 'GT gesture prefix / 50 steps', '--'),
        ('69__rolling__200', 'Same history + noise / 200 steps', ':')):
        vel = velocity(parsed[key]); jerk = np.diff(vel, n=2, axis=1)
        axes[0].plot(np.arange(1, 34), np.linalg.norm(vel[0, :, NAMES.index('RArm1')], axis=-1), style, label=label)
        axes[1].plot(np.arange(3, 34), np.sqrt(np.mean(jerk[0][:, ARMS] ** 2, axis=(1, 2))), style, label=label)
    axes[0].set_ylabel('Right forearm step (deg/frame)')
    axes[1].set_ylabel('Arm jerk RMS (deg/frame^3)')
    axes[1].set_xlabel('Frame index in original Solomon cache window 3009')
    for ax in axes:
        ax.axvspan(0, 19, color='gray', alpha=.1)
        ax.axvspan(30, 33, color='gray', alpha=.2)
        ax.axvline(20, color='black', alpha=.4)
        ax.axvline(30, color='black', alpha=.4)
        ax.set_xlim(15, 33); ax.grid(alpha=.2)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Exact replay: known prefix <20, new committed frames 20-29, lookahead 30-33')
    fig.tight_layout(); fig.savefig(OUT / 'solomon_exact_diagnosis.png', dpi=150); plt.close(fig)
    print(json.dumps({'relative_changes': comparisons, 'solver_convergence': convergence}, indent=2))


if __name__ == '__main__':
    main()
