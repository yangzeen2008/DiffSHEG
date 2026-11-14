"""Offline SO(3) joint localization of the pink candidate's late endpoint drift."""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from diagnose_principal_jitter import velocity
from probe_v5_generated_history import BASE, ROOT


SOURCE = BASE / 'gesture_only_ode_panel8_diversity'
SCREEN = BASE / 'gesture_only_low_lr_screen'
OUT = BASE / 'gesture_only_ode_endpoint_drift'
SEEDS = (1234, 5678)


def rotations(raw, mean, std):
    axis_angle = (raw * std + mean).reshape(*raw.shape[:-1], 47, 3)
    return Rotation.from_rotvec(axis_angle.reshape(-1, 3)).as_matrix().reshape(
        *axis_angle.shape[:-1], 3, 3)


def jerk(matrix):
    return np.diff(velocity(matrix), n=2, axis=1)


def rms(array, axis=None):
    return np.sqrt(np.mean(array * array, axis=axis, dtype=np.float64))


def main(all_offsets=False):
    out = BASE / 'gesture_only_ode_endpoint_drift_full40' if all_offsets else OUT
    if out.exists():
        raise FileExistsError(f'Existing evidence must remain untouched: {out}')
    offsets = range(1, 6) if all_offsets else (1,)
    sources = [SOURCE if offset == 1 else
               BASE / f'gesture_only_ode_panel8_diversity_o{offset}' for offset in offsets]
    mid_parts, final_parts, expected_parts, target_parts, metadata, panels = [], [], [], [], [], []
    with np.load(SCREEN / 'outputs.npz', allow_pickle=False) as archived:
        for offset, source in zip(offsets, sources):
            provenance = json.loads((source / 'report.json').read_text(encoding='utf-8'))
            assert provenance['status'] == 'EIGHT_WINDOW_EXACT_REPLAY_READ_ONLY_ODE_TRACE'
            assert all(item['max_abs_replay_difference'] == 0 for item in provenance['replays'])
            assert all(item['window_offset'] == offset for item in provenance['cases'])
            panels.append(provenance)
            with np.load(source / 'paired_stage_outputs.npz', allow_pickle=False) as stage:
                mid_parts.extend(stage[f'middle_clean__{seed}'].copy() for seed in SEEDS)
                final_parts.extend(stage[f'final__{seed}'].copy() for seed in SEEDS)
            target_parts.extend([archived['target'][offset, :, :, :141]] * 2)
            expected_parts.extend(archived[f'gesture_only_low_lr__{seed}'][offset, :, :, :141]
                                  for seed in SEEDS)
            metadata.extend((offset, seed, chain + 1) for seed in SEEDS for chain in range(4))
    middle, final = np.concatenate(mid_parts), np.concatenate(final_parts)
    ground_truth, expected_final = np.concatenate(target_parts), np.concatenate(expected_parts)
    np.testing.assert_array_equal(final, expected_final)
    count = 8 * len(sources)
    assert middle.shape == final.shape == ground_truth.shape == (count, 34, 141)
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean = np.load(stats / 'axis_angle_mean.npy')
    std = np.maximum(np.load(stats / 'axis_angle_std.npy'), .01)
    rotations_by_kind = {name: rotations(raw[:, 20:30], mean, std)
                         for name, raw in [('middle', middle), ('final', final),
                                           ('ground_truth', ground_truth)]}
    mid, end, gt = (rotations_by_kind[name] for name in ('middle', 'final', 'ground_truth'))
    change = np.swapaxes(mid, -1, -2) @ end
    change_angle = np.rad2deg(Rotation.from_matrix(change.reshape(-1, 3, 3)).magnitude())
    change_angle = change_angle.reshape(count, 10, 47)
    middle_jerk, final_jerk, gt_jerk = (jerk(matrix) for matrix in (mid, end, gt))
    change_jerk = jerk(change)
    mid_error = Rotation.from_matrix((np.swapaxes(gt, -1, -2) @ mid).reshape(-1, 3, 3)).magnitude()
    final_error = Rotation.from_matrix((np.swapaxes(gt, -1, -2) @ end).reshape(-1, 3, 3)).magnitude()
    mid_error, final_error = mid_error.reshape(count, 10, 47), final_error.reshape(count, 10, 47)
    names = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(name) for name in ARM_JOINTS]
    joint_rows = []
    for index, name in enumerate(names):
        before = middle_jerk[:, :, index]
        after = final_jerk[:, :, index]
        truth = gt_jerk[:, :, index]
        joint_rows.append({
            'joint': name, 'index': index,
            'mid_jerk_rms': float(rms(before)),
            'final_jerk_rms': float(rms(after)),
            'gt_jerk_rms': float(rms(truth)),
            'jerk_mean_square_increase': float(np.mean(after * after, dtype=np.float64)
                                               - np.mean(before * before, dtype=np.float64)),
            'mid_rotation_mse_rad2': float(np.mean(mid_error[:, :, index] ** 2)),
            'final_rotation_mse_rad2': float(np.mean(final_error[:, :, index] ** 2)),
            'mid_to_final_mean_angle_deg': float(np.mean(change_angle[:, :, index])),
            'mid_to_final_p95_angle_deg': float(np.percentile(change_angle[:, :, index], 95)),
            'mid_to_final_change_jerk_rms': float(rms(change_jerk[:, :, index])),
            'cases_final_jerk_higher_than_mid': int(sum(
                rms(after[case]) > rms(before[case]) for case in range(count)))
        })
    ranked = sorted(joint_rows, key=lambda item: item['jerk_mean_square_increase'], reverse=True)
    arm_change = change_angle[:, :, arms]
    case_rows = []
    for case, (offset, seed, chain) in enumerate(metadata):
        case_rows.append({'window_offset': offset, 'seed': seed, 'chain': chain,
            'arm_mid_to_final_mean_angle_deg': float(np.mean(arm_change[case])),
            'arm_mid_to_final_change_jerk_rms': float(rms(change_jerk[case, :, arms])),
            'arm_mid_jerk_rms': float(rms(middle_jerk[case, :, arms])),
            'arm_final_jerk_rms': float(rms(final_jerk[case, :, arms]))})
    panel_cases = [item for panel in panels for item in panel['cases']]
    assert len(panel_cases) == count
    summary = {'case_count': count,
        'clean_jerk_late_rise_count': sum(item['clean_jerk_late_change_pct'] > 0
                                          for item in panel_cases),
        'state_jerk_late_rise_count': sum(item['state_jerk_late_change_pct'] > 0
                                          for item in panel_cases),
        'final_jerk_above_gt_count': sum(item['final_jerk_ratio_gt'] > 1
                                        for item in panel_cases),
        'median_clean_jerk_late_change_pct': float(np.median(
            [item['clean_jerk_late_change_pct'] for item in panel_cases])),
        'median_state_jerk_late_change_pct': float(np.median(
            [item['state_jerk_late_change_pct'] for item in panel_cases])),
        'mean_middle_rotation_mse_rad2': float(np.mean(
            [item['t_0_22']['clean']['rotation_mse_rad2'] for item in panel_cases])),
        'mean_final_rotation_mse_rad2': float(np.mean(
            [item['final']['rotation_mse_rad2'] for item in panel_cases])),
        'mean_middle_arm_jerk_rms': float(np.mean(
            [item['t_0_22']['clean']['arm_jerk_rms_deg_per_frame3'] for item in panel_cases])),
        'mean_final_arm_jerk_rms': float(np.mean(
            [item['final']['arm_jerk_rms_deg_per_frame3'] for item in panel_cases])),
        'mean_middle_arm_speed_rms': float(np.mean(
            [item['t_0_22']['clean']['arm_speed_rms_deg_per_frame'] for item in panel_cases])),
        'mean_final_arm_speed_rms': float(np.mean(
            [item['final']['arm_speed_rms_deg_per_frame'] for item in panel_cases])),
        'mean_gt_arm_speed_rms': float(np.mean(
            [item['gt']['arm_speed_rms_deg_per_frame'] for item in panel_cases])),
        'per_offset_arm_seed_spread': [
            {'offset': offset,
             'mid_deg': panel['summary']['seed_diversity_mid_clean']['arm_mean_deg'],
             'final_deg': panel['summary']['seed_diversity_final']['arm_mean_deg']}
            for offset, panel in zip(offsets, panels)]}
    out.mkdir()
    result = {'status': 'OFFLINE_JOINT_LOCALIZATION_NO_SAMPLING',
        'sources': [str(source / 'paired_stage_outputs.npz') for source in sources],
        'scope': f'Same exact-replay {count} windows; middle x0hat t=.22 vs final, committed frames 20:30',
        'summary': summary,
        'arm_mid_to_final_mean_angle_deg': float(np.mean(arm_change)),
        'arm_mid_to_final_p95_angle_deg': float(np.percentile(arm_change, 95)),
        'arm_change_jerk_rms': float(rms(change_jerk[:, :, arms])),
        'top_joint_jerk_energy_increase': ranked[:12],
        'per_joint': joint_rows, 'cases': case_rows,
        'limitations': [f'{count} short-screen windows only; not a new held-out set or closed-loop early-stop output.',
                        'Middle x0hat is a provisional estimate, not an inference default.',
                        'Difference between two plausible motions is not automatically an error.']}
    (out / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'arm_change_angle_mean': result['arm_mid_to_final_mean_angle_deg'],
                      'summary': summary,
                      'top_joint_jerk_energy_increase': [(item['joint'],
                          item['jerk_mean_square_increase']) for item in ranked[:8]]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-offsets', action='store_true')
    main(parser.parse_args().all_offsets)
