"""Read-only physical-motion spectrum of real data and archived pure outputs.

The archived 100-window gesture exports are normalized Euler degrees, whereas
the training LMDB stores normalized principal axis-angle.  Both are converted
to SO(3) before any motion or frequency comparison.
"""
import json
import math
import pickle
from pathlib import Path

import lmdb
import numpy as np
from scipy.spatial.transform import Rotation

from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from utils.rotation_contract import validate_axis_angle_stats


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE / 'gesture_only_physical_motion_spectrum'
CACHE = 'beat_4english_15_141_sync_v3_principal_v4'
PILOT = 'beat_FM_aa_principal_v5_temporalA_local_pilot_v1'
TRAIN_ANCHORS = (0, 1000, 5000, 10000, 15000, 20000, 25000, 30000)
VAL_STARTS = (0, 1000, 2000, 3000, 4000)
GROUPS = {
    'arm8': tuple(CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ARM_JOINTS),
    'upper_arm': tuple(CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ('RArm', 'LArm')),
    'forearm': tuple(CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ('RArm1', 'LArm1')),
    'wrist_hand': tuple(CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ('RHand', 'LHand')),
}


def load_export(root):
    paths = sorted((root / 'gesture').glob('*.npy'))
    assert [p.name for p in paths] == [f'{i:05d}.npy' for i in range(100)]
    values = np.stack([np.load(path, allow_pickle=False) for path in paths])
    assert values.shape == (100, 34, 141) and np.isfinite(values).all()
    return values


def euler_rotations(normalized, mean, std):
    degrees = normalized * std + mean
    return Rotation.from_euler('XYZ', degrees.reshape(-1, 3), degrees=True).as_matrix().reshape(
        *normalized.shape[:-1], 47, 3, 3)


def axis_angle_rotations(normalized, mean, std):
    rotvec = normalized * std + mean
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(
        *normalized.shape[:-1], 47, 3, 3)


def committed_chains(rotations):
    assert rotations.shape == (100, 34, 47, 3, 3)
    return [np.concatenate([rotations[i, 20:30] for i in range(start, start + 20)])
            for start in range(0, 100, 20)]


def load_row(txn, index):
    blob = txn.get(f'{index:05d}'.encode('ascii'))
    if blob is None:
        raise IndexError(index)
    row = pickle.loads(blob)
    assert len(row) == 9 and row[1].shape == (34, 141)
    return {'motion': row[1], 'audio': row[2], 'person': row[8]}


def consecutive(first, second):
    if not np.array_equal(first['person'], second['person']):
        return False
    if not np.allclose(first['motion'][10:], second['motion'][:24], rtol=0, atol=1e-5):
        return False
    step = 10 * 16000 / 15
    return any(np.allclose(first['audio'][-(len(first['audio']) - offset):],
                               second['audio'][:len(second['audio']) - offset],
                               rtol=0, atol=1e-7)
               for offset in (math.floor(step), math.ceil(step)))


def real_chains(txn, anchors, mean, std):
    starts, motions = [], []
    for anchor in anchors:
        for start in range(anchor, anchor + 51):
            rows = [load_row(txn, index) for index in range(start, start + 20)]
            if all(consecutive(a, b) for a, b in zip(rows, rows[1:])):
                starts.append(start)
                normalized = np.stack([row['motion'][20:30] for row in rows])
                motions.append(axis_angle_rotations(normalized, mean, std).reshape(200, 47, 3, 3))
                break
        else:
            raise RuntimeError(f'No continuous real-data chain near {anchor}')
    return starts, motions


def velocity(matrices):
    relative = np.swapaxes(matrices[:-1], -1, -2) @ matrices[1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(
        len(matrices) - 1, 47, 3)


def metrics(matrices, joint_indices):
    v = velocity(matrices)[:, joint_indices]
    speeds = np.linalg.norm(v, axis=-1)
    jerk = np.diff(v, n=2, axis=0)
    centered = v - np.mean(v, axis=0, keepdims=True)
    n = len(centered)
    frequency = np.fft.rfftfreq(n, d=1 / 15)
    energy = np.abs(np.fft.rfft(centered, axis=0)) ** 2 / n ** 2
    # One-sided Parseval weights; the DC bin is zero after mean subtraction.
    energy[1:-1] *= 2
    if n % 2:
        energy[-1] *= 2
    energy = energy.mean(axis=(1, 2))
    low = float(np.sum(energy[(frequency > 0) & (frequency < 1)]))
    mid = float(np.sum(energy[(frequency >= 1) & (frequency < 3)]))
    high = float(np.sum(energy[frequency >= 3]))
    assert abs(low + mid + high - float(np.mean(centered ** 2))) < 1e-8
    return {'velocity_component_rms_deg_per_frame': float(np.sqrt(np.mean(v ** 2))),
            'jerk_component_rms_deg_per_frame3': float(np.sqrt(np.mean(jerk ** 2))),
            'angular_speed_p95_deg_per_frame': float(np.percentile(speeds, 95)),
            'angular_speed_max_deg_per_frame': float(np.max(speeds)),
            'velocity_band_variance_deg2_per_frame2': {
                '0_to_1_hz': low, '1_to_3_hz': mid, '3_to_7_5_hz': high},
            'velocity_high_band_share': high / max(low + mid + high, 1e-12),
            'velocity_high_band_rms_deg_per_frame': math.sqrt(high)}


def aggregate(rows):
    result = {}
    for group in GROUPS:
        selected = [row['groups'][group] for row in rows]
        result[group] = {
            name: float(np.mean([entry[name] for entry in selected]))
            for name in ('velocity_component_rms_deg_per_frame',
                         'jerk_component_rms_deg_per_frame3',
                         'angular_speed_p95_deg_per_frame',
                         'angular_speed_max_deg_per_frame',
                         'velocity_high_band_share',
                         'velocity_high_band_rms_deg_per_frame')}
        result[group]['velocity_band_variance_deg2_per_frame2'] = {
            band: float(np.mean([entry['velocity_band_variance_deg2_per_frame2'][band]
                                  for entry in selected]))
            for band in ('0_to_1_hz', '1_to_3_hz', '3_to_7_5_hz')}
    return result


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    cache_root = ROOT / 'data/BEAT/beat_cache' / CACHE
    train_root, val_root = cache_root / 'train', cache_root / 'val'
    train_manifest = json.loads((train_root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
    val_manifest = json.loads((val_root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
    assert (train_manifest['sample_count'], val_manifest['sample_count']) == (38468, 4609)
    assert train_manifest['gesture_layout'] == val_manifest['gesture_layout'] == 'beat_spine_neck_141_canonical_v1'
    assert train_manifest['axis_angle_stats_id'] == val_manifest['axis_angle_stats_id']
    assert validate_axis_angle_stats(train_root) == validate_axis_angle_stats(val_root) == train_manifest['axis_angle_stats_id']
    aa_mean = np.load(train_root / 'axis_angle_mean.npy')
    aa_std = np.maximum(np.load(train_root / 'axis_angle_std.npy'), .01)
    eu_mean = np.load(train_root / 'bvh_rot/bvh_mean.npy')
    eu_std = np.load(train_root / 'bvh_rot/bvh_std.npy')
    assert all(arr.shape == (141,) and np.isfinite(arr).all()
               for arr in (aa_mean, aa_std, eu_mean, eu_std))
    jobs = json.loads((BASE / 'jobs.json').read_text())
    assert jobs[0]['gt'] and jobs[1]['protocol'] == 'sequential' and not jobs[1]['gt']
    gt_root, source_root = Path(jobs[0]['root']), Path(jobs[1]['root'])
    candidate_root = (ROOT / 'results/beat_34/test_on_val' / PILOT / 'fixStart20' /
        'ckpt_e4_sequential_overlap20_v5A_e4_gesture_only_low_lr_full100_20260925')
    full100 = json.loads((BASE / 'gesture_only_low_lr_full100/protocol.json').read_text())
    assert full100['postprocessing'] is False and full100['ranges'] == '0:20,1000:20,2000:20,3000:20,4000:20'
    assert full100['sampler'] == 'RK4/50'
    exports = {'val_gt': load_export(gt_root), 'source_e4': load_export(source_root),
               'pink_candidate': load_export(candidate_root)}
    val_lmdb = lmdb.open(str(val_root / 'bvh_rot_cache_len34_stride10'), readonly=True, lock=False)
    with val_lmdb.begin() as txn:
        agreement = []
        for chain, index in enumerate(VAL_STARTS):
            cached = axis_angle_rotations(load_row(txn, index)['motion'], aa_mean, aa_std)
            exported = euler_rotations(exports['val_gt'][chain * 20], eu_mean, eu_std)
            difference = np.swapaxes(cached, -1, -2) @ exported
            angle = np.rad2deg(Rotation.from_matrix(difference.reshape(-1, 3, 3)).magnitude())
            agreement.append(float(np.max(angle)))
    val_lmdb.close()
    assert max(agreement) < .001, agreement
    train_lmdb = lmdb.open(str(train_root / 'bvh_rot_cache_len34_stride10'), readonly=True, lock=False)
    with train_lmdb.begin() as txn:
        train_starts, train_motion = real_chains(txn, TRAIN_ANCHORS, aa_mean, aa_std)
    train_lmdb.close()
    trajectories = {'train_gt': train_motion}
    for name, values in exports.items():
        trajectories[name] = committed_chains(euler_rotations(values, eu_mean, eu_std))
    cases = {name: [{'chain': chain + 1,
                     'groups': {group: metrics(motion, joints) for group, joints in GROUPS.items()}}
                    for chain, motion in enumerate(chains)]
             for name, chains in trajectories.items()}
    means = {name: aggregate(rows) for name, rows in cases.items()}
    paired = {}
    for name in ('source_e4', 'pink_candidate'):
        paired[name] = {}
        for group in GROUPS:
            paired[name][group] = {}
            for key in ('velocity_component_rms_deg_per_frame',
                        'jerk_component_rms_deg_per_frame3',
                        'velocity_high_band_rms_deg_per_frame',
                        'velocity_high_band_share'):
                pred = np.array([row['groups'][group][key] for row in cases[name]])
                truth = np.array([row['groups'][group][key] for row in cases['val_gt']])
                paired[name][group][key] = {
                    'mean_ratio_to_val_gt': float(np.mean(pred / truth)),
                    'aggregate_ratio_to_val_gt': means[name][group][key] / means['val_gt'][group][key],
                    'above_gt_chain_count': int(np.count_nonzero(pred > truth)),
                    'per_chain_ratio': (pred / truth).tolist()}
    report = {'status': 'READ_ONLY_PHYSICAL_SO3_REAL_DATA_AND_PURE_OUTPUT_SPECTRUM',
        'scope': '8 disjoint continuous train chains x200 committed frames; five archived validation chains x200 committed frames, source E4 and pink candidate paired with GT',
        'representation_contract': 'Train LMDB is normalized principal axis-angle; 100-window exports are normalized Euler degrees. Both are decoded to SO(3).',
        'stats_id': train_manifest['axis_angle_stats_id'],
        'cache_ids': {'train': train_manifest['cache_id'], 'val': val_manifest['cache_id']},
        'train_chain_starts': train_starts, 'validation_chain_starts': VAL_STARTS,
        'val_gt_export_vs_cache_max_so3_deg_by_chain': agreement,
        'sampler': 'archived RK4/50, no postprocessing', 'training_updates': 0,
        'frequency_bands_hz': ['(0,1)', '[1,3)', '[3,7.5]'],
        'means': means, 'paired_to_validation_gt': paired, 'cases': cases,
        'limitations': [
            'Velocity spectra are of local SO(3) angular-velocity vectors, not direct pose coefficient FFTs.',
            'The five validation chains are the already examined candidate 100-window set, not a new holdout; no model selection should use them as independent confirmation.',
            'Only 8 train chains and 5 validation chains are sampled, not the full dataset. Per-chain 200-frame spectra have finite resolution.',
            'A single GT realization is not the only plausible gesture; band powers and speed cannot alone score naturalness or audio alignment.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'train_starts': train_starts, 'val_gt_export_max_so3_deg': max(agreement),
                      'arm8_means': {name: value['arm8'] for name, value in means.items()},
                      'pink_arm8_vs_val_gt': paired['pink_candidate']['arm8']}, indent=2))


if __name__ == '__main__':
    main()
