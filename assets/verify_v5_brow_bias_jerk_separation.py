# -*- coding: utf-8 -*-
"""Independent raw-array and derivative verification for E110 v2."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE/'brow_bias_jerk_separation_v2'
E109 = BASE/'brow_history_mean_shape_v1'
E108 = BASE/'brow_history_seed_isolation_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'
LABELS = ('baseline', 'mean_only', 'shape_only', 'full_brow')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def eq(a, b, label):
    assert np.isclose(a, b, rtol=1e-10, atol=1e-10), (label, a, b)


def metric(x, gt, y, gy):
    error = x[..., 20:30, :]-gt[..., 20:30, :]
    bias = error.mean(axis=-2, keepdims=True)
    centered = error-bias
    pred_amp = x[..., 20:30, :]-x[..., 20:30, :].mean(axis=-2, keepdims=True)
    gt_amp = gt[..., 20:30, :]-gt[..., 20:30, :].mean(axis=-2, keepdims=True)
    other = np.r_[0:141, 146:192]
    nonbrow = y[..., 20:30, :][..., other]-gy[..., 20:30, :][..., other]
    out = {'mean_bias_rms': rms(bias), 'centered_error_rms': rms(centered),
        'commit_rmse': rms(error), 'within_window_amplitude_ratio': rms(pred_amp)/rms(gt_amp),
        'nonbrow187_normalized_rmse': rms(nonbrow)}
    pred_diff = np.diff(x, n=3, axis=-2)
    gt_diff = np.diff(gt, n=3, axis=-2)
    for label, bounds in [('entry', slice(17, 20)), ('interior', slice(20, 27))]:
        a, b = pred_diff[..., bounds, :], gt_diff[..., bounds, :]
        out[label+'_jerk_pred_rms'] = rms(a)
        out[label+'_jerk_gt_rms'] = rms(b)
        out[label+'_jerk_pred_gt_ratio'] = rms(a)/rms(b)
        out[label+'_jerk_error_rms'] = rms(a-b)
    return out


def main():
    p, s, c = [read(OUT/name) for name in ('protocol.json', 'summary.json', 'completion.json')]
    assert s['status'] == c['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert s['new_model_calls'] == c['new_model_calls'] == 0
    assert s['parameter_updates'] == c['parameter_updates'] == 0
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    assert digest(OUT/'summary.json') == c['summary_sha256']
    assert digest(OUT/'physical_brow_windows.npz') == c['windows_sha256']
    archived = np.load(OUT/'physical_brow_windows.npz', allow_pickle=False)
    pair = np.load(E109/'outputs.npy', allow_pickle=False)
    baseline = np.load(E109/'baseline.npy', allow_pickle=False)
    prior = np.load(E108/'outputs.npy', allow_pickle=False)
    np.testing.assert_array_equal(baseline, prior[0])
    normalized = {'baseline': np.broadcast_to(baseline[None], (4, 4, 34, 192)),
        'mean_only': pair[0], 'shape_only': pair[1], 'full_brow': prior[1:]}
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    gt_norm = bank['target'][:, 1]
    std, offset = bank['face_std'][:5], bank['face_mean'][:5]
    gt = gt_norm[..., 141:146].astype(np.float64)*std+offset
    np.testing.assert_array_equal(archived['gt'], gt)
    starts = [int(row['start']) for row in read(CAPTURE/'protocol.json')['chains']]
    assert starts == p['chains']
    for label in LABELS:
        value = normalized[label][..., 141:146].astype(np.float64)*std+offset
        np.testing.assert_array_equal(archived[label], value)
    for label in LABELS:
        value = archived[label]
        gt_grid = np.broadcast_to(gt[None], value.shape)
        norm_grid = np.broadcast_to(gt_norm[None], normalized[label].shape)
        actual = metric(value, gt_grid, normalized[label], norm_grid)
        for key, number in actual.items():
            eq(s['pooled'][label][key], number, label+'/grid/'+key)
    assert len(s['cases']) == 16
    for si, seed in enumerate(p['seeds']):
        for ci, start in enumerate(starts):
            row = next(item for item in s['cases'] if item['seed'] == seed and item['chain_start'] == start)
            for label in LABELS:
                actual = metric(archived[label][si:si+1, ci:ci+1], gt[None, ci:ci+1],
                                normalized[label][si:si+1, ci:ci+1], gt_norm[None, ci:ci+1])
                for key, number in actual.items():
                    eq(row[label][key], number, f'{si}/{ci}/{label}/{key}')
    for label in LABELS[:-1]:
        counts = s['paired_counts_vs_full_brow'][label]
        for key in ('mean_bias_rms', 'centered_error_rms', 'commit_rmse',
                    'entry_jerk_error_rms', 'interior_jerk_error_rms', 'nonbrow187_normalized_rmse'):
            assert counts[key] == sum(row[label][key] < row['full_brow'][key] for row in s['cases'])
        assert counts['amplitude_closer_to_gt'] == sum(
            abs(row[label]['within_window_amplitude_ratio']-1) <
            abs(row['full_brow']['within_window_amplitude_ratio']-1) for row in s['cases'])
    # Independent analytic support: a jump beginning at the commit boundary
    # occupies exactly the first three third-difference endpoints.
    signal = np.zeros(34, dtype=np.float64); signal[20:] = .2
    jerk = np.diff(signal, n=3)
    np.testing.assert_allclose(jerk[17:20], [.2, -.4, .2], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(jerk[20:27], np.zeros(7))
    signal[:] = 0; signal[23:] = .2
    np.testing.assert_array_equal(np.diff(signal, n=3)[17:20], np.zeros(3))
    report = {'status': 'PASS', 'source_count': len(p['source_hashes']),
        'archived_baseline_192d_exact': True, 'physical_brow_arrays_exact': True,
        'entry_interior_support_analytic': True, 'pooled_case_and_count_metrics_recomputed': True,
        'new_model_calls': 0, 'parameter_updates': 0, 'verifier_sha256': digest(__file__)}
    (OUT/'independent_verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
