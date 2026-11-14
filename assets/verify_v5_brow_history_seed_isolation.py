# -*- coding: utf-8 -*-
"""Independent array-level verification for E108; no model or E108 module import."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE/'brow_history_seed_isolation_v1'
E107 = BASE/'brow_initial_seed_transfer_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def close(a, b, name):
    assert np.isclose(a, b, atol=1e-10, rtol=1e-10), (name, a, b)


def main():
    p = read(OUT/'protocol.json')
    run = read(OUT/'run.json')
    summary = read(OUT/'summary.json')
    completion = read(OUT/'completion.json')
    assert run['status'] == 'COMPLETE_PENDING_ANALYSIS'
    assert completion['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert run['calls'] == 5 and run['new_model_calls'] == 4 and run['replay_model_calls'] == 1
    assert run['parameter_updates'] == completion['parameter_updates'] == 0
    assert run['model_unchanged'] is True
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    for key, path in [('outputs_sha256', OUT/'outputs.npy'), ('contexts_sha256', OUT/'contexts.npy')]:
        assert digest(path) == run[key]
    assert digest(OUT/'summary.json') == completion['summary_sha256']
    assert digest(OUT/'effect_arrays.npz') == completion['effect_arrays_sha256']
    original = np.load(E107/'predictions.npy', allow_pickle=False)
    out = np.load(OUT/'outputs.npy', allow_pickle=False)
    contexts = np.load(OUT/'contexts.npy', allow_pickle=False)
    assert original.shape == (5, 4, 2, 34, 192)
    assert out.shape == (5, 4, 34, 192)
    assert contexts.shape == (5, 4, 20, 192)
    assert tuple(summary['seeds']) == tuple(p['seeds'])
    np.testing.assert_array_equal(out[0], original[0, :, 1])
    np.testing.assert_array_equal(out[:, :, :20], contexts)
    np.testing.assert_array_equal(contexts[0], original[0, :, 0, 10:30])
    np.testing.assert_array_equal(contexts[:, :, :, 141:146], original[:, :, 0, 10:30, 141:146])
    for start, end in ((0, 141), (146, 192)):
        np.testing.assert_array_equal(contexts[:, :, :, start:end],
            np.broadcast_to(original[0:1, :, 0, 10:30, start:end], (5, 4, 20, end-start)))
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    std = bank['face_std'][:5]
    mean = bank['face_mean'][:5]
    local = out[..., 141:146].astype(np.float64)*std+mean
    full = original[:, :, 1, :, 141:146].astype(np.float64)*std+mean
    gt = bank['target'][:, 1, :, 141:146].astype(np.float64)*std+mean
    starts = [int(item['start']) for item in read(CAPTURE/'protocol.json')['chains']]
    assert len(summary['sample_rows']) == 20
    for si, seed in enumerate(p['seeds']):
        for chain, start in enumerate(starts):
            row = next(x for x in summary['sample_rows'] if x['seed'] == seed and x['chain_start'] == start)
            for label, arr in (('brow_only', local), ('full_history', full)):
                x = arr[si, chain]
                g = gt[chain]
                err = x[20:30]-g[20:30]
                expected = {
                    'mean_bias_rms': rms(err.mean(axis=0)),
                    'commit_rmse': rms(err),
                    'centered_error_rms': rms(err-err.mean(axis=0)),
                    'within_window_amplitude_ratio': rms(x[20:30]-x[20:30].mean(axis=0))/rms(g[20:30]-g[20:30].mean(axis=0)),
                    'interior_jerk_ratio': rms(np.diff(x, n=3, axis=0)[20:27])/rms(np.diff(g, n=3, axis=0)[20:27])}
                for key, value in expected.items():
                    close(row[label][key], value, f'{si}/{chain}/{label}/{key}')
    direct = local[1:, :, 20:30]-local[0:1, :, 20:30]
    full_change = full[1:, :, 20:30]-full[0:1, :, 20:30]
    direct_bias = direct.mean(axis=2)
    full_bias = full_change.mean(axis=2)
    arrays = np.load(OUT/'effect_arrays.npz', allow_pickle=False)
    for key, value in [('direct', direct), ('full', full_change), ('direct_bias', direct_bias),
                       ('full_bias', full_bias), ('truth', gt)]:
        np.testing.assert_array_equal(arrays[key], value)
    pool = summary['pooled']
    close(pool['brow_only_output_shift_rms'], rms(direct), 'local shift')
    close(pool['full_history_output_shift_rms'], rms(full_change), 'full shift')
    close(pool['brow_only_mean_bias_shift_rms'], rms(direct_bias), 'local bias shift')
    close(pool['full_history_mean_bias_shift_rms'], rms(full_bias), 'full bias shift')
    close(pool['bias_shift_projection_on_full'], float(np.vdot(direct_bias, full_bias)/np.vdot(full_bias, full_bias)), 'projection')
    close(pool['bias_shift_cosine_with_full'], float(np.vdot(direct_bias, full_bias)/(np.linalg.norm(direct_bias)*np.linalg.norm(full_bias))), 'cosine')
    other = np.r_[0:141, 146:192]
    close(pool['brow_only_nonbrow_normalized_shift_rms'],
          rms(out[1:, :, 20:30, :][..., other]-out[0:1, :, 20:30, :][..., other]), 'nonbrow effect')
    for label, value in (('brow_only', local), ('full_history', full)):
        error = value[:, :, 20:30]-gt[None, :, 20:30]
        close(pool[label+'_commit_rmse'], rms(error), label+' rmse')
        bias = error.mean(axis=2)
        close(pool[label+'_seed_bias_dispersion_rms'], rms(bias-bias.mean(axis=0)), label+' dispersion')
    assert len(summary['paired_interventions']) == 16
    record = {'status': 'PASS', 'source_count': len(p['source_hashes']),
        'all_187_nonbrow_history_dimensions_fixed_exact': True,
        'all_5_brow_history_dimensions_match_assigned_seed_exact': True,
        'baseline_192d_replay_max_abs_normalized_diff': float(np.max(np.abs(out[0]-original[0, :, 1]))),
        'metrics_recomputed': True, 'model_unchanged': True, 'verifier_sha256': digest(__file__)}
    (OUT/'independent_verification.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
