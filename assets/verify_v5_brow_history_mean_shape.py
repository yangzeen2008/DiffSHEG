# -*- coding: utf-8 -*-
"""Independent array-level verification of E109 mean/shape interventions."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE/'brow_history_mean_shape_v1'
E107 = BASE/'brow_initial_seed_transfer_v1'
E108 = BASE/'brow_history_seed_isolation_v1'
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
    p, run, summary, done = [read(OUT/name) for name in
        ('protocol.json', 'run.json', 'summary.json', 'completion.json')]
    assert run['status'] == 'COMPLETE_PENDING_ANALYSIS'
    assert done['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert run['calls'] == 9 and run['new_model_calls'] == 8 and run['replay_model_calls'] == 1
    assert run['parameter_updates'] == done['parameter_updates'] == 0 and run['model_unchanged'] is True
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    for name in ('histories', 'baseline', 'outputs'):
        assert digest(OUT/(name+'.npy')) == run[name+'_sha256']
    assert digest(OUT/'summary.json') == done['summary_sha256']
    assert digest(OUT/'effect_arrays.npz') == done['effects_sha256']
    old = np.load(E107/'predictions.npy', allow_pickle=False)
    prior = np.load(E108/'outputs.npy', allow_pickle=False)
    histories = np.load(OUT/'histories.npy', allow_pickle=False)
    baseline = np.load(OUT/'baseline.npy', allow_pickle=False)
    output = np.load(OUT/'outputs.npy', allow_pickle=False)
    assert histories.shape == (2, 4, 4, 20, 192)
    assert output.shape == (2, 4, 4, 34, 192)
    np.testing.assert_array_equal(baseline, prior[0])
    np.testing.assert_array_equal(output[:, :, :, :20], histories)
    reference = old[0, :, 0, 10:30]
    delta = old[1:, :, 0, 10:30, 141:146]-reference[None, :, :, 141:146]
    mean = delta.mean(axis=2, keepdims=True)
    shape = delta-mean
    np.testing.assert_array_equal(histories[0, :, :, :, 141:146], reference[None, :, :, 141:146]+mean)
    np.testing.assert_array_equal(histories[1, :, :, :, 141:146], reference[None, :, :, 141:146]+shape)
    for start, stop in ((0, 141), (146, 192)):
        np.testing.assert_array_equal(histories[:, :, :, :, start:stop],
            np.broadcast_to(reference[None, None, :, :, start:stop], (2, 4, 4, 20, stop-start)))
    algebra_error = float(np.max(np.abs((histories[0, :, :, :, 141:146]-reference[None, :, :, 141:146])+
        (histories[1, :, :, :, 141:146]-reference[None, :, :, 141:146])-delta)))
    assert algebra_error <= 5e-7
    shape_mean_error = float(np.max(np.abs((histories[1, :, :, :, 141:146]-reference[None, :, :, 141:146]).mean(axis=2))))
    assert shape_mean_error <= 1e-6
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    std, offset = bank['face_std'][:5], bank['face_mean'][:5]
    physical_base = baseline[..., 141:146].astype(np.float64)*std+offset
    gt = bank['target'][:, 1, :, 141:146].astype(np.float64)*std+offset
    normalized = {'mean_only': output[0], 'shape_only': output[1], 'full_brow': prior[1:]}
    physical = {label: value[..., 141:146].astype(np.float64)*std+offset for label, value in normalized.items()}
    effect = {label: value[:, :, 20:30]-physical_base[None, :, 20:30] for label, value in physical.items()}
    remainder = effect['full_brow']-effect['mean_only']-effect['shape_only']
    archived = np.load(OUT/'effect_arrays.npz', allow_pickle=False)
    for key, value in [('mean_only', effect['mean_only']), ('shape_only', effect['shape_only']),
                       ('full_brow', effect['full_brow']), ('nonlinear_remainder', remainder), ('gt', gt)]:
        np.testing.assert_array_equal(archived[key], value)
    for label, shift in effect.items():
        got = summary['pooled'][label]
        shift_mean = shift.mean(axis=2)
        centered = shift-shift_mean[:, :, None]
        err = physical[label][:, :, 20:30]-gt[None, :, 20:30]
        other = np.r_[0:141, 146:192]
        other_shift = normalized[label][:, :, 20:30, :][..., other]-baseline[None, :, 20:30, :][..., other]
        for key, value in [('output_shift_rms', rms(shift)), ('mean_shift_rms', rms(shift_mean)),
                           ('centered_shift_rms', rms(centered)),
                           ('mean_shift_squared_fraction', float(np.mean(shift_mean**2)/np.mean(shift**2))),
                           ('commit_rmse', rms(err)),
                           ('other187_normalized_output_shift_rms', rms(other_shift))]:
            close(got[key], value, label+'/'+key)
        full_mean = effect['full_brow'].mean(axis=2)
        a, b = shift_mean.reshape(-1), full_mean.reshape(-1)
        close(got['mean_shift_projection_on_full'], float(np.dot(a, b)/np.dot(b, b)), label+'/projection')
        close(got['mean_shift_cosine_with_full'], float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))), label+'/cosine')
    rem = summary['pooled']['nonlinear_remainder']
    for key, value in [('output_shift_rms', rms(remainder)),
                       ('mean_shift_rms', rms(remainder.mean(axis=2))),
                       ('centered_shift_rms', rms(remainder-remainder.mean(axis=2)[:, :, None])),
                       ('relative_to_full_output_shift', rms(remainder)/rms(effect['full_brow']))]:
        close(rem[key], value, 'remainder/'+key)
    assert len(summary['paired_rows']) == 16
    starts = [int(x['start']) for x in read(CAPTURE/'protocol.json')['chains']]
    for si, seed in enumerate(p['seeds'][1:]):
        for ch, start in enumerate(starts):
            row = next(x for x in summary['paired_rows'] if x['seed'] == seed and x['chain_start'] == start)
            for label, x in physical.items():
                g = gt[ch]
                sample = x[si, ch]
                err = sample[20:30]-g[20:30]
                for key, value in [
                    ('output_shift_rms', rms(effect[label][si, ch])),
                    ('mean_shift_rms', rms(effect[label][si, ch].mean(axis=0))),
                    ('commit_rmse', rms(err)), ('mean_bias_rms', rms(err.mean(axis=0))),
                    ('amplitude_ratio_to_gt', rms(sample[20:30]-sample[20:30].mean(axis=0))/rms(g[20:30]-g[20:30].mean(axis=0))),
                    ('interior_jerk_ratio_to_gt', rms(np.diff(sample, n=3, axis=0)[20:27])/rms(np.diff(g, n=3, axis=0)[20:27]))]:
                    close(row[label][key], value, f'{si}/{ch}/{label}/{key}')
    report = {'status': 'PASS', 'source_count': len(p['source_hashes']),
        'baseline_192d_replay_max_abs_normalized_diff': float(np.max(np.abs(baseline-prior[0]))),
        'all_187_nonbrow_history_dimensions_fixed_exact': True,
        'mean_plus_shape_input_max_algebra_error_normalized': algebra_error,
        'shape_only_realized_time_mean_max_abs_normalized': shape_mean_error,
        'all_summary_metrics_recomputed': True, 'model_unchanged': True,
        'verifier_sha256': digest(__file__)}
    (OUT/'independent_verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
