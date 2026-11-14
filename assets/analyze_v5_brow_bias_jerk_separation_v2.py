# -*- coding: utf-8 -*-
"""E110 v2: read-only separation of brow bias, entry/interior jerk and fidelity."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
E109 = BASE/'brow_history_mean_shape_v1'
E108 = BASE/'brow_history_seed_isolation_v1'
E103 = BASE/'brow_jitter_locations_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'
OUT = BASE/'brow_bias_jerk_separation_v2'
FAILED = BASE/'brow_bias_jerk_separation_v1'
SELF = Path(__file__).resolve()
LABELS = ('baseline', 'mean_only', 'shape_only', 'full_brow')
SEEDS = (107001, 107002, 107003, 107004)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate(p):
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value, dtype=np.float64)**2)))


def prepare():
    assert not OUT.exists(), 'Preserve evidence; no overwrite'
    assert read(FAILED/'failure.json')['status'] == 'STOPPED_BEFORE_METRICS'
    assert not (FAILED/'summary.json').exists()
    prior = read(E109/'protocol.json')
    for rel, expected in {**prior['source_hashes'], **prior['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert read(E109/'completion.json')['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert read(E109/'independent_verification.json')['status'] == 'PASS'
    assert read(E109/'published.json')['status'] == 'PUBLISHED_VERIFIED_DESCRIPTIVE'
    old = read(E103/'protocol.json')
    assert old['groups']['entry'].startswith('committed endpoints20,21,22')
    assert old['groups']['interior'].startswith('endpoints23..29')
    assert old['fps'] == 15
    sources = {**prior['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    for file in (ROOT/'assets/analyze_v5_brow_jitter_locations.py',):
        sources[file.relative_to(ROOT).as_posix()] = digest(file)
    files = [E109/name for name in ('protocol.json', 'baseline.npy', 'outputs.npy', 'summary.json',
             'completion.json', 'independent_verification.json', 'published.json')]
    files += [FAILED/'protocol.json', FAILED/'failure.json',
              E108/'protocol.json', E108/'outputs.npy', E108/'completion.json',
              E103/'protocol.json', E103/'summary.json', CAPTURE/'protocol.json', CAPTURE/'train_data.npz']
    OUT.mkdir()
    write('protocol.json', {'experiment': 'E110', 'revision': 'v2 after v1 stopped before metrics on overly rigid per-case array-shape assertion',
        'kind': 'read-only bias/derivative/quality separation on archived E109 responses',
        'checkpoint': prior['checkpoint'], 'source_hashes': sources,
        'input_hashes': {file.relative_to(ROOT).as_posix(): digest(file) for file in files},
        'conditions': LABELS, 'seeds': SEEDS, 'chains': [6100, 14100, 22100, 35100],
        'support': 'Second conditioned window only. Four fixed alternative first seeds × four previously inspected train chains. E109 baseline repeated as a comparison reference, not four independent draws. Score newly committed20:30 physical brow5; no lookahead or prefix in fidelity.',
        'derivatives': 'Backward third finite differences on 34-frame raw physical brow windows. Entry endpoints20:22 => diff indices17:20, three triplets crossing known/synthesized history. Interior endpoints23:29 => indices20:27, seven triplets wholly generated. Compare both raw pred/GT RMS and matched derivative error RMS; do not average per-example ratios. Synthetic mean/shape prefixes are hypothetical, so entry jerk is conditional boundary compatibility, not a deployed rollout seam.',
        'other_metrics': 'Per-window mean bias RMS, centered error RMS, committed RMSE, centered within-window amplitude/GT, and normalized nonbrow187 committed RMSE. Compare each condition to archived full_brow on same 16 examples; count dimensions improved separately, not a repair pass.',
        'stop': 'CPU-only, no network or model call; fail on source/input drift, nonfinite values, shape mismatch or baseline mismatch. No smoothing, clipping, new training or parameter updates.',
        'limits': 'Already inspected four train chains, one fixed second-window RNG and no closed-loop continuation. Derivative magnitude is not a perceptual naturalness score. No arbitrary new threshold, holdout usage, causal population claim or model admission.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip', 'x') as archive:
        archive.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED'})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources)}), flush=True)


def synthetic_checks():
    t = np.arange(34, dtype=np.float64)
    constant = np.broadcast_to((t*.01)[:, None], (34, 5))
    a = np.diff(constant, n=3, axis=0)
    b = np.diff(constant+.3, n=3, axis=0)
    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
    step = np.zeros((34, 5), dtype=np.float64)
    step[20:] = .2
    j = np.diff(step, n=3, axis=0)
    np.testing.assert_allclose(j[17:20, 0], [.2, -.4, .2], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(j[20:27], np.zeros((7, 5)))
    internal = np.zeros_like(step); internal[23:] = .2
    ji = np.diff(internal, n=3, axis=0)
    np.testing.assert_array_equal(ji[17:20], np.zeros((3, 5)))
    return {'status': 'PASS', 'constant_offset_jerk_invariant': True,
            'entry_step_support': [20, 21, 22], 'interior_step_no_entry_effect': True}


def metrics(physical, gt, normalized, gt_normalized):
    assert physical.ndim == 4 and physical.shape[-2:] == (34, 5)
    assert gt.ndim == 3 and gt.shape[-2:] == (34, 5)
    assert physical.shape[1] == gt.shape[0] and normalized.shape == physical.shape[:-1]+(192,)
    x = physical[:, :, 20:30]
    g = gt[None, :, 20:30]
    err = x-g
    bias = err.mean(axis=2, keepdims=True)
    centered = err-bias
    xc = x-x.mean(axis=2, keepdims=True)
    gc = g-g.mean(axis=2, keepdims=True)
    diff = np.diff(physical, n=3, axis=2)
    truth_diff = np.diff(gt, n=3, axis=1)[None]
    other = np.r_[0:141, 146:192]
    nonbrow = normalized[:, :, 20:30, :][..., other]-gt_normalized[None, :, 20:30, :][..., other]
    result = {'mean_bias_rms': rms(bias), 'centered_error_rms': rms(centered),
              'commit_rmse': rms(err), 'within_window_amplitude_ratio': rms(xc)/rms(gc),
              'nonbrow187_normalized_rmse': rms(nonbrow)}
    for label, start, stop in [('entry', 17, 20), ('interior', 20, 27)]:
        pred, truth = diff[:, :, start:stop], truth_diff[:, :, start:stop]
        result[label+'_jerk_pred_rms'] = rms(pred)
        result[label+'_jerk_gt_rms'] = rms(truth)
        result[label+'_jerk_pred_gt_ratio'] = rms(pred)/rms(truth)
        result[label+'_jerk_error_rms'] = rms(pred-truth)
    return result


def analyze():
    started = time.perf_counter()
    p = read(OUT/'protocol.json'); validate(p)
    assert not (OUT/'summary.json').exists()
    checks = synthetic_checks()
    pair = np.load(E109/'outputs.npy', allow_pickle=False)
    baseline = np.load(E109/'baseline.npy', allow_pickle=False)
    brow = np.load(E108/'outputs.npy', allow_pickle=False)
    assert pair.shape == (2, 4, 4, 34, 192)
    assert baseline.shape == (4, 34, 192)
    assert brow.shape == (5, 4, 34, 192)
    np.testing.assert_array_equal(baseline, brow[0])
    normalized = {'baseline': np.broadcast_to(baseline[None], (4, 4, 34, 192)),
        'mean_only': pair[0], 'shape_only': pair[1], 'full_brow': brow[1:]}
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    gt_normalized = bank['target'][:, 1]
    std, mean = bank['face_std'][:5], bank['face_mean'][:5]
    gt = gt_normalized[..., 141:146].astype(np.float64)*std+mean
    physical = {label: value[..., 141:146].astype(np.float64)*std+mean for label, value in normalized.items()}
    assert all(np.isfinite(array).all() for array in physical.values())
    pooled = {label: metrics(physical[label], gt, normalized[label], gt_normalized) for label in LABELS}
    starts = [int(row['start']) for row in read(CAPTURE/'protocol.json')['chains']]
    assert starts == p['chains']
    cases = []
    for seed_index, seed in enumerate(SEEDS):
        for chain, start in enumerate(starts):
            row = {'seed': seed, 'chain_start': start}
            for label in LABELS:
                row[label] = metrics(physical[label][seed_index:seed_index+1, chain:chain+1],
                                     gt[chain:chain+1],
                                     normalized[label][seed_index:seed_index+1, chain:chain+1],
                                     gt_normalized[chain:chain+1])
            cases.append(row)
    compare_keys = ('mean_bias_rms', 'centered_error_rms', 'commit_rmse',
                    'entry_jerk_error_rms', 'interior_jerk_error_rms', 'nonbrow187_normalized_rmse')
    counts = {}
    for label in LABELS[:-1]:
        counts[label] = {key: sum(row[label][key] < row['full_brow'][key] for row in cases) for key in compare_keys}
        counts[label]['amplitude_closer_to_gt'] = sum(
            abs(row[label]['within_window_amplitude_ratio']-1) <
            abs(row['full_brow']['within_window_amplitude_ratio']-1) for row in cases)
        counts[label]['all_brow_five_better'] = sum(all(
            row[label][key] < row['full_brow'][key] for key in
            ('mean_bias_rms', 'centered_error_rms', 'entry_jerk_error_rms', 'interior_jerk_error_rms'))
            and abs(row[label]['within_window_amplitude_ratio']-1) <
                abs(row['full_brow']['within_window_amplitude_ratio']-1) for row in cases)
    by_chain = []
    for chain, start in enumerate(starts):
        by_chain.append({'chain_start': start,
            'conditions': {label: metrics(physical[label][:, chain:chain+1], gt[chain:chain+1],
                                          normalized[label][:, chain:chain+1],
                                          gt_normalized[chain:chain+1]) for label in LABELS}})
    arrays = {'gt': gt, **{label: physical[label] for label in LABELS}}
    np.savez_compressed(OUT/'physical_brow_windows.npz', **arrays)
    write('summary.json', {'status': 'COMPLETE_VERIFIED_DESCRIPTIVE', 'synthetic_checks': checks,
        'pooled': pooled, 'by_chain': by_chain, 'cases': cases, 'paired_counts_vs_full_brow': counts,
        'new_model_calls': 0, 'parameter_updates': 0, 'analysis_seconds': time.perf_counter()-started,
        'limits': p['limits']})
    validate(p)
    write('completion.json', {'status': 'COMPLETE_VERIFIED_DESCRIPTIVE',
        'source_count': len(p['source_hashes']), 'new_model_calls': 0, 'parameter_updates': 0,
        'summary_sha256': digest(OUT/'summary.json'),
        'windows_sha256': digest(OUT/'physical_brow_windows.npz')})
    write('status.json', {'stage': 'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status': 'PASS', 'pooled': pooled, 'counts': counts}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'analyze'))
    actions = {'prepare': prepare, 'analyze': analyze}
    actions[parser.parse_args().action]()
