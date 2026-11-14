# -*- coding: utf-8 -*-
"""E101: CPU-only descriptive chronology of the already captured E100 train outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1'
OUT = PRIOR.parent / 'brow_bias_chronology_v1'
SELF = Path(__file__).resolve()
PHASES = {'initial': (0, 1), 'early': (1, 5), 'middle': (5, 10), 'late': (10, 20)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def ratio(a, b):
    return float(a / b) if abs(b) > 1e-15 else None


def prepare():
    assert not OUT.exists(), 'Preserve prior evidence; do not overwrite an existing run'
    previous = read(PRIOR / 'protocol.json')
    completion = read(PRIOR / 'completion.json')
    report = read(PRIOR / 'report.json')
    assert completion['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert completion['candidate_passed'] is False and report['new_output_windows'] == 80
    files = ['protocol.json', 'completion.json', 'report.json', 'summary.json', 'verification.json', 'train_data.npz', 'train_rolling.npy']
    assert digest(PRIOR / 'train_rolling.npy') == report['output_sha256']
    bank_key = (PRIOR / 'train_data.npz').relative_to(ROOT).as_posix()
    assert digest(PRIOR / 'train_data.npz') == previous['input_hashes'][bank_key]
    assert digest(PRIOR / 'summary.json') == completion['summary_sha256']
    for rel, expected in previous['source_hashes'].items():
        assert digest(ROOT / rel) == expected, rel
    OUT.mkdir()
    sources = {**previous['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    protocol = {
        'experiment': 'E101', 'type': 'posthoc descriptive audit on previously seen training outputs',
        'chains': previous['chains'], 'checkpoint_identity_from_verified_E100': previous['checkpoint'],
        'split': 'train', 'reuse_output_windows': 80, 'new_network_calls': 0, 'parameter_updates': 0,
        'imports': 'stdlib and numpy; matplotlib only for figures; no torch, model, optimizer or checkpoint deserialization',
        'source_hashes': sources,
        'input_hashes': {(PRIOR / n).relative_to(ROOT).as_posix(): digest(PRIOR / n) for n in files},
        'support': 'brow physical coefficients 141:146; every window commit20:30 is newly generated and disjoint in time. First window has no history. Later prefix0:20 copies preceding10:30.',
        'fixed_phases_offset_half_open': PHASES,
        'definitions': {
            'b_k': 'mean_time(pred_k[20:30]-GT_k[20:30]), five coefficients',
            'h_k': 'mean_time(pred_k[0:20]-GT_k[0:20]), k>=1',
            'q_k': 'mean(pred_k[20:30])-mean(pred_k[0:20])',
            'a_k': 'mean(GT_k[20:30])-mean(GT_k[0:20])',
            'd_k': 'q_k-a_k; b_k=h_k+d_k. Descriptive residual, not causal innovation.',
            'mechanical_overlap': 'h_k=(b_(k-2)+b_(k-1))/2 for k>=2; h_1=(initial10:20 bias+b_0)/2',
            'energy': 'mean(b^2)=mean(h^2)+2mean(h*d)+mean(d^2); terms may cancel and are not causal shares',
        },
        'reference_line': '.03 physical mean-bias RMS only references E100 fidelity cap; it is not a new perceptual gate or equivalent to full RMSE',
        'report': 'All4chains,all20windows; initial/early/middle/late bias and centered error, exact overlap/decomposition, descriptive history/output projection, physical range. No fitted correction or parameter search.',
        'limits': 'Four overlapping training chains with one seed trajectory each. No causal loop gain, population inference, independence assumption or generalization claim. No heldout arrays read. No training admission from this audit.',
    }
    write('protocol.json', protocol)
    with zipfile.ZipFile(OUT / 'analysis_source.zip', 'x') as z:
        z.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED', 'new_network_calls': 0, 'parameter_updates': 0})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources), 'reused_windows': 80}))


def validate(p):
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel


def components(pred, gt):
    error = pred - gt
    commit = error[:, :, 20:30]
    b = commit.mean(axis=2)
    h = error[:, 1:, :20].mean(axis=2)
    q = pred[:, 1:, 20:30].mean(axis=2) - pred[:, 1:, :20].mean(axis=2)
    a = gt[:, 1:, 20:30].mean(axis=2) - gt[:, 1:, :20].mean(axis=2)
    d = q - a
    center = commit - b[:, :, None]
    initial_tail = error[:, 0, 10:20].mean(axis=1)
    np.testing.assert_allclose(b[:, 1:], h + d, atol=2e-12, rtol=0)
    np.testing.assert_allclose(h[:, 0], (initial_tail + b[:, 0]) / 2, atol=1e-7, rtol=0)
    np.testing.assert_allclose(h[:, 1:], (b[:, :-2] + b[:, 1:-1]) / 2, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.mean(commit ** 2, axis=(2, 3)), np.mean(b ** 2, axis=2) + np.mean(center ** 2, axis=(2, 3)), atol=2e-12, rtol=0)
    return {'b': b, 'h': h, 'q': q, 'a': a, 'd': d, 'center': center, 'commit': commit, 'initial_tail': initial_tail}


def checks():
    gt = np.zeros((1, 20, 34, 5), dtype=np.float64)
    constant = np.ones_like(gt) * .2
    c = components(constant, gt)
    np.testing.assert_allclose(c['b'], .2, atol=1e-12)
    np.testing.assert_allclose(c['d'], 0, atol=1e-12)
    increasing = np.zeros_like(gt)
    for k in range(20):
        if k:
            increasing[:, k, :20] = increasing[:, k - 1, 10:30]
        increasing[:, k, 20:] = (k + 1) * .01
    c = components(increasing, gt)
    np.testing.assert_allclose(c['b'][0, :, 0], np.arange(1, 21) * .01, atol=1e-12)
    np.testing.assert_allclose(c['d'][:, 1:], .015, atol=1e-12)
    alternating = np.zeros_like(gt)
    alternating[:, :, ::2] = .1
    alternating[:, :, 1::2] = -.1
    c = components(alternating, gt)
    np.testing.assert_allclose(c['b'], 0, atol=1e-12)
    assert abs(rms(c['center']) - .1) < 1e-12
    return {'status': 'PASS', 'cases': ['constant error persists without growth', 'known linear block drift has exact 0.015 new-minus-history increment', 'alternating zero-mean jitter is separated from DC error']}


def analyze():
    started = time.perf_counter()
    p = read(OUT / 'protocol.json')
    assert not (OUT / 'summary.json').exists(), 'Do not silently overwrite results'
    validate(p)
    selfchecks = checks()
    with np.load(PRIOR / 'train_data.npz', allow_pickle=False) as z:
        target, mean, std = z['target'], z['face_mean'][:5], z['face_std'][:5]
    raw = np.load(PRIOR / 'train_rolling.npy', allow_pickle=False)
    assert raw.shape == target.shape == (4, 20, 34, 192)
    assert np.isfinite(raw).all() and np.isfinite(target).all()
    np.testing.assert_array_equal(raw[:, 1:, :20], raw[:, :-1, 10:30])
    pred = raw[..., 141:146].astype(np.float64) * std + mean
    gt = target[..., 141:146].astype(np.float64) * std + mean
    np.testing.assert_allclose(gt[:, 1:, :24], gt[:, :-1, 10:], atol=1e-7, rtol=0)
    c = components(pred, gt)
    prior = read(PRIOR / 'summary.json')
    archived_h = np.asarray([w['delta'] for w in prior['per_window']]).reshape(4, 19, 5)
    np.testing.assert_allclose(c['h'], archived_h, atol=1e-12, rtol=0)
    curves = {'bias_rms': np.sqrt(np.mean(c['b'] ** 2, axis=2)),
              'commit_rmse': np.sqrt(np.mean(c['commit'] ** 2, axis=(2, 3))),
              'centered_rmse': np.sqrt(np.mean(c['center'] ** 2, axis=(2, 3)))}
    chains = []
    for ci, source in enumerate(p['chains']):
        b, h, d = (c[k][ci] for k in ('b', 'h', 'd'))
        phases = {}
        for name, (left, right) in PHASES.items():
            phases[name] = {'mean_bias_rms': rms(b[left:right]), 'commit_rmse': rms(c['commit'][ci, left:right]),
                            'centered_rmse': rms(c['center'][ci, left:right]),
                            'mean_error_energy_fraction': ratio(np.mean(b[left:right] ** 2), np.mean(c['commit'][ci, left:right] ** 2))}
        energy = {'new_commit_mean_mse': float(np.mean(b[1:] ** 2)), 'history_mean_mse': float(np.mean(h ** 2)),
                  'cross_term': float(2 * np.mean(h * d)), 'new_minus_history_mse': float(np.mean(d ** 2))}
        assert abs(energy['new_commit_mean_mse'] - sum(energy[k] for k in ('history_mean_mse', 'cross_term', 'new_minus_history_mse'))) < 1e-12
        row = {'start': source['start'], 'clip': source['clip'], 'phases': phases,
               'initial_0to20_bias_rms': rms((pred[ci, 0, :20] - gt[ci, 0, :20]).mean(axis=0)),
               'initial_10to20_bias_rms': rms(c['initial_tail'][ci]),
               'late_to_initial_bias_rms_ratio': ratio(phases['late']['mean_bias_rms'], phases['initial']['mean_bias_rms']),
               'peak_bias_offset': int(np.argmax(curves['bias_rms'][ci])), 'peak_bias_rms': float(curves['bias_rms'][ci].max()),
               'rising_bias_transitions_out_of19': int(np.sum(np.diff(curves['bias_rms'][ci]) > 1e-9)),
               'first_bias_above_reference03_offset': next((i for i, v in enumerate(curves['bias_rms'][ci]) if v > .03), None),
               'energy_identity': energy,
               'descriptive_projection_new_on_history': ratio(np.sum(b[1:] * h), np.sum(h ** 2)),
               'descriptive_cosine_new_and_history': ratio(np.sum(b[1:] * h), np.sqrt(np.sum(b[1:] ** 2) * np.sum(h ** 2))),
               'new_output_level_change_rms': rms(c['q'][ci]), 'true_level_change_rms': rms(c['a'][ci]),
               'new_minus_history_bias_rms': rms(d),
               'commit_coefficient_min': float(pred[ci, :, 20:30].min()), 'commit_coefficient_max': float(pred[ci, :, 20:30].max()),
               'commit_coefficient_fraction_outside_unit_range': float(np.mean((pred[ci, :, 20:30] < -1e-6) | (pred[ci, :, 20:30] > 1 + 1e-6))),
               'windows': [{'offset': k, 'b': b[k].tolist(), 'mean_bias_rms': float(curves['bias_rms'][ci, k]),
                            'commit_rmse': float(curves['commit_rmse'][ci, k]), 'centered_rmse': float(curves['centered_rmse'][ci, k]),
                            'h': h[k-1].tolist() if k else None, 'new_minus_history_bias': d[k-1].tolist() if k else None} for k in range(20)]}
        chains.append(row)
    pooled = {name: {'mean_bias_rms': rms(c['b'][:, a:b]), 'commit_rmse': rms(c['commit'][:, a:b]),
                     'centered_rmse': rms(c['center'][:, a:b]),
                     'mean_error_energy_fraction': ratio(np.mean(c['b'][:, a:b] ** 2), np.mean(c['commit'][:, a:b] ** 2))}
              for name, (a, b) in PHASES.items()}
    summary = {'status': 'COMPLETE_DESCRIPTIVE_NOT_CAUSAL', 'pooled_phases': pooled, 'chains': chains,
               'all_initial_bias_above_reference03': all(x['first_bias_above_reference03_offset'] == 0 for x in chains),
               'late_bias_greater_than_initial_chains': [x['start'] for x in chains if x['late_to_initial_bias_rms_ratio'] > 1],
               'monotonically_increasing_chains': [x['start'] for x in chains if x['rising_bias_transitions_out_of19'] == 19],
               'new_network_calls': 0, 'parameter_updates': 0, 'training_admitted': False, 'limits': p['limits']}
    np.savez_compressed(OUT / 'bias_components.npz', **c, **curves)
    write('summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ci, ax in enumerate(axes.flat):
        ax.plot(range(20), curves['bias_rms'][ci], 'o-', color='#af4164', markersize=3, label='新10帧：均值偏差')
        ax.plot(range(1, 20), np.sqrt(np.mean(c['h'][ci] ** 2, axis=1)), '--', color='#3979a9', label='输入20帧：均值偏差')
        ax.plot(range(20), curves['centered_rmse'][ci], '-', color='#aaa448', label='新10帧：去均值误差')
        ax.axhline(.03, color='#777777', linewidth=.8, linestyle=':', label='0.03参考线（非新门槛）')
        ax.axvspan(-.3, .3, color='#999999', alpha=.13)
        ax.set_title(str(chains[ci]['start']) + ' · ' + chains[ci]['clip'])
        ax.set_xlim(-.3, 19.3); ax.set_xticks([0, 5, 10, 15, 19]); ax.grid(alpha=.15)
        ax.set_xlabel('窗口偏移（0为无历史首窗）'); ax.set_ylabel('物理眉毛系数 RMS')
    axes.flat[0].legend(loc='best', fontsize=8)
    fig.suptitle('眉毛偏移的起点与后续变化 · 四段既有训练输出', fontsize=14)
    fig.text(.5, .018, '每窗只统计新提交10帧；输入历史相关性包含复制结构，不是因果增益 · 无新推理/训练', ha='center')
    fig.tight_layout(rect=[0, .06, 1, .95]); fig.savefig(OUT / 'bias_chronology.png', dpi=160); plt.close(fig)
    validate(p)
    verification = {'status': 'PASS', 'construction_checks': selfchecks, 'source_count': len(p['source_hashes']),
                    'reused_windows': 80, 'new_network_calls': 0, 'checkpoint_loaded': False, 'parameter_updates': 0,
                    'rolling_prefix_exact': True, 'gt_brow_overlap_max_error': float(np.max(np.abs(gt[:, 1:, :24] - gt[:, :-1, 10:]))),
                    'E100_mean_residual_reproduced_max_error': float(np.max(np.abs(c['h'] - archived_h))),
                    'mean_transition_identity_max_error': float(np.max(np.abs(c['b'][:, 1:] - c['h'] - c['d']))),
                    'mechanical_history_identity_max_error': float(np.max(np.abs(c['h'][:, 1:] - (c['b'][:, :-2] + c['b'][:, 1:-1]) / 2))),
                    'input_hashes_unchanged': True, 'cpu_seconds': time.perf_counter() - started}
    write('verification.json', verification)
    write('status.json', {'stage': 'COMPLETE_PENDING_INTERPRETATION', 'new_network_calls': 0, 'parameter_updates': 0})
    print(json.dumps({'verification': verification, 'phases': pooled,
                      'chains': [{k: row[k] for k in ('start', 'phases', 'late_to_initial_bias_rms_ratio', 'peak_bias_offset', 'peak_bias_rms', 'rising_bias_transitions_out_of19', 'energy_identity', 'descriptive_projection_new_on_history', 'descriptive_cosine_new_and_history')} for row in chains]}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'analyze'))
    (prepare if parser.parse_args().action == 'prepare' else analyze)()
