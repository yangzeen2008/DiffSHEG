# -*- coding: utf-8 -*-
"""E103: CPU-only derivative locations on unchanged real E100 brow outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR = BASE / 'audio_brow_baseline_v1'
CAPTURE = BASE / 'brow_train_target_feasibility_v1'
OUT = BASE / 'brow_jitter_locations_v1'
SELF = Path(__file__).resolve()
NAMES = ['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight']
ORDERS = {'velocity': 1, 'acceleration': 2, 'jerk': 3}
FPS = 15


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value, dtype=np.float64) ** 2)))


def ratio(a, b):
    return float(a / b) if abs(b) > 1e-15 else None


def validate(p):
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel


def prepare():
    assert not OUT.exists(), 'Preserve evidence; no automatic overwrite'
    previous = read(PRIOR / 'protocol.json')
    assert read(PRIOR / 'completion.json')['status'] == 'COMPLETE_VERIFIED_CANDIDATE_REJECTED'
    validate(previous)
    old = read(CAPTURE / 'protocol.json')
    report = read(CAPTURE / 'report.json')
    assert digest(CAPTURE / 'train_rolling.npy') == report['output_sha256']
    files = [PRIOR / 'protocol.json', PRIOR / 'completion.json', CAPTURE / 'protocol.json', CAPTURE / 'completion.json',
             CAPTURE / 'report.json', CAPTURE / 'train_data.npz', CAPTURE / 'train_rolling.npy']
    sources = {**previous['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    OUT.mkdir()
    p = {'experiment': 'E103', 'kind': 'descriptive location audit, not a candidate quality test',
         'chains': old['chains'], 'checkpoint_identity': old['checkpoint'], 'split': 'train',
         'reused_windows': 80, 'new_network_calls': 0, 'parameter_updates': 0, 'fps': FPS, 'names': NAMES,
         'support': 'Use real raw E100 outputs, not E100 synthetic targets or E102 predictions. Physical brow5 columns141:146. Each window commit20:30 only; conditional offsets1..19 are primary, offset0 separately.',
         'groups': {'entry': 'committed endpoints20,21,22 (3)', 'interior': 'endpoints23..29 (7)',
                    'primary_counts_per_chain': '19*3=57 entry and19*7=133 interior; 190unique endpoints, each5coefficients'},
         'derivatives': 'Backward finite differences orders1,2,3; raw coefficient/frame^order plus coefficient/second^order RMS using15^order. Common3/7 partition for all orders; exact crossing supports firstorder endpoints also separately reported.',
         'independent_check': 'Stitch initial20frames +20*10committedframes =>220frames. Compute differences once, then index original window endpoints. Require exact equality with per-window derivative values.',
         'statistics': 'Pred/GT RMS and same-time derivative error, p95/p99/max endpoint5D RMS, entry squared-energy share (entry count30%), per-window counts, per-phase profile, amplitude and mean error. Ratio of sums, never mean of individual ratios. No smoothing, clipping, demeaning before differentiation or frequency filtering.',
         'peak_rule': 'Report top10predictedjerk endpoints across76conditionalwindows, retaining GT value and region. Exploratory extremes, no selection of training/evaluation subsets.',
         'plots': 'All4chains common-scale derivative ratio/location charts and waveform of fixed browInnerUp (index2), alongside full5D jerk RMS. No output-dependent choice of coefficient.',
         'limits': 'Known4trainingclips, one sampled trajectory each. Derivative magnitude is not perceptual jitter certification; ground-truth motion has genuine fast changes. No causal attribution, population test, training admission or reserved holdout use.',
         'source_hashes': sources, 'input_hashes': {f.relative_to(ROOT).as_posix(): digest(f) for f in files}}
    write('protocol.json', p)
    with zipfile.ZipFile(OUT / 'analysis_source.zip', 'x') as z:
        z.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED'})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources), 'primary_endpoints': 760}))


def derivatives(value):
    return {name: np.diff(value, n=n, axis=2)[:, :, 20-n:30-n] for name, n in ORDERS.items()}


def stitch(value):
    return np.concatenate([value[:, 0, :20], value[:, :, 20:30].reshape(len(value), -1, 5)], axis=1)


def synthetic_checks():
    t = np.arange(224, dtype=np.float64)
    def windows(sequence):
        return np.stack([sequence[10*k:10*k+34] for k in range(20)])[None]
    line = np.broadcast_to(t[:, None] * .01, (224, 5))
    d = derivatives(windows(line))
    np.testing.assert_allclose(d['velocity'], .01, atol=1e-14)
    np.testing.assert_allclose(d['acceleration'], 0, atol=1e-14)
    np.testing.assert_allclose(d['jerk'], 0, atol=1e-14)
    for endpoint, expected_region in [(30, 'entry'), (35, 'interior')]:
        step = np.zeros((224, 5)); step[endpoint:] = .2
        j = derivatives(windows(step))['jerk'][0, 1]
        local = endpoint - 30
        np.testing.assert_allclose(j[local:local+3, 0], [.2, -.4, .2], atol=1e-14)
        energy = np.sum(j ** 2, axis=1)
        assert abs(energy.sum() - 5 * 6 * .2 ** 2) < 1e-12
        assert (energy[3:].sum() if expected_region == 'entry' else energy[:3].sum()) == 0
    q = (t[:, None] / 224) ** 3 * np.ones((1, 5))
    original, shifted = derivatives(windows(q)), derivatives(windows(q + .3))
    for name in ORDERS:
        np.testing.assert_allclose(original[name], shifted[name], atol=1e-14, rtol=0)
    return {'status': 'PASS', 'cases': ['linear motion has no artificial seam acceleration/jerk',
             'step at boundary occupies first3endpoints with analytic jerk energy',
             'step inside segment has zero entry energy', 'constant bias does not change derivatives']}


def score(pred, gt, order):
    pe, ge = np.sqrt(np.mean(pred ** 2, axis=-1)), np.sqrt(np.mean(gt ** 2, axis=-1))
    pr, gr = rms(pred), rms(gt)
    return {'pred_rms_per_frame': pr, 'gt_rms_per_frame': gr, 'pred_gt_ratio': ratio(pr, gr),
            'pred_rms_per_second': pr * FPS ** order, 'gt_rms_per_second': gr * FPS ** order,
            'matched_derivative_error_rms_per_frame': rms(pred - gt),
            'pred_endpoint_quantiles': {str(q): float(np.quantile(pe, q)) for q in (.95, .99, 1)},
            'gt_endpoint_quantiles': {str(q): float(np.quantile(ge, q)) for q in (.95, .99, 1)},
            'endpoint_count': int(pe.size)}


def fidelity(pred, gt):
    pred, gt = pred[:, :, 20:30], gt[:, :, 20:30]
    err = pred - gt
    bias = err.mean(axis=2, keepdims=True)
    pa = rms(pred - pred.mean(axis=(1, 2), keepdims=True))
    ga = rms(gt - gt.mean(axis=(1, 2), keepdims=True))
    pw = rms(pred - pred.mean(axis=2, keepdims=True)); gw = rms(gt - gt.mean(axis=2, keepdims=True))
    return {'commit_rmse': rms(err), 'window_mean_error_rms': rms(bias), 'within_window_error_rms': rms(err - bias),
            'chain_amplitude_pred': pa, 'chain_amplitude_gt': ga, 'chain_amplitude_ratio': ratio(pa, ga),
            'within_window_amplitude_pred': pw, 'within_window_amplitude_gt': gw, 'within_window_amplitude_ratio': ratio(pw, gw)}


def summarize(pd, gd):
    result = {}
    for name, order in ORDERS.items():
        pr, gt = pd[name], gd[name]
        # Shape: selected chains, selected windows, ten endpoints, five coefficients.
        entry, interior, all_values = score(pr[:, :, :3], gt[:, :, :3], order), score(pr[:, :, 3:], gt[:, :, 3:], order), score(pr, gt, order)
        result[name] = {'entry': entry, 'interior': interior, 'all': all_values,
                        'pred_entry_energy_share': ratio(np.sum(pr[:, :, :3] ** 2), np.sum(pr ** 2)),
                        'gt_entry_energy_share': ratio(np.sum(gt[:, :, :3] ** 2), np.sum(gt ** 2)),
                        'matched_error_entry_energy_share': ratio(np.sum((pr[:, :, :3] - gt[:, :, :3]) ** 2), np.sum((pr - gt) ** 2)),
                        'pred_entry_to_interior_rms': ratio(entry['pred_rms_per_frame'], interior['pred_rms_per_frame']),
                        'gt_entry_to_interior_rms': ratio(entry['gt_rms_per_frame'], interior['gt_rms_per_frame']),
                        'entry_windows_above_gt': int(np.sum(np.mean(pr[:, :, :3] ** 2, axis=(2, 3)) > np.mean(gt[:, :, :3] ** 2, axis=(2, 3)))),
                        'interior_windows_above_gt': int(np.sum(np.mean(pr[:, :, 3:] ** 2, axis=(2, 3)) > np.mean(gt[:, :, 3:] ** 2, axis=(2, 3)))),
                        'exact_cross_boundary_first_order_endpoints': score(pr[:, :, :order], gt[:, :, :order], order)}
    return result


def analyze():
    started = time.perf_counter()
    p = read(OUT / 'protocol.json'); validate(p)
    assert not (OUT / 'summary.json').exists()
    checks = synthetic_checks()
    raw = np.load(CAPTURE / 'train_rolling.npy', allow_pickle=False)
    with np.load(CAPTURE / 'train_data.npz', allow_pickle=False) as bank:
        target, mean, std = bank['target'], bank['face_mean'][:5], bank['face_std'][:5]
    assert raw.shape == target.shape == (4, 20, 34, 192)
    assert np.isfinite(raw).all() and np.isfinite(target).all()
    np.testing.assert_array_equal(raw[:, 1:, :20], raw[:, :-1, 10:30])
    pred = raw[..., 141:146].astype(np.float64) * std + mean
    gt = target[..., 141:146].astype(np.float64) * std + mean
    np.testing.assert_array_equal(gt[:, 1:, :24], gt[:, :-1, 10:])
    pd, gd = derivatives(pred), derivatives(gt)
    ps, gs = stitch(pred), stitch(gt)
    assert ps.shape == gs.shape == (4, 220, 5)
    endpoints = 20 + 10 * np.arange(20)[:, None] + np.arange(10)[None]
    assert len(np.unique(endpoints)) == 200
    for values, stitched, dd in [(pred, ps, pd), (gt, gs, gd)]:
        for k in range(20):
            np.testing.assert_array_equal(values[:, k, :30], stitched[:, 10*k:10*k+30])
        for name, n in ORDERS.items():
            whole = np.diff(stitched, n=n, axis=1)[:, endpoints-n]
            np.testing.assert_array_equal(dd[name], whole)
    primary = summarize({n: x[:, 1:] for n, x in pd.items()}, {n: x[:, 1:] for n, x in gd.items()})
    initial = summarize({n: x[:, :1] for n, x in pd.items()}, {n: x[:, :1] for n, x in gd.items()})
    chains = []
    for ci, source in enumerate(p['chains']):
        values = summarize({n: x[ci:ci+1, 1:] for n, x in pd.items()}, {n: x[ci:ci+1, 1:] for n, x in gd.items()})
        chains.append({'start': source['start'], 'clip': source['clip'], 'derivatives': values,
                       'fidelity': fidelity(pred[ci:ci+1, 1:], gt[ci:ci+1, 1:]),
                       'initial': summarize({n: x[ci:ci+1, :1] for n, x in pd.items()}, {n: x[ci:ci+1, :1] for n, x in gd.items()}),
                       'initial_fidelity': fidelity(pred[ci:ci+1, :1], gt[ci:ci+1, :1])})
    per_window = []
    for ci, source in enumerate(p['chains']):
        for k in range(20):
            per_window.append({'chain_start': source['start'], 'offset': k,
                               'derivatives': summarize({n: x[ci:ci+1, k:k+1] for n, x in pd.items()}, {n: x[ci:ci+1, k:k+1] for n, x in gd.items()})})
    jerk_energy = np.mean(pd['jerk'][:, 1:] ** 2, axis=-1)
    top = []
    for flat in np.argsort(jerk_energy, axis=None)[-10:][::-1]:
        ci, k, j = np.unravel_index(flat, jerk_energy.shape); k += 1
        top.append({'chain_start': p['chains'][ci]['start'], 'window_offset': int(k), 'local_endpoint': int(20+j),
                    'chain_frame': int(20+10*k+j), 'region': 'entry' if j < 3 else 'interior',
                    'pred_jerk_endpoint_rms': float(np.sqrt(jerk_energy[ci, k-1, j])),
                    'gt_jerk_endpoint_rms': rms(gd['jerk'][ci, k, j]),
                    'error_jerk_endpoint_rms': rms(pd['jerk'][ci, k, j] - gd['jerk'][ci, k, j])})
    profiles = {n: {'pred_rms': np.sqrt(np.mean(pd[n][:, 1:] ** 2, axis=(0, 1, 3))).tolist(),
                    'gt_rms': np.sqrt(np.mean(gd[n][:, 1:] ** 2, axis=(0, 1, 3))).tolist()} for n in ORDERS}
    joint = {name: summarize({n: x[:, 1:, :, ji:ji+1] for n, x in pd.items()}, {n: x[:, 1:, :, ji:ji+1] for n, x in gd.items()}) for ji, name in enumerate(NAMES)}
    summary = {'status': 'COMPLETE_DESCRIPTIVE', 'primary': primary, 'initial': initial,
               'primary_fidelity': fidelity(pred[:, 1:], gt[:, 1:]), 'initial_fidelity': fidelity(pred[:, :1], gt[:, :1]),
               'chains': chains, 'by_coefficient': joint, 'phase_profiles': profiles, 'per_window': per_window, 'top10_predicted_jerk': top,
               'new_network_calls': 0, 'parameter_updates': 0, 'training_admitted': False, 'limits': p['limits']}
    write('summary.json', summary)
    np.savez_compressed(OUT / 'derivatives.npz', **{f'pred_{k}': v for k, v in pd.items()}, **{f'gt_{k}': v for k, v in gd.items()},
                        pred_stitched=ps, gt_stitched=gs, endpoints=endpoints)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, title) in zip(axes.flat[:3], [('velocity', '速度 RMS / 同帧GT'), ('acceleration', '加速度 RMS / 同帧GT'), ('jerk', 'jerk RMS / 同帧GT')]):
        groups = [c['derivatives'][name] for c in chains] + [primary[name]]
        x = np.arange(5)
        ax.bar(x-.18, [c['entry']['pred_gt_ratio'] for c in groups], .36, label='接缝前3终点', color='#b76572')
        ax.bar(x+.18, [c['interior']['pred_gt_ratio'] for c in groups], .36, label='段内后7终点', color='#4c87aa')
        ax.set_xticks(x, [str(c['start']) for c in chains] + ['汇总']); ax.axhline(1, color='#777', linestyle='--', linewidth=1)
        ax.set_title(title); ax.grid(axis='y', alpha=.15); ax.legend(fontsize=8)
    ax = axes.flat[3]
    ax.plot(range(20, 30), profiles['jerk']['pred_rms'], 'o-', color='#b76572', label='真实生成')
    ax.plot(range(20, 30), profiles['jerk']['gt_rms'], 'o-', color='#4c87aa', label='GT')
    ax.axvspan(19.7, 22.5, color='#b76572', alpha=.08); ax.set_xlim(19.7, 29.3)
    ax.set_title('按提交终点位置的 jerk RMS'); ax.set_xlabel('窗口内帧号'); ax.set_ylabel('物理系数/帧³'); ax.grid(alpha=.15); ax.legend()
    fig.text(.5, .018, '仅76个有历史窗口的真实新提交帧 · 无平滑/裁剪/去均值 · 首窗另列 · 不是感知质量认证', ha='center')
    fig.tight_layout(rect=[0, .06, 1, 1]); fig.savefig(OUT / 'jitter_locations.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex='col', sharey='col')
    for ci, source in enumerate(p['chains']):
        left, right = axes[ci]
        left.plot(np.arange(220)/FPS, gs[ci, :, 2], color='#4c87aa', label='GT')
        left.plot(np.arange(220)/FPS, ps[ci, :, 2], color='#b76572', label='真实生成')
        left.set_title(str(source['start']) + ' · 固定眉心上抬系数'); left.set_ylabel('物理系数')
        right.plot(endpoints[1:].ravel()/FPS, np.sqrt(np.mean(gd['jerk'][ci, 1:] ** 2, axis=-1)).ravel(), color='#4c87aa', label='GT')
        right.plot(endpoints[1:].ravel()/FPS, np.sqrt(np.mean(pd['jerk'][ci, 1:] ** 2, axis=-1)).ravel(), color='#b76572', label='真实生成')
        right.set_title(str(source['start']) + ' · 五维眉毛 jerk'); right.set_ylabel('终点五维RMS')
        for ax in (left, right):
            for seam in range(30, 220, 10):
                ax.axvline(seam/FPS, color='#666', alpha=.12, linewidth=.6)
            ax.grid(alpha=.12)
    axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel('相对采样起点时间（秒）'); axes[-1, 1].set_xlabel('相对采样起点时间（秒）')
    fig.text(.5, .01, '左图固定同一系数，右图统计全部五维；细竖线为滚动接缝。曲线展示不等于人脸动画审查。', ha='center')
    fig.tight_layout(rect=[0, .035, 1, 1]); fig.savefig(OUT / 'brow_waveforms.png', dpi=150); plt.close(fig)
    validate(p)
    verification = {'status': 'PASS', 'source_count': len(p['source_hashes']), 'synthetic_checks': checks,
                    'real_output_windows': 80, 'conditioned_windows': 76, 'initial_windows': 4,
                    'primary_endpoint_count': 760, 'entry_endpoints': 228, 'interior_endpoints': 532,
                    'rolling_prefix_exact': True, 'gt_overlap_exact': True,
                    'stitched_220frame_vs_window_all_orders_exact': True,
                    'derivative_values_compared_per_pred_or_gt': 4 * 20 * 10 * 5 * 3,
                    'no_duplicate_endpoints_or_lookahead': True, 'source_and_input_hashes_unchanged': True,
                    'new_network_calls': 0, 'parameter_updates': 0, 'cpu_seconds': time.perf_counter()-started}
    write('verification.json', verification); write('status.json', {'stage': 'COMPLETE_PENDING_INTERPRETATION'})
    print(json.dumps({'verification': verification, 'primary': primary, 'fidelity': summary['primary_fidelity'],
                      'chains': [{'start': c['start'], 'jerk': c['derivatives']['jerk'], 'fidelity': c['fidelity']} for c in chains], 'top10': top}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'analyze'))
    action = parser.parse_args().action
    try:
        (prepare if action == 'prepare' else analyze)()
    except Exception as e:
        if OUT.exists():
            write('failure.json', {'action': action, 'error': repr(e)}); write('status.json', {'stage': 'STOPPED', 'error': repr(e)})
        raise
