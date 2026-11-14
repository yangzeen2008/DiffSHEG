# -*- coding: utf-8 -*-
"""E096: CPU-only, saved-output facial error attribution after E095."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1'
CACHE = ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val'
MAP = ROOT/'paper-workbench/records/2026-09-25-val-source-index-map.json'
LABELS = ('e9', 'control', 'low_lr')
MODES = ('teacher', 'rolling')
STARTS = (0, 1000, 2000, 3000, 4000)
RESERVED = (250, 1267, 2260, 3250)
GROUPS = {
    'brow': list(range(5)), 'cheek': list(range(5, 8)),
    'blink': [8, 9], 'gaze': list(range(10, 18)),
    'eyelid_squint_wide': list(range(18, 22)), 'jaw': list(range(22, 26)),
    'mouth': list(range(26, 49)), 'nose': [49, 50],
}
GROUP_NAMES = {'brow': '眉毛', 'cheek': '脸颊', 'blink': '眨眼', 'gaze': '视线',
               'eyelid_squint_wide': '眯眼/睁眼', 'jaw': '颌部', 'mouth': '嘴部', 'nose': '鼻部'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def decompose(pred, gt):
    """[chain,time,coefficient]; independent centering inside every chain."""
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    pm, gm = pred.mean(axis=1), gt.mean(axis=1)
    pc, gc = pred-pm[:, None], gt-gm[:, None]
    pv, gv = np.mean(pc*pc, axis=1), np.mean(gc*gc, axis=1)
    covariance = np.mean(pc*gc, axis=1)
    amplitude = (np.sqrt(pv)-np.sqrt(gv))**2
    temporal = 2*(np.sqrt(pv*gv)-covariance)
    bias = (pm-gm)**2
    mse = np.mean((pred-gt)**2, axis=1)
    assert np.allclose(mse, bias+amplitude+temporal, rtol=1e-10, atol=1e-12)
    assert temporal.min() >= -1e-12
    return {'mse': mse, 'mean_bias_mse': bias, 'amplitude_mismatch_mse': amplitude,
            'temporal_mismatch_mse': temporal, 'pred_mean': pm, 'gt_mean': gm,
            'signed_mean_error': pm-gm, 'pred_variance': pv, 'gt_variance': gv,
            'covariance': covariance}


def synthetic_checks():
    g = np.tile(np.array([-1., 0., 1., 0.])[None, :, None], (2, 1, 3))
    cases = [(g, (0., 0., 0.)), (g+2, (4., 0., 0.)),
             (2*g, (0., .5, 0.)), (-g, (0., 0., 2.))]
    for p, expected in cases:
        d = decompose(p, g)
        for key, number in zip(('mean_bias_mse', 'amplitude_mismatch_mse', 'temporal_mismatch_mse'), expected):
            np.testing.assert_allclose(d[key], number, atol=1e-12)
    d = decompose(np.ones((2, 4, 3)), np.zeros((2, 4, 3)))
    np.testing.assert_allclose(d['mean_bias_mse'], 1.)
    assert sorted(i for columns in GROUPS.values() for i in columns) == list(range(51))
    return {'status': 'PASS', 'cases': ['identity', 'constant offset', 'amplitude doubling', 'sign reversal', 'constant target'], 'partition': '51 unique coefficients'}


def prepare():
    assert not OUT.exists(), 'Isolated run directory must be new; no silent overwrite'
    assert read(BASE/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(BASE/'verification.json')['status'] == 'PASS'
    report, prior = read(BASE/'report.json'), read(BASE/'protocol.json')
    for rel, expected in prior['source_hashes'].items():
        assert sha(ROOT/rel) == expected, rel
    for rel, expected in prior['cache_bindings'].items():
        assert sha(ROOT/rel) == expected, rel
    assert sha(BASE/'evaluation_data.npz') == report['evaluation_data_sha256']
    source_map, manifest = read(MAP), read(CACHE/'temporal_alignment_manifest.json')
    assert sha(CACHE/'temporal_alignment_manifest.json') == source_map['input_sha256']['temporal_manifest']
    assert sha(CACHE/'bvh_rot_cache_len34_stride10/motion_manifest.json') == source_map['input_sha256']['motion_manifest']
    files = [BASE/'report.json', BASE/'summary.json', BASE/'verification.json', BASE/'protocol.json',
             BASE/'completion.json', BASE/'evaluation_data.npz', BASE/'face_region_description.json',
             MAP, CACHE/'temporal_alignment_manifest.json', ROOT/'datasets/beat.py', ROOT/'preprocess_beat.py', Path(__file__)]
    for label in LABELS:
        for mode in MODES:
            path = BASE/(label+'_'+mode+'.npy')
            assert sha(path) == report['evaluation'][label]['outputs'][mode]
            files.append(path)
    names = None
    chains = []
    for start in STARTS:
        clip = next(c for c in source_map['clips'] if c['first_index'] <= start < c['end_index_exclusive'])
        assert start+19 < clip['end_index_exclusive']
        assert all(not clip['first_index'] <= r < clip['end_index_exclusive'] for r in RESERVED)
        meta = next(c for c in manifest['clips'] if c['clip'] == clip['clip'])
        original = ROOT/meta['source']['facial_path']
        raw = (ROOT/meta['source']['motion_path']).with_suffix('.json')
        # The historical intermediate JSON may have been removed during cache cleanup.
        # Bind the extant raw file and independently reconstruct every scored GT frame.
        b = read(raw)
        a = read(original) if original.exists() else b
        assert len(a['names']) == 51 and len(set(a['names'])) == 51
        assert a['names'] == b['names']
        if names is None:
            names = a['names']
        assert a['names'] == names
        assert np.array_equal([f['weights'] for f in a['frames']], [f['weights'] for f in b['frames']])
        assert np.array_equal([f['time'] for f in a['frames']], [f['time'] for f in b['frames']])
        files.append(raw)
        if original.exists():
            files.append(original)
        chains.append({'start': start, 'clip': clip['clip'], 'first_index': clip['first_index'],
                       'local_start_frame': 10*(start-clip['first_index']),
                       'facial_source': (original if original.exists() else raw).relative_to(ROOT).as_posix(),
                       'historical_intermediate_path': original.relative_to(ROOT).as_posix(),
                       'historical_intermediate_available': original.exists(),
                       'raw_source': raw.relative_to(ROOT).as_posix()})
    assert names[22:26] == ['jawForward', 'jawLeft', 'jawOpen', 'jawRight']
    assert all(names[i].startswith('mouth') for i in GROUPS['mouth'])
    for group, prefix in [('brow', 'brow'), ('cheek', 'cheek'), ('blink', 'eyeBlink'), ('gaze', 'eyeLook'), ('nose', 'nose')]:
        assert all(names[i].startswith(prefix) for i in GROUPS[group])
    assert names[18:22] == ['eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight']
    OUT.mkdir(parents=True)
    write('protocol.json', {'experiment': 'E096', 'scope': 'Post-hoc descriptive audit of E095 known100 saved outputs; no training, inference, candidate correction, or untouched holdout access.',
        'source_order': 'Five extant raw60FPS JSON names must agree; compare historical intermediate copies if present, explicitly record missing copies. All3400 cached target frames checked against raw timestamp interpolation at15FPS.',
        'support': 'Five independent known chains x200 committed frames, excluding each initial20 prefix; same equal support as E095.',
        'decomposition': 'Per-chain/per-coefficient MSE = mean_error^2 + (pred_std-gt_std)^2 + 2*(pred_std*gt_std-covariance). Pool additive squared terms, not RMSE. Temporal mismatch is residual co-fluctuation discrepancy, not a causal or semantic timing claim.',
        'guardrails': 'No significance, independent generalization, perceptual/lip-sync claims or new admission gate. GT-based centering is diagnostic, not a deployed correction.',
        'groups': GROUPS, 'names': names, 'chains': chains,
        'input_hashes': {p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        'time_cap_seconds': 120, 'max_extra_model_calls': 0})
    write('checks.json', synthetic_checks())
    print('PREPARED', OUT)


def summarize(d, columns):
    mse = float(d['mse'][:, columns].mean())
    pv, gv = float(d['pred_variance'][:, columns].mean()), float(d['gt_variance'][:, columns].mean())
    denominator = np.sqrt(pv*gv)
    return {'rmse': float(np.sqrt(mse)), 'mse': mse,
            **{k: float(d[k][:, columns].mean()) for k in ('mean_bias_mse', 'amplitude_mismatch_mse', 'temporal_mismatch_mse')},
            'pred_within_chain_std': float(np.sqrt(pv)), 'gt_within_chain_std': float(np.sqrt(gv)),
            'within_chain_std_ratio': float(np.sqrt(pv/gv)) if gv > 1e-14 else None,
            'pooled_centered_correlation': float(d['covariance'][:, columns].mean()/denominator) if denominator > 1e-14 else None}


def analyze():
    started = time.perf_counter()
    protocol = read(OUT/'protocol.json')
    for rel, expected in protocol['input_hashes'].items():
        assert sha(ROOT/rel) == expected, rel
    assert synthetic_checks()['status'] == 'PASS'
    bank = dict(np.load(BASE/'evaluation_data.npz', allow_pickle=False))
    stats_mean, stats_std = bank['face_mean'].astype(np.float64), bank['face_std'].astype(np.float64)
    target = bank['target'][..., 141:].astype(np.float64)*stats_std+stats_mean
    source_checks = []
    for ci, chain in enumerate(protocol['chains']):
        raw = read(ROOT/chain['facial_source'])
        weights = np.array([f['weights'] for f in raw['frames']], dtype=np.float64)
        times = np.array([f['time'] for f in raw['frames']], dtype=np.float64)
        assert np.all(np.diff(times) > 0)
        frame_indices = chain['local_start_frame']+np.arange(20)[:, None]*10+np.arange(34)[None, :]
        query = frame_indices/15.
        actual = np.stack([np.interp(query, times, weights[:, j]) for j in range(51)], axis=-1)
        max_error = float(np.max(np.abs(actual-target[ci])))
        assert max_error < 1e-6, (chain['clip'], max_error)
        source_checks.append({'clip': chain['clip'], 'max_absolute_coefficient_error': max_error, 'checked_frames_including_overlap': 680})
    gt = target[:, :, 20:30].reshape(5, 200, 51)
    summary = read(BASE/'summary.json')
    names = protocol['names']
    result = {'experiment': 'E096', 'status': 'COMPLETE_CPU_VERIFIED', 'scope': protocol['scope'],
              'names': names, 'groups': GROUPS, 'source_checks': source_checks, 'models': {}, 'comparisons': {}}
    coefficient_rows = []
    for label in LABELS:
        result['models'][label] = {}
        for mode in MODES:
            values = np.load(BASE/(label+'_'+mode+'.npy'), allow_pickle=False)
            assert values.shape == (5, 20, 34, 192) and np.isfinite(values).all()
            pred = (values[:, :, 20:30, 141:].astype(np.float64)*stats_std+stats_mean).reshape(5, 200, 51)
            d = decompose(pred, gt)
            overall = summarize(d, list(range(51)))
            assert abs(overall['rmse']-summary['models'][label][mode]['global']['face_rmse']) < 2e-8
            row = {'global': overall, 'groups': {group: summarize(d, ids) for group, ids in GROUPS.items()},
                   'coefficients': [], 'chains': []}
            for j, name in enumerate(names):
                c = {'index': j, 'name': name, **summarize(d, [j]),
                     'chain_pred_means': d['pred_mean'][:, j].tolist(), 'chain_gt_means': d['gt_mean'][:, j].tolist(),
                     'chain_signed_mean_errors': d['signed_mean_error'][:, j].tolist()}
                row['coefficients'].append(c)
                coefficient_rows.append({'model': label, 'history': mode, **{k: v for k, v in c.items() if not k.startswith('chain_')}})
            for ci, start in enumerate(STARTS):
                one = {k: v[ci:ci+1] for k, v in d.items()}
                row['chains'].append({'start': start, 'global': summarize(one, list(range(51))),
                                      'groups': {g: summarize(one, ids) for g, ids in GROUPS.items()}})
            result['models'][label][mode] = row
    for mode in MODES:
        low, control = (result['models'][k][mode] for k in ('low_lr', 'control'))
        delta = low['global']['mse']-control['global']['mse']
        changes = []
        for group, ids in GROUPS.items():
            a, b = low['groups'][group], control['groups'][group]
            changes.append({'group': group, 'coefficient_count': len(ids),
                'weighted_delta_mse': (a['mse']-b['mse'])*len(ids)/51,
                'share_of_net_delta': (a['mse']-b['mse'])*len(ids)/51/delta,
                **{key: (a[key]-b[key])*len(ids)/51 for key in ('mean_bias_mse', 'amplitude_mismatch_mse', 'temporal_mismatch_mse')}})
        assert np.isclose(sum(c['weighted_delta_mse'] for c in changes), delta, rtol=1e-10, atol=1e-12)
        result['comparisons'][mode] = {'low_lr_minus_control_mse': delta, 'groups': changes,
            'global_component_delta': {key: low['global'][key]-control['global'][key] for key in ('mean_bias_mse', 'amplitude_mismatch_mse', 'temporal_mismatch_mse')},
            'coefficients': sorted([{'index': i, 'name': names[i], 'weighted_delta_mse': (low['coefficients'][i]['mse']-control['coefficients'][i]['mse'])/51,
                                     'share_of_net_delta': (low['coefficients'][i]['mse']-control['coefficients'][i]['mse'])/51/delta} for i in range(51)], key=lambda x: -x['weighted_delta_mse'])}
    # Retain direct teacher/rolling contrasts for every model and group.
    result['history_contrasts'] = {label: {g: {key: result['models'][label]['rolling']['groups'][g][key]-result['models'][label]['teacher']['groups'][g][key]
        for key in ('mse', 'mean_bias_mse', 'amplitude_mismatch_mse', 'temporal_mismatch_mse')} for g in GROUPS} for label in LABELS}
    with (OUT/'coefficients.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(coefficient_rows[0]))
        writer.writeheader(); writer.writerows(coefficient_rows)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    x = np.arange(len(GROUPS))
    for ax, mode, title in zip(axes, MODES, ('真实历史引导', '接续自身历史')):
        baseline = np.zeros(len(x)); negative = np.zeros(len(x))
        changes = result['comparisons'][mode]['groups']
        for key, text, color in [('mean_bias_mse', '均值偏差变化', '#b56280'), ('amplitude_mismatch_mse', '幅度不匹配变化', '#ce9b3d'), ('temporal_mismatch_mse', '剩余时变误差变化', '#468db3')]:
            y = np.array([c[key] for c in changes])*1000
            bottom = np.where(y >= 0, baseline, negative)
            ax.bar(x, y, .7, bottom=bottom, label=text, color=color)
            baseline += np.maximum(y, 0); negative += np.minimum(y, 0)
        ax.axhline(0, color='#555', linewidth=1)
        ax.set_title(title); ax.set_xticks(x, [GROUP_NAMES[g] for g in GROUPS], rotation=30)
        ax.set_ylabel('对全脸 MSE 差值的贡献（×1000）')
        ax.grid(axis='y', alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('降低 LR 相对维持 LR：表情误差增加在哪里', fontsize=16)
    fig.text(.5, .015, '原100验证窗 · 物理系数空间 · 每条链内中心化 · 正数为退步，负数为改善 · 事后描述，不作因果归因', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .05, 1, .94]); fig.savefig(OUT/'region_error_decomposition.png', dpi=160); plt.close(fig)
    assert time.perf_counter()-started < protocol['time_cap_seconds']
    for rel, expected in protocol['input_hashes'].items():
        assert sha(ROOT/rel) == expected, rel
    result['seconds'] = time.perf_counter()-started
    write('summary.json', result)
    write('verification.json', {'status': 'PASS', 'source_order_verified_clips': 5,
        'source_target_frames_including_overlap': 3400, 'saved_output_arrays': 6, 'chain_mode_cases': 30,
        'decomposition_identities_checked': 1530, 'synthetic_cases': 5,
        'e095_global_metrics_reproduced': True, 'source_unchanged': True,
        'extra_model_calls': 0, 'parameter_updates': 0, 'reserved_chains_read': False, 'seconds': result['seconds']})
    print(json.dumps({'verification': read(OUT/'verification.json'), 'rolling_components': result['comparisons']['rolling']}, ensure_ascii=False))


if __name__ == '__main__':
    action = argparse.ArgumentParser()
    action.add_argument('action', choices=('prepare', 'analyze'))
    (prepare if action.parse_args().action == 'prepare' else analyze)()
