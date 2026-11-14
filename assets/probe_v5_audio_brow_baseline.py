# -*- coding: utf-8 -*-
"""E102: fixed CPU ridge probe for audio/identity prediction of brow mean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR = BASE / 'brow_bias_chronology_v1'
CAPTURE = BASE / 'brow_train_target_feasibility_v1'
OUT = BASE / 'audio_brow_baseline_v1'
CACHE = ROOT / 'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
SELF = Path(__file__).resolve()
FIT_CLIPS, CHECK_CLIPS, ROWS = 12, 2, 24
RIDGE_LAMBDA = .001
MAX_EXTRACT_SECONDS, MAX_FIT_SECONDS = 600, 120


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def validate(p):
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel


def select():
    temporal = read(CACHE / 'temporal_alignment_manifest.json')
    log = (ROOT / 'logs/build_beat_4english_15_141_sync_v3_principal_v4.log').read_text(encoding='utf-8')
    log = log[:log.index('Prepared BEAT train motion cache')]
    names = re.findall(r'Building cache for Pose\s+(\S+)\s+----', log)
    counts = [int(n) for n in re.findall(r'(\d+) clips is expected with stride 10', log)]
    assert names == [x['clip'] for x in temporal['clips']]
    known = read(CAPTURE / 'protocol.json')['chains']
    excluded = {c['clip'] for c in known}
    mapping, offset = [], 0
    for name, count, source in zip(names, counts, temporal['clips']):
        assert (source['target_frames'] // 15 * 15 - 34) // 10 + 1 == count
        mapping.append({'clip': name, 'speaker': int(name.split('_')[0]) - 1, 'start': offset, 'count': count})
        offset += count
    assert offset == 38468
    chosen = []
    for speaker in range(4):
        eligible = [m for m in mapping if m['speaker'] == speaker and m['count'] >= 93 and m['clip'] not in excluded]
        eligible.sort(key=lambda m: hashlib.sha256(('E102-audio-brow-v1|' + m['clip']).encode()).hexdigest())
        assert len(eligible) >= FIT_CLIPS + CHECK_CLIPS
        for i, m in enumerate(eligible[:FIT_CLIPS + CHECK_CLIPS]):
            indices = (m['start'] + np.linspace(0, m['count'] - 1, ROWS).astype(int)).tolist()
            assert min(np.diff(indices)) >= 4
            chosen.append({**m, 'split': 'check' if i < CHECK_CLIPS else 'fit', 'indices': indices})
    return chosen, known


def prepare():
    assert not OUT.exists(), 'Do not overwrite evidence'
    old = read(PRIOR / 'protocol.json')
    assert read(PRIOR / 'completion.json')['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    validate(old)
    chosen, known = select()
    sources = {**old['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    files = [PRIOR / 'protocol.json', PRIOR / 'completion.json', CAPTURE / 'protocol.json', CAPTURE / 'report.json',
             CAPTURE / 'train_data.npz', CAPTURE / 'train_rolling.npy', BASE / 'late_lr_pair_v1/config.json',
             CACHE / 'temporal_alignment_manifest.json', CACHE / 'bvh_rot_cache_len34_stride10/motion_manifest.json',
             CACHE / 'aud_feat_cache/hubert_large_ls960_ft/manifest.json', CACHE / 'facial52/json_mean.npy', CACHE / 'facial52/json_std.npy',
             ROOT / 'logs/build_beat_4english_15_141_sync_v3_principal_v4.log']
    mp = read(CACHE / 'bvh_rot_cache_len34_stride10/motion_manifest.json')
    hp = read(CACHE / 'aud_feat_cache/hubert_large_ls960_ft/manifest.json')
    assert mp['cache_id'] == hp['source_motion_cache_id'] == 'aca2e0b895c84e839f2f08754ceaf7d2'
    assert mp['sample_count'] == hp['sample_count'] == 38468
    OUT.mkdir()
    p = {'experiment': 'E102', 'kind': 'CPU-only linear predictability probe, not motion-model training',
         'selected_clips': chosen, 'known_comparison_chains': known, 'train_cache_id': mp['cache_id'],
         'selection': 'Metadata-only SHA256 rank E102-audio-brow-v1|clip, within each speaker. Exclude all4E100clips. Require>=93windows. First2check,next12fit. 24equally spaced indices/clip, spacing>=4windows so34-frame inputs do not overlap.',
         'counts': {'fit_clips': 48, 'fit_rows': 1152, 'check_clips': 8, 'check_rows': 192, 'known_clips': 4, 'known_rows': 80},
         'features': 'Concatenate existing128mel and1024HuBERT features; means over history0:20,commit20:30,lookahead30:34 =>3456D. Same34-frame audio availability as original model. No motion, facial, emotion, semantic, word or clip-ID input.',
         'target': 'Physical brow5 mean over commit20:30. Speaker ID0..3 is the only nonaudio input.',
         'fixed_fit': {'lambda': RIDGE_LAMBDA, 'feature_scale_floor': 1e-6,
                       'equation': 'Fit-only speaker means mu_x,mu_y; pooled residual sd_x; Z=(X-mu_x[s])/sd_x/sqrt(D). Minimize ||Y-mu_y[s]-ZW||^2/n + lambda||W||^2. W=Z.T solve(Z Z.T+n lambda I,Yres).',
                       'inference': 'predict=clip(mu_y[s]+ZW,0,1). Raw metrics/range also reported. One solve, no hyperparameter search, no refit on checks.',
                       'control': 'mu_y[s] from exactly the same fit clips; no audio input'},
         'frozen_utility_gates': {'pooled_check_mse_reduction_vs_speaker_constant_min': .10,
                                  'improved_check_clips_min_out_of8': 6,
                                  'within_clip_centered_mse_reduction_vs_zero_change_min': .10},
         'amplitude_guardrail': 'Separately report each check clip predicted/GT std of window means; all must lie0.8..1.2 before considering baseline replacement. No jitter or full-motion claims.',
         'budgets': {'extract_seconds': MAX_EXTRACT_SECONDS, 'fit_seconds': MAX_FIT_SECONDS, 'cuda_calls': 0, 'baseline_fits': 1, 'main_model_updates': 0},
         'limits': 'Only this fixed ridge/feature design is tested. Clip-level separation, not independent speaker/session/generalization evidence. All source data are in main model training split. E10080 are previously inspected secondary comparisons; current FM trained more data and is not a fair model ranking. No reserved validation arrays.',
         'source_hashes': sources, 'input_hashes': {f.relative_to(ROOT).as_posix(): digest(f) for f in files}}
    write('protocol.json', p)
    with zipfile.ZipFile(OUT / 'probe_source.zip', 'x') as z:
        z.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED', 'main_model_updates': 0})
    print(json.dumps({'stage': 'PREPARED', 'counts': p['counts'], 'source_count': len(sources)}, ensure_ascii=False))


def features(aud, hubert):
    aud, hubert = np.asarray(aud), np.asarray(hubert)
    assert aud.shape == (34, 128) and hubert.shape == (34, 1024)
    both = np.concatenate([aud, hubert], axis=1).astype(np.float64)
    return np.concatenate([both[a:b].mean(axis=0) for a, b in ((0, 20), (20, 30), (30, 34))])


def extract():
    started = time.perf_counter()
    p = read(OUT / 'protocol.json'); validate(p)
    assert not (OUT / 'extract_started.json').exists()
    write('extract_started.json', {'time': time.strftime('%Y-%m-%d %H:%M:%S')})
    import torch
    from types import SimpleNamespace
    from datasets.beat import BeatDataset
    torch.set_num_threads(2)
    cfg = read(BASE / 'late_lr_pair_v1/config.json')
    cfg.update({'device': torch.device('cpu'), 'mode': 'test'})
    dataset = BeatDataset(SimpleNamespace(**cfg), 'train', build_cache=False)
    assert len(dataset) == 38468
    mean, std = np.asarray(dataset.mean_facial)[:5], np.asarray(dataset.std_facial)[:5]
    data = {k: [] for k in ('X', 'Y', 'speaker', 'clip', 'index', 'split')}
    rowsources = []
    for ci, source in enumerate(p['selected_clips']):
        for index in source['indices']:
            row = dataset[index]
            assert int(row['id'].item()) == source['speaker']
            x = features(row['aud_feat'].numpy(), row['pretrain_aud_feat'].numpy())
            y = (row['facial'].numpy()[20:30, :5].astype(np.float64) * std + mean).mean(axis=0)
            for k, value in {'X': x, 'Y': y, 'speaker': source['speaker'], 'clip': source['clip'], 'index': index, 'split': source['split']}.items():
                data[k].append(value)
            with dataset._get_lmdb_env().begin(write=False) as txn:
                row_hash = hashlib.sha256(txn.get(f'{index:05d}'.encode())).hexdigest()
            rowsources.append({'index': index, 'motion_record_sha256': row_hash,
                               'hubert_file_sha256': digest(Path(dataset.aud_feat_path) / f'{index:05d}.npy')})
            assert time.perf_counter() - started < MAX_EXTRACT_SECONDS
        status = {'stage': 'EXTRACTING', 'clips': ci + 1, 'rows': len(data['Y']), 'seconds': time.perf_counter() - started}
        write('status.json', status)
        if (ci + 1) % 8 == 0:
            print(json.dumps(status), flush=True)
    with np.load(CAPTURE / 'train_data.npz', allow_pickle=False) as known:
        np.testing.assert_array_equal(mean, known['face_mean'][:5]); np.testing.assert_array_equal(std, known['face_std'][:5])
        for ci, source in enumerate(p['known_comparison_chains']):
            check = dataset[source['start']]
            np.testing.assert_array_equal(check['aud_feat'].numpy(), known['aud_feat'][ci, 0])
            np.testing.assert_array_equal(check['pretrain_aud_feat'].numpy(), known['pretrain_aud_feat'][ci, 0])
            np.testing.assert_array_equal(check['facial'].numpy(), known['target'][ci, 0, :, 141:])
            for k in range(20):
                x = features(known['aud_feat'][ci, k], known['pretrain_aud_feat'][ci, k])
                y = (known['target'][ci, k, 20:30, 141:146].astype(np.float64) * std + mean).mean(axis=0)
                for key, value in {'X': x, 'Y': y, 'speaker': source['speaker_id'], 'clip': source['clip'], 'index': source['start'] + k, 'split': 'known'}.items():
                    data[key].append(value)
    bank = {k: np.asarray(v) for k, v in data.items()}
    assert bank['X'].shape == (1424, 3456) and bank['Y'].shape == (1424, 5)
    assert np.isfinite(bank['X']).all() and np.isfinite(bank['Y']).all()
    assert bank['Y'].min() >= -1e-6 and bank['Y'].max() <= 1 + 1e-6
    sets = {s: set(bank['clip'][bank['split'] == s]) for s in ('fit', 'check', 'known')}
    assert not sets['fit'] & sets['check'] and not sets['fit'] & sets['known'] and not sets['check'] & sets['known']
    np.savez_compressed(OUT / 'feature_bank.npz', **bank)
    write('row_source_hashes.json', rowsources)
    validate(p)
    assert not torch.cuda.is_initialized()
    report = {'status': 'PASS', 'seconds': time.perf_counter() - started, 'rows': len(bank['Y']),
              'feature_dimension': bank['X'].shape[1], 'clip_overlap': 0, 'current_loader_matches_archived_E100': True,
              'cuda_initialized': False, 'feature_bank_sha256': digest(OUT / 'feature_bank.npz'),
              'row_sources_sha256': digest(OUT / 'row_source_hashes.json')}
    assert report['seconds'] <= MAX_EXTRACT_SECONDS
    write('extraction.json', report); write('status.json', {'stage': 'EXTRACTED_PENDING_FIT'})
    print(json.dumps(report), flush=True)


def fit(x, y, speaker):
    mux = np.stack([x[speaker == s].mean(axis=0) for s in range(4)])
    muy = np.stack([y[speaker == s].mean(axis=0) for s in range(4)])
    xc, yc = x - mux[speaker], y - muy[speaker]
    scale = np.sqrt(np.mean(xc ** 2, axis=0)); scale[scale < 1e-6] = 1
    z = xc / scale / np.sqrt(x.shape[1])
    lhs = z @ z.T + len(z) * RIDGE_LAMBDA * np.eye(len(z))
    dual = np.linalg.solve(lhs, yc)
    normal_error = float(np.max(np.abs(lhs @ dual - yc)))
    assert normal_error < 1e-9
    return {'mux': mux, 'muy': muy, 'scale': scale, 'weight': z.T @ dual}, normal_error


def predict(model, x, speaker):
    z = (x - model['mux'][speaker]) / model['scale'] / np.sqrt(x.shape[1])
    raw = model['muy'][speaker] + z @ model['weight']
    return raw, np.clip(raw, 0, 1), model['muy'][speaker]


def metrics(y, pred, clip):
    mse = float(np.mean((pred - y) ** 2))
    yc, pc = np.zeros_like(y), np.zeros_like(pred)
    for name in np.unique(clip):
        mask = clip == name
        yc[mask] = y[mask] - y[mask].mean(axis=0)
        pc[mask] = pred[mask] - pred[mask].mean(axis=0)
    vy, vp = float(np.mean(yc ** 2)), float(np.mean(pc ** 2))
    return {'mse': mse, 'rmse': float(np.sqrt(mse)), 'centered_mse': float(np.mean((pc - yc) ** 2)),
            'gt_within_clip_variance': vy, 'pred_within_clip_variance': vp,
            'within_clip_amplitude_ratio': float(np.sqrt(vp / vy)) if vy > 1e-15 else None,
            'within_clip_correlation': float(np.mean(pc * yc) / np.sqrt(vp * vy)) if vp * vy > 1e-30 else None}


def analyze():
    started = time.perf_counter()
    p = read(OUT / 'protocol.json'); validate(p)
    er = read(OUT / 'extraction.json')
    assert er['status'] == 'PASS' and digest(OUT / 'feature_bank.npz') == er['feature_bank_sha256']
    assert not (OUT / 'fit_started.json').exists()
    write('fit_started.json', {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'baseline_fits_allowed': 1})
    bank = dict(np.load(OUT / 'feature_bank.npz', allow_pickle=False))
    take = bank['split'] == 'fit'
    assert take.sum() == 1152
    model, normal_error = fit(bank['X'][take], bank['Y'][take], bank['speaker'][take])
    raw, pred, control = predict(model, bank['X'], bank['speaker'])
    assert np.isfinite(raw).all()
    stats = {}
    for split in ('fit', 'check', 'known'):
        mask = bank['split'] == split
        stats[split] = {name: metrics(bank['Y'][mask], value[mask], bank['clip'][mask]) for name, value in [('candidate', pred), ('speaker_constant', control), ('raw_candidate', raw)]}
        stats[split]['mse_reduction_vs_constant'] = 1 - stats[split]['candidate']['mse'] / stats[split]['speaker_constant']['mse']
        stats[split]['raw_out_of_range_fraction'] = float(np.mean((raw[mask] < 0) | (raw[mask] > 1)))
    clips = []
    for split in ('check', 'known'):
        for name in sorted(np.unique(bank['clip'][bank['split'] == split])):
            mask = (bank['split'] == split) & (bank['clip'] == name)
            cm, bm = metrics(bank['Y'][mask], pred[mask], bank['clip'][mask]), metrics(bank['Y'][mask], control[mask], bank['clip'][mask])
            clips.append({'clip': name, 'split': split, 'speaker': int(bank['speaker'][mask][0]), 'candidate': cm,
                          'speaker_constant': bm, 'mse_reduction': 1 - cm['mse'] / bm['mse'],
                          'amplitude_guardrail_pass': cm['within_clip_amplitude_ratio'] is not None and .8 <= cm['within_clip_amplitude_ratio'] <= 1.2})
    checked = [x for x in clips if x['split'] == 'check']
    cm = stats['check']['candidate']
    centered_reduction = 1 - cm['centered_mse'] / cm['gt_within_clip_variance']
    gates = {'pooled_mse_improvement': stats['check']['mse_reduction_vs_constant'] >= .10,
             'six_of_eight_clips_improved': sum(x['mse_reduction'] > 0 for x in checked) >= 6,
             'centered_mse_improvement': centered_reduction >= .10}
    amplitude_pass = all(x['amplitude_guardrail_pass'] for x in checked)
    # Original FM comparison is restricted to the archived, previously inspected E100 rows.
    old = read(CAPTURE / 'protocol.json'); report = read(CAPTURE / 'report.json')
    assert digest(CAPTURE / 'train_rolling.npy') == report['output_sha256']
    with np.load(CAPTURE / 'train_data.npz', allow_pickle=False) as z:
        mean, std = z['face_mean'][:5], z['face_std'][:5]
    fm = np.load(CAPTURE / 'train_rolling.npy', allow_pickle=False)[..., 20:30, 141:146].astype(np.float64)
    fm_mean = (fm * std + mean).mean(axis=2).reshape(80, 5)
    mask = bank['split'] == 'known'
    assert list(bank['clip'][mask][::20]) == [c['clip'] for c in old['chains']]
    stats['known']['archived_FM_mean'] = metrics(bank['Y'][mask], fm_mean, bank['clip'][mask])
    for ci, source in enumerate(old['chains']):
        row = next(x for x in clips if x['clip'] == source['clip'])
        local = bank['clip'][mask] == source['clip']
        row['archived_FM_mean'] = metrics(bank['Y'][mask][local], fm_mean[local], bank['clip'][mask][local])
    np.savez_compressed(OUT / 'baseline_model.npz', **model)
    np.savez_compressed(OUT / 'predictions.npz', candidate=pred, raw_candidate=raw, speaker_constant=control, archived_FM_mean=fm_mean)
    summary = {'status': 'SCREEN_PASS' if all(gates.values()) and amplitude_pass else 'SCREEN_REJECTED',
               'utility_gates': gates, 'amplitude_guardrail_all8': amplitude_pass,
               'check_centered_mse_reduction': centered_reduction,
               'check_improved_clips': sum(x['mse_reduction'] > 0 for x in checked),
               'metrics': stats, 'clips': clips, 'baseline_fit_count': 1, 'main_model_updates': 0,
               'new_FM_network_calls': 0, 'training_admitted': False, 'limits': p['limits']}
    write('summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ids = np.arange(8)
    axes[0].bar(ids - .18, [x['speaker_constant']['rmse'] for x in checked], .36, color='#8a949d', label='说话人常量')
    axes[0].bar(ids + .18, [x['candidate']['rmse'] for x in checked], .36, color='#477ea5', label='音频+说话人回归')
    axes[0].set_ylabel('五维眉毛均值 RMSE'); axes[0].set_title('8个未参与拟合的训练片段'); axes[0].legend()
    axes[1].bar(ids, [x['candidate']['within_clip_amplitude_ratio'] for x in checked], color='#bd9951')
    axes[1].axhspan(.8, 1.2, color='#6b9a83', alpha=.18, label='预定幅度参考区间')
    axes[1].axhline(1, color='#777777', linestyle='--', linewidth=1)
    axes[1].set_ylabel('片内均值变化幅度 / GT'); axes[1].set_title('预测是否保留真实水平变化'); axes[1].legend()
    for ax in axes:
        ax.set_xticks(ids, [x['clip'] for x in checked], rotation=45, ha='right', fontsize=8); ax.grid(axis='y', alpha=.15)
    fig.text(.5, .02, '按clip分组的线性可预测性筛查 · 一次固定拟合 · 不是修复后生成模型或感知评价', ha='center')
    fig.tight_layout(rect=[0, .065, 1, 1]); fig.savefig(OUT / 'baseline_predictability.png', dpi=160); plt.close(fig)
    # Independent replay from saved parameters, and recomputation of every clip MSE.
    saved = dict(np.load(OUT / 'baseline_model.npz', allow_pickle=False))
    _, replay, _ = predict(saved, bank['X'], bank['speaker'])
    np.testing.assert_array_equal(replay, pred)
    for row in clips:
        m = bank['clip'] == row['clip']
        direct = sum(float(np.dot(pred[i] - bank['Y'][i], pred[i] - bank['Y'][i])) for i in np.flatnonzero(m)) / (int(m.sum()) * 5)
        assert abs(direct - row['candidate']['mse']) < 1e-12
    validate(p)
    assert digest(OUT / 'feature_bank.npz') == er['feature_bank_sha256']
    seconds = time.perf_counter() - started
    assert seconds < MAX_FIT_SECONDS
    v = {'status': 'PASS', 'source_count': len(p['source_hashes']), 'fit_rows': 1152, 'check_rows': 192, 'known_rows': 80,
         'fit_clip_leakage': 0, 'saved_model_replay_exact': True, 'all12_eval_clip_mse_recomputed': True,
         'normal_equation_max_residual': normal_error, 'main_model_loaded': False, 'new_FM_network_calls': 0,
         'main_model_updates': 0, 'baseline_fits': 1, 'seconds': seconds, 'input_hashes_unchanged': True}
    write('verification.json', v); write('status.json', {'stage': 'COMPLETE_PENDING_INTERPRETATION', 'candidate': summary['status']})
    print(json.dumps({'verification': v, 'gates': gates, 'amplitude_all8': amplitude_pass, 'improved_clips': summary['check_improved_clips'], 'centered_reduction': centered_reduction, 'metrics': stats, 'clips': clips}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'extract', 'analyze'))
    action = parser.parse_args().action
    try:
        {'prepare': prepare, 'extract': extract, 'analyze': analyze}[action]()
    except Exception as e:
        if OUT.exists():
            write('failure.json', {'action': action, 'error': repr(e)})
            write('status.json', {'stage': 'STOPPED', 'error': repr(e)})
        raise
