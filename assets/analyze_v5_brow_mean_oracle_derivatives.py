# -*- coding: utf-8 -*-
"""E111: read-only derivative/quality audit of E098's 95-window brow-mean oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
E098 = BASE/'brow_mean_intervention_v1'
E097 = BASE/'face_history_intervention_v1'
E103 = BASE/'brow_jitter_locations_v1'
DATA = BASE/'late_lr_pair_v1/evaluation_data.npz'
OUT = BASE/'brow_mean_oracle_derivatives_v1'
SELF = Path(__file__).resolve()
LABELS = ('baseline', 'brow_mean_gt', 'brow_gt')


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
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value, dtype=np.float64)**2)))


def prepare():
    assert not OUT.exists(), 'Preserve evidence; no overwrite'
    p = read(E098/'protocol.json')
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert read(E098/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(E098/'verification.json')['status'] == 'PASS'
    assert read(E097/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(E097/'verification.json')['status'] == 'PASS'
    assert read(E097/'baseline_replay.json')['status'] == 'PASS_EXACT'
    old = read(E103/'protocol.json')
    assert old['groups']['entry'].startswith('committed endpoints20,21,22')
    assert old['groups']['interior'].startswith('endpoints23..29')
    assert tuple(p['known_starts']) == (0, 1000, 2000, 3000, 4000)
    assert tuple(p['offsets']) == tuple(range(1,20))
    report = read(E098/'report.json')
    assert digest(E098/'brow_mean_gt.npy') == report['output_sha256']
    old_report = read(E097/'report.json')
    for name in ('baseline', 'brow_gt'):
        assert digest(E097/(name+'.npy')) == old_report['conditions'][name]['output_sha256']
    sources = {**p['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF),
        'assets/analyze_v5_brow_jitter_locations.py': digest(ROOT/'assets/analyze_v5_brow_jitter_locations.py')}
    files = [E098/name for name in ('protocol.json', 'report.json', 'summary.json', 'completion.json',
             'verification.json', 'construction_checks.json', 'brow_mean_gt.npy')]
    files += [E097/name for name in ('protocol.json', 'report.json', 'summary.json', 'completion.json',
              'verification.json', 'baseline_replay.json', 'baseline.npy', 'brow_gt.npy')]
    files += [E103/'protocol.json', E103/'summary.json', DATA,
              BASE/'late_lr_pair_v1/low_lr_rolling.npy']
    OUT.mkdir()
    write('protocol.json', {'experiment': 'E111',
        'kind': 'read-only 95-window brow-mean-oracle derivative and fidelity audit',
        'checkpoint': p['checkpoint'], 'source_hashes': sources,
        'input_hashes': {file.relative_to(ROOT).as_posix(): digest(file) for file in files},
        'conditions': LABELS, 'known_starts': p['known_starts'], 'offsets': p['offsets'],
        'support': 'Five previously inspected validation chains ×19 conditioned windows =95 per condition. Baseline and complete brow-GT history from E097, GT-mean-shift history from E098. Same archived second-window RNG per offset and original previous-window history for every independent replay. No intervention output feedback.',
        'derivatives': 'Physical brow5 backward third differences on raw34-frame windows. Entry committed endpoints20:22 use diff indices17:20, interior23:29 use indices20:27. Pooled pred/GT RMS ratio and matched derivative error RMS, never average per-window ratios. Own modified prefix is included in entry, so entry measures conditional boundary compatibility, not deployed continuous animation.',
        'quality': 'Newly committed20:30 physical brow5 mean-bias RMS, centered-error RMS, total RMSE, within-window amplitude/GT; normalized other187 committed RMSE as limited cross-channel guardrail. Report each chain and 95 paired-window counts. Do not choose a winner from bias alone.',
        'stop': 'CPU-only archived arrays; fail on hash, shape, GT overlap, nonfinite, source drift or definition mismatch. No model call, update, smoothing or default change.',
        'limits': 'GT mean is unavailable at inference and E098 prefixes can leave training range; this is an oracle counterfactual. Previously inspected validation chains, independently conditioned windows; no true closed-loop/perceptual or reserved-confirmation inference.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip', 'x') as archive:
        archive.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED'})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources), 'windows_per_condition': 95}), flush=True)


def synthetic_checks():
    x = np.zeros((1, 1, 34, 5), dtype=np.float64)
    x[:,:,20:] = .2
    d = np.diff(x, n=3, axis=2)
    np.testing.assert_allclose(d[0,0,17:20,0], [.2,-.4,.2], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(d[:,:,20:27], np.zeros((1,1,7,5)))
    y = np.zeros_like(x);y[:,:,23:] = .2
    np.testing.assert_array_equal(np.diff(y,n=3,axis=2)[:,:,17:20], np.zeros((1,1,3,5)))
    return {'status':'PASS','entry_support':[20,21,22],'interior_support':[23,24,25,26,27,28,29]}


def metrics(physical, gt, normalized, gt_normalized):
    assert physical.shape[-2:] == (34, 5) and physical.shape == gt.shape
    assert normalized.shape == gt_normalized.shape == physical.shape[:-1]+(192,)
    x,g = physical[...,20:30,:],gt[...,20:30,:]
    err = x-g
    bias = err.mean(axis=-2,keepdims=True)
    centered = err-bias
    xc = x-x.mean(axis=-2,keepdims=True)
    gc = g-g.mean(axis=-2,keepdims=True)
    other = np.r_[0:141,146:192]
    nonbrow = normalized[...,20:30,:][...,other]-gt_normalized[...,20:30,:][...,other]
    out = {'mean_bias_rms':rms(bias),'centered_error_rms':rms(centered),
        'commit_rmse':rms(err),'within_window_amplitude_ratio':rms(xc)/rms(gc),
        'nonbrow187_normalized_rmse':rms(nonbrow)}
    pd,gd = np.diff(physical,n=3,axis=-2),np.diff(gt,n=3,axis=-2)
    for label,part in (('entry',slice(17,20)),('interior',slice(20,27))):
        a,b = pd[...,part,:],gd[...,part,:]
        out[label+'_jerk_pred_rms'] = rms(a)
        out[label+'_jerk_gt_rms'] = rms(b)
        out[label+'_jerk_pred_gt_ratio'] = rms(a)/rms(b)
        out[label+'_jerk_error_rms'] = rms(a-b)
    return out


def analyze():
    started = time.perf_counter()
    p = read(OUT/'protocol.json'); validate(p)
    assert not (OUT/'summary.json').exists()
    checks = synthetic_checks()
    normalized = {'baseline':np.load(E097/'baseline.npy',allow_pickle=False),
        'brow_mean_gt':np.load(E098/'brow_mean_gt.npy',allow_pickle=False),
        'brow_gt':np.load(E097/'brow_gt.npy',allow_pickle=False)}
    bank = np.load(DATA,allow_pickle=False)
    gt_normalized = bank['target'][:,1:]
    assert gt_normalized.shape == (5,19,34,192)
    old = np.load(BASE/'late_lr_pair_v1/low_lr_rolling.npy',allow_pickle=False)
    np.testing.assert_array_equal(normalized['baseline'],old[:,1:])
    assert all(x.shape==gt_normalized.shape and np.isfinite(x).all() for x in normalized.values())
    std,mean = bank['face_std'][:5],bank['face_mean'][:5]
    gt = gt_normalized[...,141:146].astype(np.float64)*std+mean
    physical = {name:value[...,141:146].astype(np.float64)*std+mean for name,value in normalized.items()}
    pooled = {name:metrics(physical[name],gt,normalized[name],gt_normalized) for name in LABELS}
    by_chain = []
    for index,start in enumerate(p['known_starts']):
        by_chain.append({'chain_start':start,
            'conditions':{name:metrics(physical[name][index:index+1],gt[index:index+1],
                normalized[name][index:index+1],gt_normalized[index:index+1]) for name in LABELS}})
    windows = []
    for chain,start in enumerate(p['known_starts']):
        for offset in range(19):
            row = {'chain_start':start,'window_offset':offset+1}
            for name in LABELS:
                row[name] = metrics(physical[name][chain:chain+1,offset:offset+1],
                    gt[chain:chain+1,offset:offset+1],
                    normalized[name][chain:chain+1,offset:offset+1],
                    gt_normalized[chain:chain+1,offset:offset+1])
            windows.append(row)
    assert len(windows)==95
    counts={}
    for candidate in LABELS[1:]:
        counts[candidate]={}
        for key in ('mean_bias_rms','centered_error_rms','commit_rmse',
                    'entry_jerk_error_rms','interior_jerk_error_rms','nonbrow187_normalized_rmse'):
            counts[candidate][key+'_better_than_baseline']=sum(row[candidate][key]<row['baseline'][key] for row in windows)
        counts[candidate]['amplitude_closer_than_baseline']=sum(
            abs(row[candidate]['within_window_amplitude_ratio']-1)<
            abs(row['baseline']['within_window_amplitude_ratio']-1) for row in windows)
        counts[candidate]['all_five_brow_better_than_baseline']=sum(all(
            row[candidate][key]<row['baseline'][key] for key in
            ('mean_bias_rms','centered_error_rms','entry_jerk_error_rms','interior_jerk_error_rms'))
            and abs(row[candidate]['within_window_amplitude_ratio']-1)<
                abs(row['baseline']['within_window_amplitude_ratio']-1) for row in windows)
    np.savez_compressed(OUT/'physical_brow_windows.npz',gt=gt,**physical)
    write('summary.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','synthetic_checks':checks,
        'pooled':pooled,'by_chain':by_chain,'windows':windows,'paired_counts':counts,
        'new_model_calls':0,'parameter_updates':0,'analysis_seconds':time.perf_counter()-started,
        'limits':p['limits']})
    validate(p)
    write('completion.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','source_count':len(p['source_hashes']),
        'windows_per_condition':95,'new_model_calls':0,'parameter_updates':0,
        'summary_sha256':digest(OUT/'summary.json'),'windows_sha256':digest(OUT/'physical_brow_windows.npz')})
    write('status.json',{'stage':'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status':'PASS','pooled':pooled,'counts':counts},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','analyze'))
    {'prepare':prepare,'analyze':analyze}[parser.parse_args().action]()
