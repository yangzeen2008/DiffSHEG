# -*- coding: utf-8 -*-
"""Independent E111 verification from archived raw outputs; no E111 module import."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE/'brow_mean_oracle_derivatives_v1'
E098 = BASE/'brow_mean_intervention_v1'
E097 = BASE/'face_history_intervention_v1'
DATA = BASE/'late_lr_pair_v1/evaluation_data.npz'
LABELS = ('baseline','brow_mean_gt','brow_gt')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))


def equal(a,b,name):
    assert np.isclose(a,b,rtol=1e-10,atol=1e-10),(name,a,b)


def metric(pred,true,pred_norm,true_norm):
    error=pred[...,20:30,:]-true[...,20:30,:]
    bias=error.mean(axis=-2,keepdims=True)
    centered=error-bias
    pred_amp=pred[...,20:30,:]-pred[...,20:30,:].mean(axis=-2,keepdims=True)
    true_amp=true[...,20:30,:]-true[...,20:30,:].mean(axis=-2,keepdims=True)
    other=np.r_[0:141,146:192]
    nonbrow=pred_norm[...,20:30,:][...,other]-true_norm[...,20:30,:][...,other]
    result={'mean_bias_rms':rms(bias),'centered_error_rms':rms(centered),
        'commit_rmse':rms(error),'within_window_amplitude_ratio':rms(pred_amp)/rms(true_amp),
        'nonbrow187_normalized_rmse':rms(nonbrow)}
    pd=np.diff(pred,n=3,axis=-2)
    td=np.diff(true,n=3,axis=-2)
    for name,lo,hi in (('entry',17,20),('interior',20,27)):
        a,b=pd[...,lo:hi,:],td[...,lo:hi,:]
        result[name+'_jerk_pred_rms']=rms(a)
        result[name+'_jerk_gt_rms']=rms(b)
        result[name+'_jerk_pred_gt_ratio']=rms(a)/rms(b)
        result[name+'_jerk_error_rms']=rms(a-b)
    return result


def verify_values(expected,actual,prefix):
    for key,value in actual.items():equal(expected[key],value,prefix+'/'+key)


def main():
    p,s,c=[read(OUT/name) for name in ('protocol.json','summary.json','completion.json')]
    assert s['status']==c['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    assert s['new_model_calls']==c['new_model_calls']==s['parameter_updates']==c['parameter_updates']==0
    assert c['windows_per_condition']==95
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    assert digest(OUT/'summary.json')==c['summary_sha256']
    assert digest(OUT/'physical_brow_windows.npz')==c['windows_sha256']
    norm={'baseline':np.load(E097/'baseline.npy',allow_pickle=False),
        'brow_mean_gt':np.load(E098/'brow_mean_gt.npy',allow_pickle=False),
        'brow_gt':np.load(E097/'brow_gt.npy',allow_pickle=False)}
    bank=np.load(DATA,allow_pickle=False)
    gt_norm=bank['target'][:,1:]
    assert gt_norm.shape==(5,19,34,192)
    std,offset=bank['face_std'][:5],bank['face_mean'][:5]
    gt=gt_norm[...,141:146].astype(np.float64)*std+offset
    saved=np.load(OUT/'physical_brow_windows.npz',allow_pickle=False)
    np.testing.assert_array_equal(saved['gt'],gt)
    values={}
    for name in LABELS:
        assert norm[name].shape==gt_norm.shape
        values[name]=norm[name][...,141:146].astype(np.float64)*std+offset
        np.testing.assert_array_equal(saved[name],values[name])
        verify_values(s['pooled'][name],metric(values[name],gt,norm[name],gt_norm),name+'/pooled')
    # Historical E098 physical brow RMSE uses the same committed frames and units.
    original=read(E098/'summary.json')
    for name in LABELS:
        equal(s['pooled'][name]['commit_rmse'],
              original['conditions'][name]['global']['groups']['brow']['rmse'],name+'/prior_rmse')
    assert [row['chain_start'] for row in s['by_chain']]==p['known_starts']
    for ci,start in enumerate(p['known_starts']):
        for name in LABELS:
            verify_values(s['by_chain'][ci]['conditions'][name],
                metric(values[name][ci:ci+1],gt[ci:ci+1],norm[name][ci:ci+1],gt_norm[ci:ci+1]),
                str(start)+'/'+name)
    assert len(s['windows'])==95
    for ci,start in enumerate(p['known_starts']):
        for wi in range(19):
            row=next(item for item in s['windows'] if item['chain_start']==start and item['window_offset']==wi+1)
            for name in LABELS:
                verify_values(row[name],metric(values[name][ci:ci+1,wi:wi+1],
                    gt[ci:ci+1,wi:wi+1],norm[name][ci:ci+1,wi:wi+1],gt_norm[ci:ci+1,wi:wi+1]),
                    f'{start}/{wi+1}/{name}')
    for name in LABELS[1:]:
        counts=s['paired_counts'][name]
        for key in ('mean_bias_rms','centered_error_rms','commit_rmse','entry_jerk_error_rms',
                    'interior_jerk_error_rms','nonbrow187_normalized_rmse'):
            assert counts[key+'_better_than_baseline']==sum(row[name][key]<row['baseline'][key] for row in s['windows'])
        assert counts['amplitude_closer_than_baseline']==sum(
            abs(row[name]['within_window_amplitude_ratio']-1)<
            abs(row['baseline']['within_window_amplitude_ratio']-1) for row in s['windows'])
        assert counts['all_five_brow_better_than_baseline']==sum(all(
            row[name][key]<row['baseline'][key] for key in
            ('mean_bias_rms','centered_error_rms','entry_jerk_error_rms','interior_jerk_error_rms'))
            and abs(row[name]['within_window_amplitude_ratio']-1)<
                abs(row['baseline']['within_window_amplitude_ratio']-1) for row in s['windows'])
    # Independent analytic check for the 3/7 split.
    q=np.zeros(34,dtype=np.float64);q[20:]=.2
    d=np.diff(q,n=3)
    np.testing.assert_allclose(d[17:20],[.2,-.4,.2],atol=1e-14,rtol=0)
    np.testing.assert_array_equal(d[20:27],np.zeros(7))
    q[:]=0;q[23:]=.2
    np.testing.assert_array_equal(np.diff(q,n=3)[17:20],np.zeros(3))
    result={'status':'PASS','source_count':len(p['source_hashes']),
        'archived_95_windows_per_condition_verified':True,
        'pooled_chain_window_and_counts_recomputed':True,
        'prior_e098_brow_rmse_exact':True,
        'entry_interior_support_analytic':True,
        'new_model_calls':0,'parameter_updates':0,'verifier_sha256':digest(__file__)}
    (OUT/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
