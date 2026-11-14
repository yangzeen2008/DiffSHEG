# -*- coding: utf-8 -*-
"""Independent E107 replay, pairing and seed bias-variance identity checks."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT=BASE/'brow_initial_seed_transfer_v1'
CAPTURE=BASE/'brow_train_target_feasibility_v1'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))

def main():
    assert not (OUT/'independent_verification.json').exists()
    protocol=read(OUT/'protocol.json');summary=read(OUT/'summary.json');run=read(OUT/'run.json')
    for rel,h in {**protocol['source_hashes'],**protocol['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    assert digest(protocol['checkpoint']['path'])==protocol['checkpoint']['sha256']
    pred=np.load(OUT/'predictions.npy',mmap_mode='r',allow_pickle=False)
    old=np.load(CAPTURE/'train_rolling.npy',mmap_mode='r',allow_pickle=False)
    with np.load(CAPTURE/'train_data.npz',allow_pickle=False) as bank:
        gt=bank['target'][:,:2,:,141:146].astype(np.float64)
        std=bank['face_std'][:5];mean=bank['face_mean'][:5]
    assert pred.shape==(5,4,2,34,192)
    original_diff=float(np.max(np.abs(pred[0]-np.moveaxis(old[:,:2],0,0))))
    assert original_diff<=1e-5
    assert np.array_equal(pred[:,:,1,:20],pred[:,:,0,10:30])
    assert np.array_equal(old[:,1,:20],old[:,0,10:30])
    np.testing.assert_array_equal(gt[:,1,:24],gt[:,0,10:])
    face=pred[...,141:146].astype(np.float64)*std+mean
    gt=gt*std+mean
    bias=(face[:,:,:,20:30].mean(axis=-2)-gt[None,:,:,20:30].mean(axis=-2))
    assert bias.shape==(5,4,2,5)
    per_chain=[]
    for ch in range(4):
        b=bias[:,ch];avg=b.mean(axis=0);var=b-avg
        for w in (0,1):
            lhs=rms(b[:,w])**2;rhs=rms(avg[w])**2+rms(var[:,w])**2
            assert abs(lhs-rhs)<1e-12
            stored=summary['per_chain'][ch][f'window_{w}']
            assert abs(stored['bias_rms_of_seed_mean']-rms(avg[w]))<1e-12
            assert abs(stored['between_seed_bias_rms']-rms(var[:,w]))<1e-12
        a=var[:,0].reshape(-1);c=var[:,1].reshape(-1)
        projection=float(a@c/(a@a))
        assert abs(projection-summary['per_chain'][ch]['seed_perturbation_projection_first_to_second'])<1e-12
        per_chain.append({'chain_start':summary['per_chain'][ch]['chain_start'],
          'first_seed_variation_rms':rms(var[:,0]),'second_seed_variation_rms':rms(var[:,1]),
          'projection':projection})
    avg=bias.mean(axis=0);var=bias-avg
    for w in (0,1):
        assert abs(rms(bias[:,:,w])**2-rms(avg[:,w])**2-rms(var[:,:,w])**2)<1e-12
    a=var[:,:,0].reshape(-1);c=var[:,:,1].reshape(-1)
    projection=float(a@c/(a@a))
    assert abs(projection-summary['pooled']['seed_perturbation_projection_first_to_second'])<1e-12
    assert summary['new_calls']==8 and summary['replay_calls']==2
    assert run['model_unchanged'] and run['parameter_updates']==0
    assert digest(OUT/'predictions.npy')==run['predictions_sha256']
    report={'status':'PASS','source_count':len(protocol['source_hashes']),'original_two_window_replay_max_normalized_abs_diff':original_diff,
      'second_history_exact_copy':True,'GT_overlap_exact':True,
      'bias_squared_decomposition':'PASS','pooled_projection_recomputed':projection,
      'per_chain':per_chain,'same_second_seed_for_all_first_seeds':protocol['second_window_seed'],
      'source_hashes':'PASS','checkpoint_hash':'PASS','model_unchanged':True,
      'summary_sha256':digest(OUT/'summary.json'),'predictions_sha256':digest(OUT/'predictions.npy')}
    (OUT/'independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
