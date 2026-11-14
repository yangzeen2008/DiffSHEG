"""Paired local 100-window pure-output check of the gesture-only E4 screen candidate.

This never trains, modifies the source checkpoint, or promotes a default model.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import local_v5_pilot as pilot
import server_root_motion_validation as validation
import server_full_validation as base
from analyze_full_validation_transitions import load_windows
from probe_v5_generated_history import BASE
from utils.rotation_contract import validate_training_logic_checkpoint

ROOT=pilot.ROOT
OUT=BASE/'gesture_only_low_lr_full100'
SCREEN=BASE/'gesture_only_low_lr_screen'
RANGES='0:20,1000:20,2000:20,3000:20,4000:20'
TAG='v5A_e4_gesture_only_low_lr_full100_20260925'


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2)


def main():
    torch.set_num_threads(4)
    screen=json.loads((SCREEN/'report.json').read_text())
    protocol=json.loads((SCREEN/'protocol.json').read_text())
    if (screen['status']!='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
            or not all(screen['short_screen_gate'].values())
            or not screen['screen_candidate_weights_saved']):
        raise RuntimeError('Screen candidate did not pass its predeclared gate')
    source=ROOT/'checkpoints/beat'/pilot.PILOT/'model/ckpt_e004.tar'
    assert sha256(source)==protocol['checkpoint_sha256']
    assert pilot.code_fingerprint()==protocol['source_code_sha256']
    weights_path=SCREEN/'screen_candidate_weights.pt'
    candidate=torch.load(weights_path,map_location='cpu')
    assert candidate['status']=='SCREEN_CANDIDATE_NOT_PRODUCTION'
    assert candidate['source_checkpoint_sha256']==sha256(source)
    validate_training_logic_checkpoint(candidate['config'])
    original=torch.load(source,map_location='cpu')
    assert candidate['config']==original['config']
    assert set(candidate['encoder'])==set(original['encoder'])
    assert all(torch.equal(value,original['encoder'][name])
               for name,value in candidate['encoder'].items()
               if not name.startswith('encoder_ges.'))
    assert any(not torch.equal(value,original['encoder'][name])
               for name,value in candidate['encoder'].items()
               if name.startswith('encoder_ges.'))
    assert original['ep']==4 and original['total_it']==1505
    OUT.mkdir(exist_ok=False)
    save('protocol.json',{'scope':'Paired local 100-window pure-output candidate check; no training or postprocessing',
        'source_checkpoint_sha256':sha256(source),'screen_candidate_sha256':sha256(weights_path),
        'training_code_sha256':pilot.code_fingerprint(),'ranges':RANGES,'seed':1234,
        'prefix_frames':20,'committed_frames':10,'lookahead_frames':4,
        'sampler':'RK4/50','postprocessing':False,'production_promotion':False})
    inference_checkpoint=OUT/'screen_candidate_inference.tar'
    torch.save({'encoder':candidate['encoder'],'config':candidate['config'],
                'ep':4,'total_it':1505,'status':'SCREEN_CANDIDATE_NOT_PRODUCTION'},
               inference_checkpoint)
    del original,candidate
    validation.EXPERIMENT=pilot.PILOT
    validation.CACHE_NAME=pilot.CACHE
    validation.PREFIX_FRAMES=20
    validation.COMMIT_FRAMES=10
    validation.LOOKAHEAD_FRAMES=4
    validation.configure_base('sequential','ckpt_e004.tar')
    result=ROOT/base.result_relative(TAG,output_gt=False)
    log=OUT/'inference.log'
    if result.exists() or log.exists():
        raise FileExistsError('Candidate inference output already exists')
    args=base.build_args(blend=0,tag=TAG,ranges=RANGES,output_gt=False)
    args[0]=sys.executable
    args[args.index('--workers')+1]='0'
    args[args.index('--ckpt')+1]=str(inference_checkpoint)
    args.extend(('--seed','1234'))
    started=time.perf_counter()
    print('FULL100_INFERENCE_STARTED',flush=True)
    env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','WANDB_MODE':'offline'}
    with log.open('x',encoding='utf-8') as stream:
        subprocess.run(args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                       check=True,timeout=1800)
    print('FULL100_INFERENCE_COMPLETE',time.perf_counter()-started,flush=True)
    baseline_jobs=json.loads((BASE/'jobs.json').read_text())
    gt=Path(baseline_jobs[0]['root'])
    baseline=Path(baseline_jobs[1]['root'])
    assert result!=baseline and result.exists()
    counts={kind:len(list((result/kind).glob(suffix))) for kind,suffix in
            (('gesture','*.npy'),('expression','*.npy'),('audio','*.wav'))}
    assert counts=={'gesture':100,'expression':100,'audio':100},counts
    candidate_expr,candidate_names=load_windows(result/'expression')
    original_expr,original_names=load_windows(baseline/'expression')
    assert candidate_names==original_names
    expression_max_diff=float(np.max(np.abs(candidate_expr-original_expr)))
    expression_bitwise_equal=bool(np.array_equal(candidate_expr,original_expr))
    stats=ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train/bvh_rot'
    report_path=OUT/'pure_report.json'
    with (OUT/'metrics.log').open('x',encoding='utf-8') as stream:
        subprocess.run([sys.executable,str(ROOT/'assets/analyze_full_validation_transitions.py'),
            '--prediction-root',str(result),'--ground-truth-root',str(gt),
            '--stats-root',str(stats),'--blend','0','--scope','preflight',
            '--prefix-frames','20','--commit-frames','10','--lookahead-frames','4',
            '--gesture-layout','canonical','--summary-only','--output',str(report_path)],
            cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=300)
    report=json.loads(report_path.read_text())
    original_report=json.loads((BASE/'pure_report.json').read_text())
    def summary(value):
        quality=value['metrics']
        return {'rotation_geodesic_mse_rad2':quality['fidelity']['rotation_geodesic_mse_rad2'],
                'velocity_rms':quality['temporal']['prediction']['velocity_rms'],
                'jerk_rms':quality['temporal']['prediction']['jerk_rms'],
                'motion_spread_p90_mean_deg':quality['temporal']['prediction']['motion_spread_p90_mean_deg']}
    current,reference=summary(report),summary(original_report)
    delta={key:100*(current[key]/reference[key]-1) for key in current}
    save('comparison.json',{'status':'FULL100_REVIEW_COMPLETE_NOT_PRODUCTION_APPROVAL',
        'candidate_result':str(result),'baseline_result':str(baseline),'ground_truth_result':str(gt),
        'counts':counts,'candidate':current,'unmodified_e4':reference,'percent_change':delta,
        'expression_bitwise_equal':expression_bitwise_equal,
        'expression_max_abs_difference':expression_max_diff,
        'source_checkpoint_unchanged':sha256(source)==protocol['checkpoint_sha256'],
        'training_code_unchanged':pilot.code_fingerprint()==protocol['source_code_sha256'],
        'seconds':time.perf_counter()-started,
        'limitations':'One seed and five preselected chains; visual and wider-seed checks still required. No automatic model promotion.'})
    print(json.dumps({'stage':'COMPLETE','candidate':current,'percent_change':delta,
                      'expression_bitwise_equal':expression_bitwise_equal,
                      'expression_max_abs_difference':expression_max_diff}),flush=True)


if __name__=='__main__':
    main()
