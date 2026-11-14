"""Bounded paired prefix-source probe for one saved gesture-only candidate chain."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation

import analyze_full_validation_transitions as metrics
from diagnose_principal_jitter import matrices,velocity,rms
import local_v5_pilot as pilot
import server_root_motion_validation as validation
import server_full_validation as base
from probe_v5_generated_history import BASE,ROOT


OUT=BASE/'gesture_only_low_lr_chain4_history_probe'
CANDIDATE=BASE/'gesture_only_low_lr_full100/screen_candidate_inference.tar'
RANGE='4000:20'


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2)


def run(kind,tag):
    validation.EXPERIMENT=pilot.PILOT
    validation.CACHE_NAME=pilot.CACHE
    validation.PREFIX_FRAMES=20
    validation.COMMIT_FRAMES=10
    validation.LOOKAHEAD_FRAMES=4
    validation.configure_base(kind,'ckpt_e004.tar')
    result=ROOT/base.result_relative(tag,output_gt=False)
    log=OUT/f'{kind}.log'
    if result.exists() or log.exists():
        raise FileExistsError((result,log))
    args=base.build_args(blend=0,tag=tag,ranges=RANGE,output_gt=False)
    args[0]=sys.executable
    args[args.index('--workers')+1]='0'
    args[args.index('--ckpt')+1]=str(CANDIDATE)
    args.extend(('--seed','1234'))
    env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','WANDB_MODE':'offline'}
    print('START',kind,flush=True)
    with log.open('x',encoding='utf-8') as stream:
        subprocess.run(args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                       check=True,timeout=600)
    counts={name:len(list((result/name).glob(suffix))) for name,suffix in
            (('gesture','*.npy'),('expression','*.npy'),('audio','*.wav'))}
    assert counts=={'gesture':20,'expression':20,'audio':20},counts
    print('COMPLETE',kind,flush=True)
    return result


def main():
    if not CANDIDATE.is_file():
        raise FileNotFoundError(CANDIDATE)
    previous=json.loads((BASE/'gesture_only_low_lr_full100/comparison.json').read_text())
    assert previous['status']=='FULL100_REVIEW_COMPLETE_NOT_PRODUCTION_APPROVAL'
    OUT.mkdir(exist_ok=False)
    save('protocol.json',{'scope':'Chain4 20-window paired self vs GT prefix; no training, no postprocessing',
        'candidate_checkpoint':str(CANDIDATE),'seed':1234,'range':RANGE,
        'source_full100_comparison':str(BASE/'gesture_only_low_lr_full100/comparison.json'),
        'prefix_frames':20,'committed_frames':10,'lookahead_frames':4,
        'caveat':'GT prefix replaces both gesture and expression history; diagnostic upper bound only.'})
    started=time.perf_counter()
    self_root=run('sequential','gesture_only_chain4_self_20260925')
    teacher_root=run('teacher_forced','gesture_only_chain4_gtprefix_20260925')
    gt_root=Path(previous['ground_truth_result'])
    stats=ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train/bvh_rot'
    mean,std=np.load(stats/'bvh_mean.npy'),np.load(stats/'bvh_std.npy')
    names=list(metrics.CANONICAL_SPINE_NECK_141_JOINTS)
    arms=[names.index(name) for name in metrics.ARM_JOINTS]
    samples={}
    for label,path in (('self',self_root),('gt_prefix',teacher_root)):
        gesture,filenames=metrics.load_windows(path/'gesture')
        expression,face_names=metrics.load_windows(path/'expression')
        assert filenames==face_names and gesture.shape[0]==20
        samples[label]={'gesture':gesture,'expression':expression}
        for index in range(20):
            audio,rate=sf.read(path/f'audio/{index:05d}.wav',dtype='float32')
            reference,ref_rate=sf.read(gt_root/f'audio/{index+80:05d}.wav',dtype='float32')
            assert rate==ref_rate==16000 and np.array_equal(audio,reference)
    first_diffs={kind:float(np.max(np.abs(samples['self'][kind][0]-samples['gt_prefix'][kind][0])))
                 for kind in ('gesture','expression')}
    assert first_diffs=={'gesture':0.0,'expression':0.0},first_diffs
    gt_pose=np.stack([np.load(gt_root/f'gesture/{index+80:05d}.npy') for index in range(20)])
    def score(pose):
        pred=matrices(pose[1:,20:30],mean,std)
        target=matrices(gt_pose[1:,20:30],mean,std)
        delta=np.swapaxes(target,-1,-2)@pred
        angle=Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude()
        v=velocity(pred)[:,:,arms]
        jerk=np.diff(v,n=2,axis=1)
        return {'rotation_mse_rad2':float(np.mean(angle**2)),
                'arm_interior_speed_rms':rms(v),
                'arm_interior_jerk_rms':rms(jerk)}
    report={'status':'BOUNDED_PREFIX_PROBE_COMPLETE_NOT_DEPLOYABLE',
            'self':score(samples['self']['gesture']),
            'gt_prefix':score(samples['gt_prefix']['gesture']),
            'ground_truth':score(gt_pose),
            'first_window_max_abs_diff':first_diffs,
            'roots':{'self':str(self_root),'gt_prefix':str(teacher_root),'ground_truth':str(gt_root)},
            'seconds':time.perf_counter()-started,
            'caveats':['One selected chain and one seed; GT history changes both gesture and face.',
                       'Teacher-forced history is not available during deployment.',
                       'Interior jerk does not capture boundary events or subjective naturalness.']}
    save('report.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
