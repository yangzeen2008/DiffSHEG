"""Local-only bounded E4 checkpoint audit and 100-window inference/quality report.

No training, server actions, smoothing, automatic retries, or output overwrite.
"""
import gc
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
import server_root_motion_validation as protocol
import analyze_full_validation_transitions as metrics
from utils.rotation_contract import validate_axis_angle_stats,validate_training_logic_checkpoint

ROOT=pilot.ROOT
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
V4=ROOT/'bvh_output/root_motion_validation/principal_v4'
RANGES='0:20,1000:20,2000:20,3000:20,4000:20'


def save(name,value):
    path=OUT/name
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)


def finite(value):
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            if not torch.isfinite(value).all():raise RuntimeError('Nonfinite checkpoint tensor')
    elif isinstance(value,dict):
        for child in value.values():finite(child)
    elif isinstance(value,(list,tuple)):
        for child in value:finite(child)


def audit():
    state=json.loads((pilot.OUT/'local_pipeline_status.json').read_text())
    assert state['stage']=='PILOT_PROCESS_FINISHED_PENDING_QUALITY_AUDIT'
    assert state['code_sha256']==pilot.code_fingerprint()
    assert 'LOCAL_V5_PILOT_COMPLETE '+pilot.PILOT in (ROOT/'logs/local_v5_run.log').read_text(errors='replace')
    cache=ROOT/'data/BEAT/beat_cache'/pilot.CACHE
    identity=validate_axis_angle_stats(cache/'train')
    expected={'name':pilot.PILOT,'num_epochs':5,'batch_size':128,'grad_accum_steps':2,
        'gradient_accumulation_weighting':'sample_mean_v1','axis_angle_stats_id':identity,
        'fm_prefix_frames':20,'fm_future_lookahead_frames':4,'fm_expression_condition':'x0',
        'fm_solver':'rk4','fm_sample_steps':50,'fm_transition_blend':0,
        'fm_rotation_speed_limit_deg':0,'fm_rotation_smoothing_strength':0}
    reports=[]
    for name in ('latest.tar','mse_best.tar','pck_best.tar','ckpt_e004.tar'):
        path=ROOT/'checkpoints/beat'/pilot.PILOT/'model'/name
        checkpoint=torch.load(path,map_location='cpu')
        cfg=checkpoint['config'];validate_training_logic_checkpoint(cfg)
        for key,value in expected.items():assert cfg.get(key)==value,(name,key,cfg.get(key),value)
        assert checkpoint['ep']==4 and checkpoint['total_it']==1505
        for split in ('train','val'):
            manifest=json.loads((cache/split/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
            assert cfg['motion_cache_ids'][split]==manifest['cache_id']
            assert cfg['hubert_cache_bindings'][split]['source_motion_cache_id']==manifest['cache_id']
        finite(checkpoint)
        steps=sorted({int(v['step']) for v in checkpoint['opt_encoder']['state'].values() if 'step' in v})
        assert steps==[755],steps
        weights=hashlib.sha256()
        for key,value in sorted(checkpoint['encoder'].items()):
            weights.update(key.encode());weights.update(value.contiguous().numpy().tobytes())
        reports.append({'name':name,'bytes':path.stat().st_size,'sha256':pilot.file_hash(path),
            'weights_sha256':weights.hexdigest(),'epoch':checkpoint['ep'],'microbatches':checkpoint['total_it'],
            'optimizer_steps':steps,'MSE':checkpoint['MSE'],'PCK':checkpoint['PCK']})
        print('CHECKPOINT_AUDIT_OK '+name,flush=True)
        del checkpoint;gc.collect()
    assert len({r['weights_sha256'] for r in reports})==1
    save('checkpoint_audit.json',{'status':'PASS','training_code_sha256':state['code_sha256'],'files':reports})


def run_job(kind,gt):
    protocol.EXPERIMENT=pilot.PILOT;protocol.CACHE_NAME=pilot.CACHE
    protocol.PREFIX_FRAMES=20;protocol.COMMIT_FRAMES=10;protocol.LOOKAHEAD_FRAMES=4
    protocol.configure_base(kind,'ckpt_e004.tar')
    tag='v5A_e4_'+('gt' if gt else kind)+'_20260924'
    base=protocol.base
    result=ROOT/base.result_relative(tag,output_gt=gt)
    log=ROOT/'logs'/('local_v5_validate_'+tag+'.log')
    if result.exists() or log.exists():raise FileExistsError('Existing inference artifact; inspect before continuing')
    args=base.build_args(blend=0,tag=tag,ranges=RANGES,output_gt=gt)
    args[0]=sys.executable;args[args.index('--workers')+1]='0'
    args.extend(('--seed','1234'))
    print('INFERENCE_STARTED '+tag,flush=True)
    env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','WANDB_MODE':'offline'}
    with log.open('x',encoding='utf-8') as f:
        subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
    counts={kind:len(list((result/kind).glob(suffix))) for kind,suffix in
        (('gesture','*.npy'),('expression','*.npy'),('audio','*.wav'))}
    assert all(count==100 for count in counts.values()),counts
    print('INFERENCE_COMPLETE '+tag,flush=True)
    return {'protocol':kind,'gt':gt,'root':str(result),'tag':tag,'counts':counts,'log':str(log)}


def analyze(jobs):
    old=json.loads((V4/'download.json').read_text())
    gt=Path(jobs[0]['root']);pred=Path(jobs[1]['root']);teacher=Path(jobs[2]['root'])
    old_gt=ROOT/old[0]['root'];old_pred=ROOT/old[1]['root']
    stats=V4/'metadata/train/bvh_rot'
    cache_stats=ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train/bvh_rot'
    for name in ('bvh_mean.npy','bvh_std.npy'):
        assert pilot.file_hash(stats/name)==pilot.file_hash(cache_stats/name)
    checks={}
    for kind in ('gesture','expression'):
        values,names=metrics.load_windows(gt/kind);reference,ref_names=metrics.load_windows(old_gt/kind)
        assert names==ref_names and values.shape==reference.shape
        if kind=='gesture':
            # Match the historical v4 physical-rotation contract. Euler exports
            # from different runtimes can differ by a few float32 units.
            from sync_v1_bvh_export import rotation_error_degrees
            mean=np.load(stats/'bvh_mean.npy');std=np.load(stats/'bvh_std.npy')
            rotation_error=rotation_error_degrees((values*std+mean).reshape(-1,141),
                (reference*std+mean).reshape(-1,141))
            assert rotation_error['max']<0.001,rotation_error
            checks['gesture_gt_rotation_error_deg']=rotation_error
        else:
            assert np.allclose(values,reference,atol=1e-6,rtol=0),kind
        checks[kind+'_gt_max_abs_diff']=float(np.max(np.abs(values-reference)))
        a,_=metrics.load_windows(pred/kind);b,_=metrics.load_windows(teacher/kind)
        delta=float(np.max(np.abs(a[::20]-b[::20])))
        assert delta<=1e-6,(kind,delta)
        checks[kind+'_paired_first_window_max_diff']=delta
    assert metrics.chain_slices(gt,old_gt,100)==[(i,i+20) for i in range(0,100,20)]
    save('comparison_contract.json',{'status':'PASS','checks':checks,'audio_equal':True,
        'seed':1234,'ranges':RANGES,'postprocessing':False,
        'limitations':'One training seed, 100 preselected windows; local vs archived server runtime differs. Coefficient fidelity is not perceptual or lip-sync quality.'})
    def command(script,*args):
        with (OUT/(Path(script).stem+'.log')).open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(ROOT/'assets'/script),*map(str,args)],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    command('compare_lookahead_common_support.py','--ground-truth-root',gt,'--stats-root',stats,
        '--candidate','principal_v4_e4',20,4,old_pred,'--candidate','temporal_v5A_e4',20,4,pred,
        '--output',OUT/'common_support.json')
    command('analyze_full_validation_transitions.py','--prediction-root',pred,'--ground-truth-root',gt,
        '--stats-root',stats,'--blend',0,'--scope','preflight','--prefix-frames',20,'--commit-frames',10,
        '--lookahead-frames',4,'--gesture-layout','canonical','--summary-only','--output',OUT/'pure_report.json')
    command('analyze_prefix_exposure_bias.py','--predicted-prefix-root',pred,'--teacher-forced-root',teacher,
        '--ground-truth-root',gt,'--stats-root',stats,'--prefix-frames',20,'--lookahead-frames',4,
        '--output',OUT/'prefix_exposure.json')


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=False)
    try:
        audit()
        jobs=[]
        for kind,gt in (('sequential',True),('sequential',False),('teacher_forced',False)):
            jobs.append(run_job(kind,gt))
            save('job_'+str(len(jobs))+'.json',jobs[-1])
        save('jobs.json',jobs)
        analyze(jobs)
        save('complete.json',{'status':'METRICS_COMPLETE_NOT_QUALITY_APPROVAL','time':time.strftime('%Y-%m-%dT%H:%M:%S')})
        print('LOCAL_V5_VALIDATION_COMPLETE',flush=True)
    except Exception as error:
        save('failed.json',{'error':str(error),'time':time.strftime('%Y-%m-%dT%H:%M:%S')})
        raise


if __name__=='__main__':main()
