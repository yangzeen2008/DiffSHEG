# -*- coding: utf-8 -*-
"""E100 train-only E14 history capture; candidates are evaluated offline."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import torch
import run_v5_late_lr_pair as r
import brow_continuous_target_candidate as candidate
from utils.window_stitching import audio_windows_are_consecutive

ROOT=r.ROOT
PRIOR=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1'
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1'
CACHE=r.CACHE/'train'
BASES=(6100,14100,22100,35100)
WINDOWS,MAX_SECONDS,MAX_MIB=20,600,8192
SEED=100925


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(name,value):
    target=OUT/name;tmp=target.with_suffix(target.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,target)


def validate(p):
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert r.digest(ROOT/rel)==expected,rel
    assert r.digest(p['checkpoint']['path'])==p['checkpoint']['sha256']


def select_chains():
    temporal=read(CACHE/'temporal_alignment_manifest.json')
    log=(ROOT/'logs/build_beat_4english_15_141_sync_v3_principal_v4.log').read_text(encoding='utf-8',errors='replace')
    part=log[:log.index('Prepared BEAT train motion cache')]
    names=re.findall(r'Building cache for Pose\s+(\S+)\s+----',part)
    counts=[int(v) for v in re.findall(r'(\d+) clips is expected with stride 10',part)]
    assert names==[c['clip'] for c in temporal['clips']]
    assert len(counts)==len(names)
    mapping=[];offset=0
    for clip,count in zip(temporal['clips'],counts):
        expected=(int(clip['target_frames'])//15*15-34)//10+1
        assert expected==count and count>0
        mapping.append({'clip':clip['clip'],'speaker_id':int(clip['clip'].split('_')[0])-1,
            'first_index':offset,'end_index_exclusive':offset+count})
        offset+=count
    assert offset==38468
    selected=[]
    for base in BASES:
        choices=[(max(base,m['first_index']),m) for m in mapping if max(base,m['first_index'])+WINDOWS<=m['end_index_exclusive'] and max(base,m['first_index'])<=base+200]
        start,clip=min(choices,key=lambda x:x[0])
        selected.append({'base':base,'start':start,'indices':list(range(start,start+WINDOWS)),**clip})
    assert len({c['speaker_id'] for c in selected})==4
    return selected


def prepare():
    assert not OUT.exists(),'Preserve evidence; no automatic retries'
    previous=read(PRIOR/'protocol.json')
    for rel,expected in previous['source_hashes'].items():assert r.digest(ROOT/rel)==expected,rel
    assert read(PRIOR/'completion.json')['status']=='COMPLETE_VERIFIED_NOT_PRODUCTION'
    cfg=read(r.OUT/'config.json');endpoint=previous['checkpoint']
    assert r.digest(endpoint['path'])==endpoint['sha256']
    state=torch.load(endpoint['path'],map_location='cpu',mmap=True)
    assert r.nested_hash(state['encoder'])==endpoint['model_sha256']
    assert r.nested_hash(state['opt_encoder'])==endpoint['adam_sha256']
    assert state['ep']==14 and {int(x['step']) for x in state['opt_encoder']['state'].values()}=={2265}
    del state
    checks=candidate.checks();chains=select_chains()
    opt=r.make_options(cfg,'low_lr',r.BRANCHES['low_lr']);opt.mode='test'
    dataset=r.p.BeatDataset(opt,'train',build_cache=False)
    assert len(dataset)==38468
    mm=read(CACHE/'bvh_rot_cache_len34_stride10/motion_manifest.json')
    assert mm['cache_id']==cfg['motion_cache_ids']['train'] and mm['sample_count']==38468
    rows=[]
    for i in range(WINDOWS):
        batch=torch.utils.data.default_collate([dataset[c['start']+i] for c in chains])
        batch['target']=torch.cat((batch['pose_axis_angle'],batch['facial']),-1)
        rows.append(batch)
        assert batch['target'].shape==(4,34,192) and batch['pretrain_aud_feat'].shape==(4,34,1024)
        assert batch['id'].reshape(4).tolist()==[c['speaker_id'] for c in chains]
        if i:
            torch.testing.assert_close(rows[i-1]['target'][:,10:],batch['target'][:,:24],atol=1e-5,rtol=0)
            for ci in range(4):
                assert audio_windows_are_consecutive(rows[i-1]['audio'][ci],batch['audio'][ci],pose_stride=10,pose_fps=15,audio_fps=16000)
    bank={k:np.stack([batch[k].numpy() for batch in rows],axis=1) for k in ('target','audio','aud_feat','pretrain_aud_feat','id')}
    bank['face_mean']=np.asarray(dataset.mean_facial);bank['face_std']=np.asarray(dataset.std_facial)
    del rows,dataset
    files=[PRIOR/'protocol.json',PRIOR/'completion.json',r.OUT/'config.json',
        CACHE/'temporal_alignment_manifest.json',CACHE/'bvh_rot_cache_len34_stride10/motion_manifest.json',
        CACHE/'aud_feat_cache/hubert_large_ls960_ft/manifest.json',CACHE/'axis_angle_mean.npy',CACHE/'axis_angle_std.npy',
        CACHE/'facial52/json_mean.npy',CACHE/'facial52/json_std.npy',ROOT/'logs/build_beat_4english_15_141_sync_v3_principal_v4.log']
    sources=dict(previous['source_hashes'])
    for name in ('assets/brow_continuous_target_candidate.py','assets/run_v5_brow_train_target_feasibility.py','assets/analyze_v5_brow_train_target_feasibility.py'):
        sources[name]=r.digest(ROOT/name)
    OUT.mkdir(parents=True)
    np.savez_compressed(OUT/'train_data.npz',**bank);files.append(OUT/'train_data.npz')
    protocol={'experiment':'E100','checkpoint':endpoint,'split':'train','chains':chains,'train_cache_id':mm['cache_id'],
        'sampling':'Same production E14 low_lr,RK4/50,20+10+4,batch4,FP32,deterministic,TF32off,seed100925+offset. First window no prefix; subsequent history copies prior10:30. No postprocessing or weight updates.',
        'new_output_windows':80,'sampling_calls':20,'conditioned_windows':76,'max_seconds':MAX_SECONDS,'max_cuda_allocated_mib':MAX_MIB,
        'candidate':'Only GT brow5 plus each training window own-history mean residual. Full hard return,full fixed quintic taper,and same taper with largest single window scale allowed by coefficient range and .03 commit RMSE. These are offline synthetic targets,not replayed predictions.',
        'taper_weights':candidate.taper().tolist(),'candidate_checks':checks,
        'gates':{'physical_range_tolerance':candidate.RANGE_TOL,'per_window_brow_commit_rmse_cap':candidate.FIDELITY_CAP,
            'entry_extra_derivative_max':2e-6,'lookahead_exact':True,'nonbrow_exact':True,
            'retained_mean_energy_min':candidate.MIN_RETAINED_MEAN_ENERGY,'future_jerk_le_gt_multiplier':candidate.MAX_JERK_RATIO,
            'future_jerk_additive_floor':candidate.JERK_FLOOR,'commit_amplitude_ratio_bounds':candidate.AMPLITUDE_BOUNDS,
            'apply_dynamics_gates_to':'global and each of4 chains','status':'provisional engineering screen,not perceptual acceptance'},
        'dose':'Mean residual measured only from these E14 train outputs;scale=min(1,range_bound,.03/(delta_RMS*commit_taper_RMS)). One scalar/window preserves5D direction. No tuning on validation, no search over taper or thresholds.',
        'limitations':'Four training clips/speakers,overlapping windows,not independent heldout evidence. Mean-only synthetic history omits residual time-varying errors. Passing offline targets alone does not clear production deployment.',
        'stop':'Any source/input/checkpoint mismatch,nonfinite,overlap failure,OOM,budget or invariant failure stops. No automatic retry,solver,batch,threshold or budget changes.',
        'source_hashes':sources,'input_hashes':{p.relative_to(ROOT).as_posix():r.digest(p) for p in files}}
    write('protocol.json',protocol);write('construction_checks.json',checks)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in sources:z.write(ROOT/rel,rel)
    write('status.json',{'stage':'PREPARED','parameter_updates':0})
    print(json.dumps({'stage':'PREPARED','chains':chains,'sources':len(sources),'checks':checks},ensure_ascii=False))


def run():
    started=time.perf_counter();p=read(OUT/'protocol.json');validate(p)
    with (OUT/'run_started.json').open('x',encoding='utf-8') as f:json.dump({'time':time.strftime('%Y-%m-%d %H:%M:%S')},f)
    calls=0
    def status(stage,**fields):
        row={'stage':stage,'elapsed_seconds':time.perf_counter()-started,'calls':calls,**fields};write('status.json',row);print(json.dumps(row),flush=True)
    def check():
        if time.perf_counter()-started>MAX_SECONDS:raise TimeoutError('600-second cap')
        if torch.cuda.max_memory_allocated()/2**20>MAX_MIB:raise RuntimeError('CUDA allocated cap')
    try:
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=8*2**30
        torch.cuda.reset_peak_memory_stats();status('RESTORING')
        bank=dict(np.load(OUT/'train_data.npz',allow_pickle=False))
        opt=r.make_options(read(r.OUT/'config.json'),'low_lr',r.BRANCHES['low_lr']);opt.mode='test'
        trainer=r.p.construct(opt)
        assert not hasattr(trainer,'opt_encoder')
        state=torch.load(p['checkpoint']['path'],map_location='cpu',mmap=True)
        trainer.encoder.load_state_dict(state['encoder'],strict=True);del state
        assert r.nested_hash(trainer.encoder.state_dict())==p['checkpoint']['model_sha256']
        trainer.eval_mode();predictions=[];previous=None
        with torch.no_grad():
            for i in range(WINDOWS):
                check();r.seed(SEED+i)
                context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros_like(context,dtype=torch.bool)
                if previous is not None:context[:,:20]=previous[:,10:30];mask[:,:20]=True
                condition={'gt':context,'outpainting_mask':mask}
                pred=trainer.diffusion.sample_with_inpaint(trainer.encoder,(4,34,192),
                    model_kwargs={'audio_emb':torch.from_numpy(bank['aud_feat'][:,i]).to(opt.device),
                        'length':torch.full((4,),34,dtype=torch.long,device=opt.device),
                        'person_id':trainer.one_hot(torch.from_numpy(bank['id'][:,i]),opt.speaker_dim).to(opt.device),
                        'add_cond':{'pretrain_aud_feat':torch.from_numpy(bank['pretrain_aud_feat'][:,i]).to(opt.device)},
                        'y':condition,'pe_type':opt.PE},inpaint_dict=condition,progress=False,device=opt.device)
                calls+=1;assert pred.shape==(4,34,192) and torch.isfinite(pred).all()
                if previous is not None:assert torch.equal(pred[:,:20],previous[:,10:30])
                predictions.append(pred.cpu().numpy());previous=pred
                status('SAMPLING_TRAIN',offset=i,completed_windows=4*(i+1))
        np.save(OUT/'train_rolling.npy',np.stack(predictions,axis=1))
        assert calls==20 and r.nested_hash(trainer.encoder.state_dict())==p['checkpoint']['model_sha256']
        validate(p);check()
        write('report.json',{'status':'COMPLETE_PENDING_OFFLINE_TARGETS','sampling_calls':calls,'new_output_windows':80,
            'parameter_updates':0,'optimizer_constructed':False,'model_unchanged':True,'output_sha256':r.digest(OUT/'train_rolling.npy'),
            'elapsed_seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
        status('COMPLETE_PENDING_OFFLINE_TARGETS');del trainer,pred,previous;gc.collect();torch.cuda.empty_cache()
    except Exception as error:
        status('STOPPED',error=repr(error));write('failure.json',{'error':repr(error),'calls':calls});raise


if __name__=='__main__':
    os.chdir(ROOT);parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    (prepare if parser.parse_args().action=='prepare' else run)()
