"""Full-cache local v5-A admission: preflight, one-update smoke, five-epoch pilot.

No server action, automatic recovery, cache rebuild, or long-training mode.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from probe_local_v5_gradients import ROOT,OUT,CHECKPOINT,EXPECTED_HASH,file_hash,UniDiffuser,DDPMTrainer_beat
from train_local_v5_paired_short import configure
from datasets.beat import BeatDataset
from runner import validate_beat_training_data,validate_beat_prefix_options
from utils.rotation_contract import validate_axis_angle_stats,validate_training_logic_checkpoint
from utils.training_safety import accumulation_batch_plan

CACHE='beat_4english_15_141_sync_v3_principal_v4'
PILOT='beat_FM_aa_principal_v5_temporalA_local_pilot_v1'
SMOKE='beat_FM_aa_principal_v5_temporalA_local_smoke_v1'


def code_fingerprint():
    h=hashlib.sha256()
    for sub in ('models','trainers','datasets','utils','options'):
        for p in sorted((ROOT/sub).rglob('*.py')):
            h.update(p.relative_to(ROOT).as_posix().encode());h.update(p.read_bytes())
    for name in ('runner.py','assets/local_v5_pilot.py','assets/train_local_v5_paired_short.py'):
        h.update(name.encode());h.update((ROOT/name).read_bytes())
    return h.hexdigest()


def options(action):
    marker=OUT/'full_cache_download_complete.json'
    if not marker.exists():raise RuntimeError('Full cache download has not completed; training remains blocked')
    completed=json.loads(marker.read_text())
    if completed.get('status')!='HASH_VERIFIED':raise RuntimeError('Cache transfer not verified')
    assert file_hash(OUT/'full_cache_inventory.json')==completed['inventory_sha256']
    assert file_hash(CHECKPOINT)==EXPECTED_HASH
    checkpoint=torch.load(CHECKPOINT,map_location='cpu')
    source=checkpoint['config'];del checkpoint
    opt=configure(source,'candidate_a')
    opt.name=SMOKE if action=='smoke' else PILOT
    opt.batch_size,opt.grad_accum_steps=128,2
    opt.workers,opt.persistent_workers,opt.prefetch_factor=2,True,2
    opt.num_epochs=1 if action=='smoke' else 5
    opt.debug=False
    opt.seed=1234
    opt.save_root=str(ROOT/'checkpoints/beat'/opt.name)
    opt.model_dir=str(Path(opt.save_root)/'model')
    opt.meta_dir=str(Path(opt.save_root)/'meta')
    for split in ('train','val','test'):
        setattr(opt,split+'_data_path',f'data/BEAT/beat_cache/{CACHE}/{split}/')
    opt.mean_pose_path=opt.train_data_path
    opt.new_cache,opt.rebuild_motion_cache=False,False
    opt.max_eval_samples,opt.fm_eval_unconditional_samples=512,64
    opt.eval_every_e,opt.latest_every_e,opt.save_every_e=1,1,5
    opt.no_fgd=True
    opt.log_every=25
    opt.gradient_accumulation_weighting='sample_mean_v1'
    assert opt.batch_size*opt.grad_accum_steps==256
    validate_beat_prefix_options(opt)
    random.seed(opt.seed);np.random.seed(opt.seed);torch.manual_seed(opt.seed)
    torch.set_num_threads(4)
    return opt


def datasets(opt):
    values=[]
    for split,count in (('train',38468),('val',4609)):
        base=ROOT/getattr(opt,split+'_data_path')
        if not (base/'bvh_rot_cache_len34_stride10/data.mdb').exists():
            raise RuntimeError('Missing cache; automatic rebuild forbidden')
        data=BeatDataset(opt,split,build_cache=False)
        if len(data)!=count:raise RuntimeError('Wrong full-cache sample count')
        assert validate_axis_angle_stats(base)==opt.axis_angle_stats_id
        validate_beat_training_data(data,opt,sample_count=16)
        values.append(data)
    return values


def construct(opt):
    model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    return DDPMTrainer_beat(opt,model,eval_model=None)


def preflight(opt,data):
    report={'code_sha256':code_fingerprint(),'cache':CACHE,'counts':[len(x) for x in data],
        'batch':128,'accumulation':2,'effective_batch':256,'optimizer_steps_per_epoch':151,
        'loader_tests':[],'status':'PREFLIGHT_OK'}
    for workers in (0,2):
        loader=DataLoader(data[0],batch_size=128,shuffle=False,num_workers=workers,pin_memory=True)
        started=time.perf_counter();iterator=iter(loader)
        for index in range(3):
            batch=next(iterator)
            assert batch['pose_axis_angle'].shape==(128,34,141)
            assert batch['pretrain_aud_feat'].shape==(128,34,1024)
            assert all(torch.isfinite(batch[k]).all() for k in ('pose_axis_angle','facial','aud_feat','pretrain_aud_feat'))
        report['loader_tests'].append({'workers':workers,'three_batches_seconds':time.perf_counter()-started})
        del iterator,loader;gc.collect()
    (OUT/'full_cache_preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


def smoke(opt,data):
    receipt=json.loads((OUT/'full_cache_preflight.json').read_text())
    assert receipt['code_sha256']==code_fingerprint()
    if Path(opt.save_root).exists():raise FileExistsError('Smoke exists; inspect instead of overwriting')
    Path(opt.model_dir).mkdir(parents=True)
    # Initialize the production trainer without creating an offline logging run.
    opt.mode='test'
    trainer=construct(opt)
    opt.mode='train'
    trainer.opt_encoder=torch.optim.Adam(trainer.encoder.parameters(),lr=opt.lr)
    trainer.axis_angle_mean=torch.as_tensor(data[0].mean_pose_axis_angle,device=opt.device,dtype=torch.float32)
    trainer.axis_angle_std=torch.as_tensor(np.maximum(data[0].std_pose_axis_angle,.01),device=opt.device,dtype=torch.float32)
    trainer.train_mode()
    rows=[]
    loader=DataLoader(data[0],batch_size=128,shuffle=False,num_workers=2,pin_memory=True)
    iterator=iter(loader)
    for i in range(2):
        batch=next(iterator)
        motion=torch.cat((batch['pose_axis_angle'],batch['facial']),dim=-1).to(opt.device)
        audio=batch['aud_feat'].to(opt.device)
        person=trainer.one_hot(batch['id'],opt.speaker_dim).to(opt.device)
        trainer.in_sem=batch['sem'].to(opt.device)
        cond={'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)}
        trainer.forward([audio,motion,person],add_cond=cond,inpaint_dict={})
        divisor,step=accumulation_batch_plan(i,256,128,2,128)
        rows.append(trainer.update(loss_divisor=divisor,step_optimizer=step))
    del iterator,loader
    assert all(torch.isfinite(p).all() for p in trainer.encoder.parameters())
    trainer.eval_mode()
    validation=next(iter(DataLoader(data[1],batch_size=8,shuffle=False,num_workers=0)))
    with torch.no_grad():
        prediction=trainer.generate_batch(validation['aud_feat'].to(opt.device),
            trainer.one_hot(validation['id'],opt.speaker_dim).to(opt.device),opt.net_dim_pose,
            {'pretrain_aud_feat':validation['pretrain_aud_feat'].to(opt.device)},
            {'gt':torch.zeros(8,34,192,device=opt.device),'outpainting_mask':torch.zeros(8,34,192,device=opt.device,dtype=torch.bool)})
    assert torch.isfinite(prediction).all() and prediction.shape==(8,34,192)
    path=Path(opt.model_dir)/'smoke_only.tar'
    trainer.save(str(path),0,2,None,None,None,99999,99999,0)
    checkpoint=torch.load(path,map_location='cpu')
    validate_training_logic_checkpoint(checkpoint['config'])
    assert checkpoint['config']['gradient_accumulation_weighting']=='sample_mean_v1'
    assert checkpoint['config']['axis_angle_stats_id']==opt.axis_angle_stats_id
    assert checkpoint['config']['motion_cache_ids']==opt.motion_cache_ids
    def check_finite(value):
        if torch.is_tensor(value):
            if value.is_floating_point() or value.is_complex():assert torch.isfinite(value).all()
        elif isinstance(value,dict):
            for child in value.values():check_finite(child)
        elif isinstance(value,(tuple,list)):
            for child in value:check_finite(child)
    check_finite(checkpoint)
    result={'status':'SMOKE_OK','code_sha256':code_fingerprint(),'optimizer_updates':1,'microbatches':2,
        'checkpoint_sha256':file_hash(path),'checkpoint':str(path),'losses':rows,'finite_pure_samples':8,
        'not_a_resumable_pilot':True}
    (OUT/'full_cache_smoke.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


def run(opt,data):
    receipt=json.loads((OUT/'full_cache_smoke.json').read_text())
    assert receipt['status']=='SMOKE_OK' and receipt['code_sha256']==code_fingerprint()
    assert file_hash(Path(receipt['checkpoint']))==receipt['checkpoint_sha256']
    if Path(opt.save_root).exists():raise FileExistsError('Pilot already exists; no automatic resume or overwrite')
    Path(opt.model_dir).mkdir(parents=True);Path(opt.meta_dir).mkdir()
    trainer=construct(opt)
    config={k:v if isinstance(v,(str,int,float,bool,list,dict,type(None))) else str(v) for k,v in vars(opt).items()}
    (Path(opt.save_root)/'local_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (OUT/'local_pilot_started.json').write_text(json.dumps({'pid':os.getpid(),'name':opt.name,
        'code_sha256':code_fingerprint(),'cache':CACHE,'epochs':5,'batch':128,'accumulation':2,
        'effective_batch':256,'start_time':time.strftime('%Y-%m-%dT%H:%M:%S')},indent=2),encoding='utf-8')
    print('LOCAL_V5_PILOT_STARTED '+opt.name,flush=True)
    trainer.train(*data)
    print('LOCAL_V5_PILOT_COMPLETE '+opt.name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('preflight','smoke','run'))
    args=parser.parse_args()
    os.chdir(ROOT)
    opt=options(args.action)
    data=datasets(opt)
    {'preflight':preflight,'smoke':smoke,'run':run}[args.action](opt,data)
