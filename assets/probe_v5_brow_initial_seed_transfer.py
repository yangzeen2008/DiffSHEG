# -*- coding: utf-8 -*-
"""E107: fixed five-seed two-window original-model brow bias transfer probe."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

import run_v5_late_lr_pair as r

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR=BASE/'brow_history_target_feasibility_v1'
CAPTURE=BASE/'brow_train_target_feasibility_v1'
OUT=BASE/'brow_initial_seed_transfer_v1'
SELF=Path(__file__).resolve()
SEEDS=(100925,107001,107002,107003,107004)
SECOND_SEED=100926
MAX_SECONDS=300
MAX_MIB=2048

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(n,v):(OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate(p):
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    if 'checkpoint' in p:
        assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']

def prepare():
    assert not OUT.exists(),'Preserve evidence'
    prior=read(PRIOR/'protocol.json');validate(prior)
    assert read(PRIOR/'completion.json')['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    old=read(CAPTURE/'protocol.json');checkpoint=old['checkpoint']
    assert digest(checkpoint['path'])==checkpoint['sha256']
    sources={**prior['source_hashes'],SELF.relative_to(ROOT).as_posix():digest(SELF)}
    files=[PRIOR/'protocol.json',PRIOR/'completion.json',PRIOR/'summary.json',
           CAPTURE/'protocol.json',CAPTURE/'train_data.npz',CAPTURE/'train_rolling.npy',
           BASE/'late_lr_pair_v1/config.json']
    OUT.mkdir()
    write('protocol.json',{
        'experiment':'E107','kind':'descriptive seed response and two-window history transfer; original E14 only',
        'checkpoint':checkpoint,'source_hashes':sources,
        'input_hashes':{f.relative_to(ROOT).as_posix():digest(f) for f in files},
        'data':'Same four known E100 trainingclips, fixed windows offsets0 and1. No reserved confirmation.',
        'seeds':SEEDS,'second_window_seed':SECOND_SEED,'new_model_calls':8,'replay_model_calls':2,
        'sampling':'Actual production RK4/50, batch4, FP32, deterministic, no smoothing/blend/limits. First window unconditional allzero mask, second receives first output frames10:30 verbatim as20 known frames. For every first seed, reset second-window RNG to original100926, fixing current noise/audio/GT.',
        'controls':'Seed100925 plus100926 must replay original E100 raw two windows exactly within 1e-5 normalized values before new-seed analysis; otherwise stop.',
        'metrics':'Physical brow5 only, new committed20:30 per window; per-seed mean bias to alignedGT, centered amplitude, jerk and fidelity. Mean-seed bias squared vs across-seed bias variance, both perchain and pooled; n5 descriptive only. Covariance projection from seed-varying first bias onto seed-varying second bias is sensitivity, not closed-loop feedback eigenvalue.',
        'stop':'300sec total, 2048MiB CUDA allocated, at least4GiB free; preserve partial receipts, no retry or batch change. No optimizer, parameter update or promotion.',
        'limits':'Five deterministic seeds×four known clips×two windows, not independent test subjects or generalization; second-window interventions alter the full192D prior history, not just brows. Four E100 chains were previously inspected. No repaired model or perceptual QA.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip','x') as z:z.write(SELF,SELF.relative_to(ROOT).as_posix())
    write('status.json',{'stage':'PREPARED','calls':0})
    print(json.dumps({'stage':'PREPARED','source_count':len(sources),'seeds':SEEDS,'calls':10}),flush=True)

def sample(trainer,opt,bank,window,context,mask):
    condition={'gt':context,'outpainting_mask':mask}
    return trainer.diffusion.sample_with_inpaint(trainer.encoder,(4,34,192),
        model_kwargs={'audio_emb':torch.from_numpy(bank['aud_feat'][:,window]).to(opt.device),
            'length':torch.full((4,),34,dtype=torch.long,device=opt.device),
            'person_id':trainer.one_hot(torch.from_numpy(bank['id'][:,window]),opt.speaker_dim).to(opt.device),
            'add_cond':{'pretrain_aud_feat':torch.from_numpy(bank['pretrain_aud_feat'][:,window]).to(opt.device)},
            'y':condition,'pe_type':opt.PE},inpaint_dict=condition,progress=False,device=opt.device)

def run():
    begin=time.perf_counter();p=read(OUT/'protocol.json');validate(p)
    assert not (OUT/'predictions.npy').exists()
    calls=0;outputs=[]
    def status(stage,**data):
        row={'stage':stage,'seconds':time.perf_counter()-begin,'calls':calls,**data}
        write('status.json',row);print(json.dumps(row),flush=True)
    def cap():
        if time.perf_counter()-begin>MAX_SECONDS:raise TimeoutError('E107 300-sec cap')
        if torch.cuda.max_memory_allocated()/2**20>MAX_MIB:raise RuntimeError('E107 allocated VRAM cap')
    try:
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=4*2**30
        torch.cuda.reset_peak_memory_stats();status('RESTORING')
        bank=dict(np.load(CAPTURE/'train_data.npz',allow_pickle=False))
        old=np.load(CAPTURE/'train_rolling.npy',allow_pickle=False)
        assert old.shape==(4,20,34,192) and bank['target'].shape==old.shape
        opt=r.make_options(read(BASE/'late_lr_pair_v1/config.json'),'low_lr',r.BRANCHES['low_lr'])
        opt.mode='test';trainer=r.p.construct(opt)
        assert not hasattr(trainer,'opt_encoder')
        state=torch.load(p['checkpoint']['path'],map_location='cpu',mmap=True)
        trainer.encoder.load_state_dict(state['encoder'],strict=True);del state
        assert r.nested_hash(trainer.encoder.state_dict())==p['checkpoint']['model_sha256']
        trainer.eval_mode();status('RESTORED')
        with torch.no_grad():
            for n,seed in enumerate(SEEDS):
                cap();r.seed(seed)
                empty=torch.zeros((4,34,192),device=opt.device);unconditional=torch.zeros_like(empty,dtype=torch.bool)
                first=sample(trainer,opt,bank,0,empty,unconditional)
                calls+=1
                assert first.shape==(4,34,192) and torch.isfinite(first).all()
                if n==0:np.testing.assert_allclose(first.cpu().numpy(),old[:,0],atol=1e-5,rtol=0)
                status('FIRST',seed=seed)
                cap();r.seed(SECOND_SEED)
                context=torch.zeros_like(first);context[:,:20]=first[:,10:30]
                known=torch.zeros_like(first,dtype=torch.bool);known[:,:20]=True
                second=sample(trainer,opt,bank,1,context,known)
                calls+=1
                assert second.shape==(4,34,192) and torch.isfinite(second).all()
                assert torch.equal(second[:,:20],first[:,10:30])
                if n==0:np.testing.assert_allclose(second.cpu().numpy(),old[:,1],atol=1e-5,rtol=0)
                outputs.append(torch.stack((first,second),dim=1).cpu().numpy())
                status('SECOND',seed=seed)
        assert calls==10 and r.nested_hash(trainer.encoder.state_dict())==p['checkpoint']['model_sha256']
        data=np.stack(outputs)
        assert data.shape==(5,4,2,34,192)
        np.save(OUT/'predictions.npy',data)
        validate(p);cap()
        write('run.json',{'status':'COMPLETE_PENDING_ANALYSIS','calls':10,'new_model_calls':8,
              'replay_model_calls':2,'parameter_updates':0,'model_unchanged':True,
              'predictions_sha256':digest(OUT/'predictions.npy'),'wall_seconds':time.perf_counter()-begin,
              'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'replay_atol':1e-5})
        status('COMPLETE_PENDING_ANALYSIS')
    except Exception as ex:
        status('STOPPED',error=repr(ex))
        write('failure.json',{'error':repr(ex),'calls':calls})
        raise

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))

def analyze():
    start=time.perf_counter();p=read(OUT/'protocol.json');validate(p)
    report=read(OUT/'run.json')
    assert report['status']=='COMPLETE_PENDING_ANALYSIS'
    assert digest(OUT/'predictions.npy')==report['predictions_sha256']
    pred=np.load(OUT/'predictions.npy',allow_pickle=False)
    old=np.load(CAPTURE/'train_rolling.npy',allow_pickle=False)
    bank=np.load(CAPTURE/'train_data.npz',allow_pickle=False)
    np.testing.assert_allclose(pred[0,:,0],old[:,0],atol=1e-5,rtol=0)
    np.testing.assert_allclose(pred[0,:,1],old[:,1],atol=1e-5,rtol=0)
    np.testing.assert_array_equal(pred[:,:,1,:20],pred[:,:,0,10:30])
    std=bank['face_std'][:5];mean=bank['face_mean'][:5]
    face=pred[...,141:146].astype(np.float64)*std+mean
    truth=bank['target'][:,:2,:,141:146].astype(np.float64)*std+mean
    # [seed,chain,window,frame,channel]
    commit=face[:,:,:,20:30,:];gt=truth[None,:,:,20:30,:]
    errors=commit-gt
    bias=errors.mean(axis=3)
    within=errors-bias[:,:,:,None,:]
    sample_rows=[]
    for si,seed in enumerate(SEEDS):
        for ch in range(4):
            item={'seed':seed,'chain_start':read(CAPTURE/'protocol.json')['chains'][ch]['start']}
            for w in (0,1):
                x=commit[si,ch,w];g=gt[0,ch,w]
                item[f'window_{w}']={'mean_bias_rms':rms(bias[si,ch,w]),
                  'commit_rmse':rms(errors[si,ch,w]),'centered_error_rms':rms(within[si,ch,w]),
                  'within_window_amplitude_ratio':rms(x-x.mean(axis=0))/rms(g-g.mean(axis=0)),
                  'interior_jerk_ratio':rms(np.diff(face[si,ch,w],n=3,axis=0)[23-3:30-3])/rms(np.diff(truth[ch,w],n=3,axis=0)[23-3:30-3])}
            sample_rows.append(item)
    per_chain=[]
    for ch in range(4):
        arr=bias[:,ch]
        central=arr.mean(axis=0)
        deviations=arr-central[None]
        row={'chain_start':read(CAPTURE/'protocol.json')['chains'][ch]['start']}
        for w in (0,1):
            systematic=rms(central[w]);stochastic=rms(deviations[:,w])
            row[f'window_{w}']={'bias_rms_of_seed_mean':systematic,'between_seed_bias_rms':stochastic,
               'systematic_squared_fraction':systematic**2/(systematic**2+stochastic**2),
               'mean_commit_rmse':rms(errors[:,ch,w]),
               'bias_rms_range':[min(rms(q) for q in arr[:,w]),max(rms(q) for q in arr[:,w])]}
        first=deviations[:,0].reshape(-1);second=deviations[:,1].reshape(-1)
        row['seed_perturbation_projection_first_to_second']=float(np.dot(first,second)/np.dot(first,first)) if np.dot(first,first)>1e-20 else None
        row['seed_perturbation_cosine_first_second']=float(np.dot(first,second)/(np.linalg.norm(first)*np.linalg.norm(second))) if np.linalg.norm(first)*np.linalg.norm(second)>1e-20 else None
        per_chain.append(row)
    pooled={}
    for w in (0,1):
        central=bias[:,:,w].mean(axis=0);diff=bias[:,:,w]-central[None]
        systematic=rms(central);stochastic=rms(diff)
        pooled[f'window_{w}']={'bias_rms_of_seed_mean':systematic,'between_seed_bias_rms':stochastic,
          'systematic_squared_fraction':systematic**2/(systematic**2+stochastic**2),
          'commit_rmse':rms(errors[:,:,w]),'centered_error_rms':rms(within[:,:,w])}
    first=(bias[:,:,0]-bias[:,:,0].mean(axis=0)).reshape(-1)
    second=(bias[:,:,1]-bias[:,:,1].mean(axis=0)).reshape(-1)
    pooled['seed_perturbation_projection_first_to_second']=float(np.dot(first,second)/np.dot(first,first))
    pooled['seed_perturbation_cosine_first_second']=float(np.dot(first,second)/(np.linalg.norm(first)*np.linalg.norm(second)))
    summary={'status':'ANALYZED_VERIFIED','seeds':SEEDS,'second_seed':SECOND_SEED,
       'sample_rows':sample_rows,'per_chain':per_chain,'pooled':pooled,
       'new_calls':8,'replay_calls':2,'parameter_updates':0,'analysis_seconds':time.perf_counter()-start,
       'limits':'Five fixed seeds, four known train clips, two windows. Paired second-window output varies due to all192D history, not brow-only. Bias squared fraction is a decomposition across these seeds, not attributable jitter or population variance.'}
    assert np.isfinite(bias).all() and np.isfinite(errors).all()
    validate(p)
    np.savez_compressed(OUT/'bias_arrays.npz',bias=bias,commit=commit,gt=truth,
                        error=errors,seed=np.array(SEEDS))
    write('summary.json',summary)
    write('completion.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','source_count':len(p['source_hashes']),
       'new_model_calls':8,'replay_model_calls':2,'parameter_updates':0,
       'summary_sha256':digest(OUT/'summary.json'),'bias_arrays_sha256':digest(OUT/'bias_arrays.npz')})
    write('status.json',{'stage':'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status':'PASS','pooled':pooled,'per_chain':per_chain},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','analyze'))
    a=parser.parse_args();{'prepare':prepare,'run':run,'analyze':analyze}[a.action]()
