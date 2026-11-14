# -*- coding: utf-8 -*-
"""E105: bounded E14 expression branch gradient audit at actual FM bridge states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np
import torch
import torch.nn.functional as F

import run_v5_late_lr_pair as r
from utils.prefix_conditioning import anchor_known_prefix, prediction_frame_mask
from utils.temporal_training import expression_temporal_errors
from utils.training_safety import weighted_prediction_mse

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR = BASE/'expression_group_gradients_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'
OUT = BASE/'expression_bridge_gradients_v1'
SELF = Path(__file__).resolve()
OFFSETS=(1,10)
TIMES=(.02,.22,.80)
MODES=('noisy_gt','noisy_generated')
PARAMS=('encoder_exp.joint_embed.weight',
        'encoder_exp.temporal_decoder_blocks.0.sa_block.query.weight',
        'encoder_exp.out.weight')
GROUPS={'raise3':(2,3,4),'down2':(0,1),'other46':tuple(range(5,51))}
REGIONS={'entry':(20,23),'interior':(23,30),'lookahead':(30,34)}
MAX_SECONDS=600
MAX_ALLOCATED_MIB=5500


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate(p):
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():
        assert digest(ROOT/rel)==expected,rel
    if 'checkpoint' in p:
        assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']


def prepare():
    assert not OUT.exists(),'Preserve existing evidence'
    previous=read(PRIOR/'protocol.json');validate(previous)
    assert read(PRIOR/'completion.json')['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    captured=read(CAPTURE/'protocol.json')
    checkpoint=captured['checkpoint']
    assert digest(checkpoint['path'])==checkpoint['sha256']
    assert len(captured['chains'])==4
    sources={**previous['source_hashes'],SELF.relative_to(ROOT).as_posix():digest(SELF)}
    inputs=[PRIOR/x for x in ('protocol.json','completion.json','summary.json')]
    inputs += [CAPTURE/x for x in ('protocol.json','train_data.npz','train_rolling.npy')]
    inputs += [BASE/'late_lr_pair_v1/config.json']
    cache=r.CACHE/'train'
    inputs += [cache/'bvh_rot_cache_len34_stride10/motion_manifest.json',
               cache/'aud_feat_cache/hubert_large_ls960_ft/manifest.json',
               cache/'facial52/json_std.npy']
    OUT.mkdir()
    write('protocol.json',{
        'experiment':'E105','kind':'read-only E14 train-mode bridge and selected parameter gradients',
        'checkpoint':checkpoint,'source_hashes':sources,
        'input_hashes':{x.relative_to(ROOT).as_posix():digest(x) for x in inputs},
        'split':'train, four known E100 chains; no reserved confirmation',
        'selection':'Outcome-independent fixed offsets1 and10 per chain; two batches eachB4, indexes derived from E100 capture. One audio/GT window and preceding raw generated history per chain.',
        'grid':{'offsets':OFFSETS,'times':TIMES,'modes':MODES,'calls':12},
        'pairing':'Same 0.02 Gaussian context noise, x1, train-mode dropout seed, GT future and audio for two history modes at each offset/time. Generated mode replaces entire 192D known history with actual prior rolling frames[10:30]. Both conditional; the actual 20% unconditional training branch is excluded.',
        'bridge':'Actual trainer.forward and actual FlowMatching.training_losses, forcing only the internally sampled continuous time by bounded torch.rand patch. Predicted x0 = xt - t*v. No ODE. Make training prefix via explicit condition, no changing trainer/model source.',
        'terms':'Actual trainer._joint_expression_temporal_loss on anchored predicted x0. Main FM loss uses production weighted_prediction_mse/free14 mask/1000. Huber uses actual semantic weighting then smooth_l1(x0/.1)*.1 and x0_rec_weight/free14 mask. No gesture temporal or hand losses in gradient denominator.',
        'decomposition':'B4*14*51 denominator shared across3/2/46channels and3/7/4endpoint regions. Parameter-gradient comparisons use only3named encoder_exp matrices; never infer full-network optimizer update.',
        'parameters':PARAMS,'groups':GROUPS,'regions':REGIONS,
        'stop':'600sec elapsed or >5500MiB allocated; preserve partial rows/status and stop. No retry, shrink, optimizer, model write or source modification.',
        'limits':'Two preselected positions, one E14 model; generation-history mode is an intervention outside normal train prefix distribution. Selected parameter matrix gradient sizes/cosines do not measure full optimizer priorities, parameter improvement, motion quality, or causality.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip','x') as z:z.write(SELF,SELF.relative_to(ROOT).as_posix())
    write('status.json',{'stage':'PREPARED','completed_cases':0})
    print(json.dumps({'stage':'PREPARED','source_count':len(sources),'cases':12}),flush=True)


def vector(grads,params):
    return torch.cat([(g.detach().float().flatten().cpu() if g is not None else torch.zeros_like(p,dtype=torch.float32,device='cpu').flatten()) for g,p in zip(grads,params)])
def norm(v):return float(v.norm())
def cos(a,b):
    n=a.norm()*b.norm()
    return float((a@b)/n) if n>1e-25 else None


def run():
    began=time.perf_counter();p=read(OUT/'protocol.json');validate(p)
    assert not (OUT/'summary.json').exists()
    rows=[];calls=0;trainer=None
    def progress(stage,**data):
        payload={'stage':stage,'seconds':time.perf_counter()-began,'completed_cases':len(rows),'calls':calls,**data}
        write('status.json',payload)
        print(json.dumps(payload),flush=True)
    def cap():
        if time.perf_counter()-began>MAX_SECONDS:raise TimeoutError('E105 600-second cap')
        if torch.cuda.max_memory_allocated()/2**20>MAX_ALLOCATED_MIB:raise RuntimeError('E105 CUDA allocation cap')
    try:
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        free,total=torch.cuda.mem_get_info()
        assert free>=6*2**30,('Insufficient free VRAM',free)
        torch.cuda.reset_peak_memory_stats()
        progress('RESTORING',free_mib=free/2**20)
        bank=dict(np.load(CAPTURE/'train_data.npz',allow_pickle=False))
        raw=np.load(CAPTURE/'train_rolling.npy',allow_pickle=False)
        assert raw.shape==bank['target'].shape==(4,20,34,192)
        assert np.array_equal(raw[:,1:,:20],raw[:,:-1,10:30])
        cfg=read(BASE/'late_lr_pair_v1/config.json')
        opt=r.make_options(cfg,'low_lr',r.BRANCHES['low_lr'])
        opt.mode='test';opt.gradient_diagnostics_every=0
        dataset=r.p.BeatDataset(opt,'train',build_cache=False)
        assert len(dataset)==38468
        trainer=r.p.construct(opt)
        state=torch.load(p['checkpoint']['path'],map_location='cpu',mmap=True)
        trainer.encoder.load_state_dict(state['encoder'],strict=True)
        del state
        assert not hasattr(trainer,'opt_encoder')
        assert r.nested_hash(trainer.encoder.state_dict())==p['checkpoint']['model_sha256']
        trainer.face_std=torch.from_numpy(bank['face_std']).to(opt.device)
        assert torch.equal(trainer.face_std,torch.as_tensor(dataset.std_facial,device=opt.device))
        model=trainer.encoder;model.train();initial_hash=r.nested_hash(model.state_dict())
        named=dict(model.named_parameters());assert all(n in named for n in PARAMS)
        params=tuple(named[n] for n in PARAMS)
        buffers={name:v.detach().clone() for name,v in model.named_buffers()}
        trainer.epoch=14
        progress('RESTORED',parameters=PARAMS)
        import models.flow_matching as fm
        original_rand=torch.rand
        for offset in OFFSETS:
            samples=torch.utils.data.default_collate([dataset[c['start']+offset] for c in read(CAPTURE/'protocol.json')['chains']])
            for bankkey,samplekey in [('aud_feat','aud_feat'),('pretrain_aud_feat','pretrain_aud_feat'),('id','id')]:
                assert np.array_equal(bank[bankkey][:,offset],samples[samplekey].numpy()),bankkey
            assert np.array_equal(bank['target'][:,offset],torch.cat((samples['pose_axis_angle'],samples['facial']),-1).numpy())
            trainer.in_sem=samples['sem'].to(opt.device)
            gt=torch.from_numpy(bank['target'][:,offset]).to(opt.device)
            audio=torch.from_numpy(bank['aud_feat'][:,offset]).to(opt.device)
            hubert=torch.from_numpy(bank['pretrain_aud_feat'][:,offset]).to(opt.device)
            ids=torch.from_numpy(bank['id'][:,offset]).to(opt.device)
            previous=torch.from_numpy(raw[:,offset-1,10:30]).to(opt.device)
            assert torch.equal(previous,torch.from_numpy(raw[:,offset,:20]).to(opt.device))
            noise_cpu=torch.randn((4,20,192),generator=torch.Generator().manual_seed(105925+offset))*0.02
            noise=noise_cpu.to(opt.device)
            mask=torch.zeros_like(gt,dtype=torch.bool);mask[:,:20]=True
            data=[audio,gt,trainer.one_hot(ids,opt.speaker_dim).to(opt.device)]
            add_cond={'pretrain_aud_feat':hubert}
            for ti,t in enumerate(TIMES):
                for mode in MODES:
                    cap()
                    with torch.no_grad():
                        for name,v in model.named_buffers():v.copy_(buffers[name])
                    torch.manual_seed(1050000+offset*10+ti)
                    base=gt[:,:20] if mode=='noisy_gt' else previous
                    context=torch.zeros_like(gt);context[:,:20]=base+noise
                    condition={'gt':context,'outpainting_mask':mask}
                    expected_t=torch.full((4,),t,device=opt.device)
                    def forced_rand(*shape,**kwargs):
                        assert shape==(4,) and kwargs.get('device')==opt.device
                        return expected_t
                    with patch.object(fm.torch,'rand',side_effect=forced_rand):
                        trainer.forward(data,add_cond=add_cond,inpaint_dict=condition)
                    calls+=1
                    assert torch.equal(trainer.fm_training_times,expected_t)
                    assert torch.equal(trainer.real_x0[:,:20],context[:,:20])
                    assert torch.equal(trainer.real_x0[:,20:],gt[:,20:])
                    mask_free=prediction_frame_mask(trainer.src_mask,trainer.fm_prefix_condition,free_only=True)
                    assert torch.equal(mask_free[:,:20],torch.zeros_like(mask_free[:,:20]))
                    assert torch.equal(mask_free[:,20:],torch.ones_like(mask_free[:,20:]))
                    main=1000*trainer._masked_batch_mean(weighted_prediction_mse(
                        trainer.fake_noise,trainer.real_noise,141,opt.expr_weight,False),mask_free)
                    semantic_weight=trainer.in_sem.unsqueeze(2)+1
                    reconstruction=F.smooth_l1_loss(trainer.real_x0*semantic_weight/.1,
                                                     trainer.fake_x0*semantic_weight/.1,reduction='none')*.1
                    huber=opt.x0_rec_weight*trainer._masked_batch_mean(reconstruction.mean(-1),mask_free)
                    anchored=anchor_known_prefix(trainer.fake_x0,trainer.real_x0,trainer.fm_prefix_condition)
                    trainer.final_loss=trainer.fake_x0.new_zeros(())
                    trainer._joint_expression_temporal_loss(anchored,{})
                    actual_terms={n:getattr(trainer,'loss_expression_'+n) for n in ('vel','acc','jerk')}
                    actual_total=trainer.final_loss
                    errors=expression_temporal_errors(anchored,trainer.real_x0,141,trainer.face_std)
                    # Production computes .mean(dim=-1); this expansion exposes channels.
                    a,b=anchored[...,141:]*torch.as_tensor(trainer.face_std,device=opt.device),trainer.real_x0[...,141:]*torch.as_tensor(trainer.face_std,device=opt.device)
                    details={};components={};parts={}
                    for order,(termname,weight,error) in enumerate(zip(('vel','acc','jerk'),(1000,500,100),errors),1):
                        a,b=a[:,1:]-a[:,:-1],b[:,1:]-b[:,:-1]
                        expanded=(a-b).square()
                        torch.testing.assert_close(expanded.mean(-1),error,rtol=1e-5,atol=1e-7)
                        term_parts=[]
                        for group,channels in GROUPS.items():
                            for region,(lo,hi) in REGIONS.items():
                                value=weight*expanded[:,lo-order:hi-order,list(channels)].sum()/(4*14*51)
                                key=f'{termname}/{group}/{region}'
                                details[key]=float(value.detach());term_parts.append(value)
                                parts[key]=value
                        torch.testing.assert_close(sum(term_parts),actual_terms[termname],rtol=1e-5,atol=1e-5)
                    for group in GROUPS:
                        components[group]=sum(v for k,v in parts.items() if '/'+group+'/' in k)
                    torch.testing.assert_close(sum(components.values()),actual_total,rtol=1e-5,atol=1e-5)
                    selected={'main':main,'huber':huber,'raise3':components['raise3'],
                              'down2':components['down2'],'other46':components['other46'],
                              'raise3_entry':sum(v for k,v in parts.items() if '/raise3/entry' in k),
                              'raise3_interior':sum(v for k,v in parts.items() if '/raise3/interior' in k),
                              'raise3_lookahead':sum(v for k,v in parts.items() if '/raise3/lookahead' in k)}
                    vectors={}
                    for label,value in selected.items():
                        gradients=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
                        vectors[label]=vector(gradients,params)
                    torch.testing.assert_close(vectors['raise3_entry']+vectors['raise3_interior']+vectors['raise3_lookahead'],vectors['raise3'],rtol=1e-4,atol=2e-5)
                    row={'offset':offset,'fm_time':t,'mode':mode,'weights':{'main':float(main.detach()),'huber':float(huber.detach()),
                              'expression':float(actual_total.detach()),**{g:float(v.detach()) for g,v in components.items()}},
                         'parts':details,'raise3_entry_share':sum(v for k,v in details.items() if '/raise3/entry' in k)/float(components['raise3'].detach()),
                         'parameter_gradients':{name:{'norm':norm(v),'relative_to_main':norm(v)/norm(vectors['main']) if norm(vectors['main']) else None,
                                  'cosine_to_main':cos(v,vectors['main']),'cosine_to_huber':cos(v,vectors['huber'])} for name,v in vectors.items()},
                         'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
                    assert np.isfinite(list(row['weights'].values())).all()
                    rows.append(row);write('cases.json',rows)
                    del vectors,selected,parts,details,components,expanded,a,b,errors,actual_terms,actual_total,anchored,reconstruction,huber,main
                    trainer.fake_x0=None;trainer.fake_noise=None;trainer.real_noise=None
                    with torch.no_grad():
                        for name,v in model.named_buffers():v.copy_(buffers[name])
                    cap();progress('RUNNING',offset=offset,time=t,mode=mode)
        assert calls==12 and len(rows)==12
        assert r.nested_hash(model.state_dict())==initial_hash
        validate(p)
        write('summary.json',{'status':'COMPLETE_NUMERICS_VERIFIED','rows':rows,'calls':calls,
             'wall_seconds':time.perf_counter()-began,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
             'checkpoint_model_hash_before_after':initial_hash,'model_loads':1,'parameter_updates':0,'optimizer_constructed':False,
             'exclusions':'Only selected expression matrices; main/Huber/expression grads, not full formal loss/optimizer.'})
        write('completion.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','calls':calls,'parameter_updates':0,
              'model_unchanged':True,'source_count':len(p['source_hashes']),'summary_sha256':digest(OUT/'summary.json')})
        progress('COMPLETE_VERIFIED_DESCRIPTIVE')
    except Exception as ex:
        progress('STOPPED',error=repr(ex))
        write('failure.json',{'error':repr(ex),'completed_cases':len(rows),'calls':calls})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    a=parser.parse_args();prepare() if a.action=='prepare' else run()
