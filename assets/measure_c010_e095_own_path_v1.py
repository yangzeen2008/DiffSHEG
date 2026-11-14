"""One fixed two-E14 own-path/state-history contrast, no updates or labels.

Reuse saved E9 stages and each E14's RR queries. Generate only the missing
two four-window E14 paths; cross queries never affect integration or history.
"""
import argparse
import ast
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import types

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
PREV=ROOT/'logs/c010_e095_common_state_20261102'
TRACE=ROOT/'logs/c010_E32_state_history_20261026'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
OUT=ROOT/'logs/c010_e095_own_path_20261102'
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(p):return json.loads(Path(p).read_text('utf8'))


def helper():
    spec=importlib.util.spec_from_file_location('fixed_readout',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);assert h.OUT==BASE
    return h


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def prepare():
    assert not OUT.exists(),'One exclusive scope, no automatic retry'
    h=helper();previous=read(PREV/'protocol_v1.json');done=read(PREV/'worker_result_v1.json')
    assert read(PREV/'independent_audit_v1.json')['status']=='PASS' and read(PREV/'owner_result_v1.json')['worker_tree_exited']
    q=read(TRACE/'enabled_protocol_v1.json');raw=q['case']['arrays_binding'];h.check(raw)
    bindings=previous['input_bindings']+[raw]
    for cap in done['captures']:h.check(cap['output']);bindings.append(cap['output'])
    bindings += [h.bind(p) for p in (PREV/'protocol_v1.json',PREV/'worker_result_v1.json',PREV/'final_handoff_v1.json',
        Path(__file__),ROOT/'assets/measure_c010_e095_common_state_v1.py',ROOT/'utils/c010_arm_dual_executor.py',ROOT/'utils/window_stitching.py')]
    bindings=list({b['path']:b for b in bindings}.values())
    for b in bindings:h.check(b)
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_BEFORE_E14_OWN_PATHS',models=previous['models'][1:],input_bindings=bindings,
        trace=previous['trace'],feature=previous['feature'],raw=raw,old_fields=done['captures'],case=previous['case'],
        scope='Original first exposed TRAIN Wayne111/seed1234,4 windows,2 E14 models,RK4/50,full192 paths',
        source_boundary='Single exposed TRAIN source, not previous5 validation sources or independent quality confirmation',
        actual_generation_calls=1600,conditioned_cross_calls=2400,new_model_calls_cap=4000,
        reuse='Each E14 RR full192 fields from previous800 common-E9 queries; cold CR=CC and RC=RR are exact input identities, no cold cross calls',
        noise='Exact saved four initial and four prefix-noise tensors; no new RNG noise',
        history='Own previous[10:30],20 copied frames; full192 including gesture and expression, no GT history or labels',
        corners=dict(RR='E14 on saved E9 free/known state and E9 history (reuse)',CC='E14 on own actual free/known state and own history',
            CR='E14 own free state with E9 known state and E9 history',RC='E14 E9 free state with own known state and own history'),
        contrast='S=CR-RR; H=RC-RR; I=CC-CR-RC+RR; B=CC-RR=S+H+I. Whole input packages, not unique arm/history causal shares.',
        analysis='Raw-field signed DC/AC and anchored predicted-x0 local SO3 energy four-corner contrasts; actual own output frame-jerk energy separately. If this case lacks the earlier validation reversal, say so; do not substitute another case.',
        first_actual_field_gate='First cold CC input equals prior RR; require full192 field byte equality before proceeding',
        CPU_replay_tolerance_absolute=3e-6,CPU_replay_tolerance_relative=3e-5,
        regions=['arms','left_arm','right_arm'],flow_bins=[0,.25,.5,.75,1],
        owner_seconds=720,worker_seconds=660,host_RSS_cap_bytes=4<<30,CUDA_allocated_cap_bytes=3<<30,CUDA_reserved_cap_bytes=4<<30,
        minimum_GPU_free_bytes=6<<30,minimum_host_available_bytes=8<<30,output_bytes_cap=256<<20,
        parameter_updates=0,backward_calls=0,labels_read=0,automatic_retries=0,queued_actions=[]))


def worker():
    import numpy as np
    import psutil
    import torch
    p=read(OUT/'protocol_v1.json');h=helper();began=time.monotonic();calls=0;peak=0;states=[];captures=[]
    try:
        token=read(OUT/'owner_token_v1.json')
        assert token['pid'] in [x.pid for x in psutil.Process().parents()] and psutil.Process(token['pid']).create_time()==token['create_time']
        assert os.environ.get('C010_COMMON_NONCE')==token['nonce']
        for b in p['input_bindings']:h.check(b)
        assert psutil.virtual_memory().available>=p['minimum_host_available_bytes']
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['minimum_GPU_free_bytes']
        torch.cuda.set_per_process_memory_fraction(p['CUDA_reserved_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
        def budget():
            nonlocal peak
            info=psutil.Process().memory_info();peak=max(peak,info.rss,getattr(info,'peak_wset',0))
            assert time.monotonic()-began<p['worker_seconds'] and not (OUT/'STOP').exists()
            assert peak<p['host_RSS_cap_bytes'] and calls<=4000
            assert torch.cuda.max_memory_allocated()<p['CUDA_allocated_cap_bytes'] and torch.cuda.max_memory_reserved()<p['CUDA_reserved_cap_bytes']
        with np.load(p['trace']['path'],allow_pickle=False) as z:
            refstate=z['reference_full_state'];refhistory=z['reference_history'];mask=z['history_mask'];grid=z['solver_grid'];times=z['model_times'][0]
        with np.load(p['raw']['path'],allow_pickle=False) as z:
            raw={k:z[k].copy() for k in z.files if k.startswith(('reference_','noise_'))}
        with np.load(p['feature']['path'],allow_pickle=False) as z:features={k:z[k].copy() for k in z.files}
        assert features['indices'].tolist()==p['case']['window_indices']
        # No-neural CPU reconstruction authenticates this port against the
        # complete saved E9 path, including all192 coordinates and old windows.
        e9_path=next(r['output']['path'] for r in p['old_fields'] if r['model']=='e9')
        with np.load(e9_path,allow_pickle=False) as z:e9field=z['field']
        maximum=0.;checks=0;exact=0
        def equal(a,b):
            nonlocal maximum,checks,exact
            gap=np.abs(a-b);maximum=max(maximum,float(gap.max()));checks+=a.size;exact+=int(np.array_equal(a,b))
            assert np.all(gap<=p['CPU_replay_tolerance_absolute']+p['CPU_replay_tolerance_relative']*np.abs(b))
        for w in range(4):
            r=raw[f'noise_initial_{w}'][0].copy();prefix=refhistory[w];known=mask[w];noise=raw[f'noise_prefix_{w}'][0]
            clamp=lambda value,t:np.where(known,(1.-t)*prefix+t*noise,value)
            for step in range(50):
                t,nxt=float(grid[step]),float(grid[step+1]);dh=nxt-t;mid=t+.5*dh
                r0=clamp(r,t);r1=clamp(r0+.5*dh*e9field[w,step,0],mid)
                r2=clamp(r0+.5*dh*e9field[w,step,1],mid);r3=clamp(r0+dh*e9field[w,step,2],nxt)
                for st,value in enumerate((r0,r1,r2,r3)):
                    equal(value,refstate[w,step,st])
                    assert np.float32((t,mid,mid,nxt)[st])*np.float32(1000)==times[w,step,st]*np.float32(1000)
                r=r0+(dh/6.)*(e9field[w,step,0]+2*e9field[w,step,1]+2*e9field[w,step,2]+e9field[w,step,3])
            equal(np.where(known,prefix,r),raw[f'reference_window_{w}'][0])
            equal(prefix,raw[f'reference_prefix_{w}'][0]);assert np.array_equal(known,raw[f'reference_mask_{w}'][0])
        save('CPU_saved_E9_integrator_replay_v1.json',dict(status='PASS',compared_scalars=checks,exact_arrays=exact,maximum_absolute_difference=maximum,new_model_calls=0))
        del e9field
        h.install_archived_packages()
        from models.transformer import UniDiffuser
        cfg=read(OLD/'config.json');assert cfg['split_pos']==141 and cfg['classifier_free'] is False
        rs=torch.from_numpy(refstate).to('cuda');rh=torch.from_numpy(refhistory).to('cuda');masks=torch.from_numpy(mask).to('cuda')
        noise_initial=[torch.from_numpy(raw[f'noise_initial_{i}']).to('cuda') for i in range(4)]
        noise_prefix=[torch.from_numpy(raw[f'noise_prefix_{i}']).to('cuda') for i in range(4)]
        fg={k:torch.from_numpy(features[k]).to('cuda') for k in ('audio_emb','pretrain_aud_feat','person_id','length')}
        for model_row in p['models']:
            budget();h.check(model_row);opt=types.SimpleNamespace(**cfg);opt.device=torch.device('cuda:0')
            torch.manual_seed(241025)
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
                style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
                no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
            ckpt=torch.load(model_row['path'],map_location='cpu',mmap=True,weights_only=False);model.load_state_dict(ckpt['encoder'],strict=True);del ckpt
            model.requires_grad_(False);model.eval();model.to(opt.device);before=h.model_hash(model);assert before==model_row['state_sha256']
            rr_path=next(r['output']['path'] for r in p['old_fields'] if r['model']==model_row['name'])
            with np.load(rr_path,allow_pickle=False) as z:rr=z['field']
            arr={name:np.empty((4,50,4,34,192),dtype=np.float32) for name in ('own_state','field_CC','field_CR','field_RC')}
            histories=np.empty((4,34,192),dtype=np.float32);windows=np.empty_like(histories)
            context={'kind':None,'window':None,'step':None,'stage':None}
            def count(module,args):
                nonlocal calls
                budget();calls+=1
                with (OUT/'model_calls_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(call=calls,model=model_row['name'],**context))+'\n')
            hook=model.register_forward_pre_hook(count)
            def field(value,history,w,step,stage,t,kind):
                context.update(kind=kind,window=w,step=step,stage=stage)
                kwargs=dict(audio_emb=fg['audio_emb'][w],person_id=fg['person_id'][w],length=fg['length'][w],pe_type=opt.PE,
                    add_cond={'pretrain_aud_feat':fg['pretrain_aud_feat'][w]},y=dict(gt=history,outpainting_mask=masks[w:w+1]))
                scaled=torch.full((1,),t,dtype=torch.float32,device='cuda')*1000.
                versions=[(v,v._version) for v in (value,history,scaled,*[fg[k][w] for k in fg],masks)]
                rng=torch.random.get_rng_state().clone();crng=torch.cuda.get_rng_state().clone()
                with torch.no_grad():out=model(value,timesteps=scaled,**kwargs)
                assert out.shape==(1,34,192) and out.dtype==torch.float32 and torch.isfinite(out).all()
                assert all(v._version==n for v,n in versions) and torch.equal(rng,torch.random.get_rng_state()) and torch.equal(crng,torch.cuda.get_rng_state())
                return out
            ownhistory=torch.zeros((1,34,192),dtype=torch.float32,device='cuda')
            try:
                for w in range(4):
                    histories[w]=ownhistory[0].cpu().numpy();known=masks[w:w+1];r=noise_initial[w].clone()
                    clamp=lambda value,t:torch.where(known,(1.-t)*ownhistory+t*noise_prefix[w],value)
                    for step in range(50):
                        t,nxt=float(grid[step]),float(grid[step+1]);dh=nxt-t;mid=t+.5*dh
                        values=[];ks=[]
                        for st,at in enumerate((t,mid,mid,nxt)):
                            value=clamp(r if st==0 else values[0]+(dh if st==3 else .5*dh)*ks[st-1],at)
                            out=field(value,ownhistory,w,step,st,at,'CC');values.append(value);ks.append(out)
                            arr['own_state'][w,step,st]=value[0].cpu().numpy();arr['field_CC'][w,step,st]=out[0].cpu().numpy()
                            if w==step==st==0:
                                assert torch.equal(value,rs[0,0,0].unsqueeze(0))
                                assert np.array_equal(arr['field_CC'][0,0,0],rr[0,0,0]),'First full192 RR/CC gate failed'
                                save(model_row['name']+'_first_field_gate_v1.json',dict(status='PASS_FULL192_BYTE_EQUAL',scalars=34*192,prior_RR_reused=True))
                            if w==0:
                                arr['field_CR'][w,step,st]=arr['field_CC'][w,step,st];arr['field_RC'][w,step,st]=rr[w,step,st]
                            else:
                                ref=rs[w,step,st].unsqueeze(0)
                                cr=torch.where(known,ref,value);rc=torch.where(known,value,ref)
                                arr['field_CR'][w,step,st]=field(cr,rh[w:w+1],w,step,st,at,'CR')[0].cpu().numpy()
                                arr['field_RC'][w,step,st]=field(rc,ownhistory,w,step,st,at,'RC')[0].cpu().numpy()
                        r=values[0]+(dh/6.)*(ks[0]+2*ks[1]+2*ks[2]+ks[3]);budget()
                    output=torch.where(known,ownhistory,r);assert torch.equal(output[known],ownhistory[known])
                    windows[w]=output[0].cpu().numpy()
                    if w<3:
                        ownhistory=torch.zeros_like(output);ownhistory[:,:20]=output[:,10:30]
                assert h.model_hash(model)==before and all(v.grad is None and not v.requires_grad for v in model.parameters())
            finally:hook.remove()
            destination=OUT/(model_row['name']+'_own_trace_v1.npz')
            with destination.open('xb') as f:np.savez_compressed(f,**arr,own_history=histories,own_windows=windows)
            captures.append(dict(model=model_row['name'],output=h.bind(destination)))
            states.append(dict(model=model_row['name'],state_sha256_before_after=before,frozen=True))
            save(model_row['name']+'_progress_v1.json',dict(completed=True,model_calls=calls));del model,arr,rr,values,ks;gc.collect();torch.cuda.empty_cache()
        assert calls==4000 and len(captures)==2
        for b in p['input_bindings']:h.check(b)
        assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes_cap']
        save('worker_result_v1.json',dict(status='COMPLETE_TWO_E14_ACTUAL_PATH_AND_STATE_HISTORY_CORNERS',model_calls=calls,
            actual_path_calls=1600,cross_calls=2400,models=states,captures=captures,worker_seconds=time.monotonic()-began,
            host_RSS_peak_bytes=peak,GPU_allocated_peak_bytes=torch.cuda.max_memory_allocated(),GPU_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            new_RK4_paths=2,new_RK4_windows=8,labels_read=0,backward_calls=0,parameter_updates=0,new_full_quality_scores=0,queued_actions=[]))
        print(json.dumps(dict(status='COMPLETE',model_calls=calls,seconds=time.monotonic()-began)),flush=True)
    except Exception as exc:
        save('worker_failure_v1.json',dict(status='STOP_NO_AUTO_RETRY',error=repr(exc),actual_model_calls=calls,completed_models=states,
            captures=captures,parameter_updates=0,queued_actions=[]));raise


# Reuse the already executed bounded owner verbatim in this entry's globals;
# no old output path, source file, protocol, or module namespace is mutated.
owner_source=ROOT/'assets/measure_c010_e095_common_state_v1.py'
owner_node=next(n for n in ast.parse(owner_source.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='run')
exec(compile(ast.fix_missing_locations(ast.Module(body=[owner_node],type_ignores=[])),str(owner_source),'exec'),globals())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:worker()
    else:sys.exit(run())
