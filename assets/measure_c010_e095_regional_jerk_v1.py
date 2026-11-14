"""Bounded regional readout of existing E095 endpoints, no model updates.

Same archived GT bridges and fixed draws, only the first four old windows per
development source. Captures predictions for independent physical readback.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
REC=ROOT/'logs/c010_e095_input_recovery_20261024'
OUT=ROOT/'logs/c010_e095_regional_jerk_20261102'
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def binding(p):
    h=hashlib.sha256();n=0
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b);n+=len(b)
    return dict(path=str(Path(p)),bytes=n,sha256=h.hexdigest())


def check(b):
    actual=binding(b['path'])
    assert actual['bytes']==b['bytes'] and actual['sha256']==b['sha256'],b['path']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def legacy():
    spec=importlib.util.spec_from_file_location('e095_existing_readout',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.OUT==BASE
    return module


def prepare():
    assert not OUT.exists(),'Exclusive new regional measurement, never overwrite or auto retry'
    old=read(BASE/'protocol_v1.json')
    assert old['development_indices']==[b+i for b in (0,1000,2000,3000,4000) for i in range(20)]
    positions=[20*s+w for s in range(5) for w in range(4)]
    selected=[old['development_indices'][i] for i in positions]
    needed=[REC/'generation_features_v1.npz',REC/'loss_labels_v1.npz',OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip']
    bound=[]
    for path in needed:
        found=[b for b in old['input_bindings'] if Path(b['path']).resolve()==path.resolve()]
        assert len(found)==1
        check(found[0]);bound.append(found[0])
    source_bindings=[]
    for name,sha in old['archived_source_sha256'].items():
        p=BASE/'archived_sources'/name;b=binding(p);assert b['sha256']==sha;source_bindings.append(b)
    trainer=binding(BASE/'archived_loss_source.py')
    assert trainer['sha256']==read(OLD/'protocol.json')['source_hashes']['trainers/ddpm_beat_trainer.py']
    source_bindings.append(trainer)
    own=[binding(Path(__file__)),binding(ROOT/'assets/measure_c010_e095_fixed_risk_v1.py'),
         binding(BASE/'protocol_v1.json'),binding(BASE/'fixed_risk_rows_v1.json')]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_BEFORE_REGIONAL_MODEL_READOUT',
        question='Does full-gesture reconstruction improvement hide arm regression, or do arm reconstruction error and self dynamics move differently?',
        input_bindings=bound+source_bindings+own,models=old['models'],positions=positions,selected_indices=selected,
        source_window_count=4,source_count=5,source_order='Original E095 axes 0..4; exposed development support',
        flow_times=old['flow_times'],seeds=old['seeds'],prefix_strata=old['prefix_strata'],prefix_weights=old['prefix_weights'],
        fixed_draw_formula='seed+cache_index*101+10000000; same separate noise/context draws as prior risk',
        batch_size=16,model_calls_max=192,single_window_predictions=1920,
        primary_regions=['arms','left_arm','right_arm'],other_regions=['gesture','fingers','torso_neck'],
        primary_readouts=['paired_error_energy','prediction_self_energy','target_self_energy','cross_alignment'],
        same_support='Original anchored prefix, future derivative mask and temporal frame weights; equal joint vector energy per region',
        original_weighted_readout='Reconstruct only original gesture jerk scalar as identity fingerprint; do not rerun nine-term risk',
        original_match_absolute=1e-4,original_match_relative=2e-5,
        risk_resolution_absolute=old['risk_direction_absolute_resolution'],risk_resolution_relative=old['risk_direction_relative_resolution'],
        time_units='No dt division in original training derivatives; energy units rad^2 per frame^6, not final-rollout physical RMS',
        capture='Normalized predicted/target gesture141, exact temporal weights and identities; all outputs before interpretation',
        worker_seconds=480,owner_seconds=540,host_RSS_cap_bytes=4<<30,
        CUDA_allocated_cap_bytes=3<<30,CUDA_reserved_cap_bytes=4<<30,
        minimum_GPU_free_bytes=6<<30,minimum_host_available_bytes=8<<30,output_bytes_cap=256<<20,
        no_RK4=True,no_backward=True,no_optimizer=True,parameter_updates=0,no_default_change=True,
        payload_boundary='Reuse old dev100 archives; arrays are decompressed as whole members, then select20; no train bank or new dataset source',
        historical_missing_input_bytes_certified=False,not_independent_confirmation=True,automatic_retries=0,queued_actions=[]))


def worker():
    import numpy as np
    import psutil
    import torch
    began=time.monotonic();p=read(OUT/'protocol_v1.json')
    calls=0;rows=[];captures=[];states=[];rss_peak=0;max_match=0.
    try:
        token=read(OUT/'owner_token_v1.json')
        assert token['pid'] in [a.pid for a in psutil.Process().parents()]
        assert psutil.Process(token['pid']).create_time()==token['create_time']
        assert os.environ.get('C010_REGIONAL_NONCE')==token['nonce']
        for b in p['input_bindings']:check(b)
        assert psutil.virtual_memory().available>=p['minimum_host_available_bytes']
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['minimum_GPU_free_bytes']
        torch.cuda.set_per_process_memory_fraction(p['CUDA_reserved_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        l=legacy();l.install_archived_packages()
        from models.transformer import UniDiffuser
        from utils.prefix_conditioning import normalize_prefix_condition,anchor_known_prefix,future_derivative_mask,known_frame_mask
        from utils.temporal_training import gesture_joint_names,temporal_joint_weights,temporal_frame_weights
        Loss,unused=l.loss_class();fm,draws=l.fixed_fm_function()
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        def budget():
            nonlocal rss_peak
            info=psutil.Process().memory_info();rss_peak=max(rss_peak,info.rss,getattr(info,'peak_wset',0))
            assert time.monotonic()-began<p['worker_seconds'] and not (OUT/'STOP').exists()
            assert rss_peak<p['host_RSS_cap_bytes']
            assert torch.cuda.max_memory_allocated()<=p['CUDA_allocated_cap_bytes'] and torch.cuda.max_memory_reserved()<=p['CUDA_reserved_cap_bytes']
            assert calls<=p['model_calls_max']
        cfg=read(OLD/'config.json');assert cfg['classifier_free'] is False and cfg['rot_6d'] is False and cfg['split_pos']==141
        take=p['positions'];indices=p['selected_indices'];n=len(take)
        with np.load(REC/'generation_features_v1.npz',allow_pickle=False) as z:
            assert z['indices'].tolist()==read(BASE/'protocol_v1.json')['development_indices']
            features={k:z[k][take].copy() for k in ('aud_feat','pretrain_aud_feat','id')}
        with np.load(REC/'loss_labels_v1.npz',allow_pickle=False) as z:
            target=z['target'][take].copy();mean=z['aa_mean'].copy();std=z['aa_std'].copy()
        # Original exported aud_feat is Mel; pretrain_aud_feat is HuBERT.
        assert target.shape==(20,34,192) and mean.shape==std.shape==(141,)
        old_rows=read(BASE/'fixed_risk_rows_v1.json')['records']
        old_index={(r['model'],r['cache_index'],r['stratum'],r['seed'],r['flow_time']):r['losses']['loss_jerk_rec'] for r in old_rows if r['split']=='development'}
        names=gesture_joint_names(cfg['beat_cache_name'],47)
        left=[names.index('L'+s) for s in ('Shoulder','Arm','Arm1','Hand')]
        right=[names.index('R'+s) for s in ('Shoulder','Arm','Arm1','Hand')]
        arms=left+right;torso=[names.index(x) for x in ('Spine','Neck','Neck1')]
        fingers=[i for i in range(47) if i not in arms+torso]
        assert len(fingers)==36 and sorted(arms+torso+fingers)==list(range(47))
        groups=dict(gesture=list(range(47)),arms=arms,left_arm=left,right_arm=right,fingers=fingers,torso_neck=torso)
        jw=temporal_joint_weights(cfg['beat_cache_name'],47,arm_weight=cfg['temporal_arm_weight'],forearm_weight=cfg['temporal_forearm_weight'],device='cpu',dtype=torch.float32)
        save('region_definition_v1.json',dict(joint_names=list(names),groups=groups,original_joint_weights=jw.tolist(),mean=mean.tolist(),std=std.tolist()))
        for model_row in p['models']:
            budget();check(model_row)
            opt=types.SimpleNamespace(**cfg);opt.device=torch.device('cuda:0')
            torch.manual_seed(241025)
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
                aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
                num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
            ckpt=torch.load(model_row['path'],map_location='cpu',mmap=True,weights_only=False)
            model.load_state_dict(ckpt['encoder'],strict=True);del ckpt
            model.requires_grad_(False);model.eval();model.to(opt.device)
            before=l.model_hash(model);assert before==model_row['state_sha256']
            def counted(module,args):
                nonlocal calls
                budget();calls+=1
                with (OUT/'model_calls_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(call=calls,model=model_row['name']))+'\n')
            hook=model.register_forward_pre_hook(counted)
            try:
                for stratum_index,stratum in enumerate(p['prefix_strata']):
                    for seed in p['seeds']:
                        noises=[];contexts=[]
                        for index in indices:
                            generator=torch.Generator().manual_seed(seed+index*101+10000000)
                            noises.append(torch.randn(34,192,generator=generator))
                            contexts.append(torch.randn(34,192,generator=generator)*.02)
                        noise=torch.stack(noises);context=torch.stack(contexts)
                        for tau in p['flow_times']:
                            for start in range(0,n,16):
                                budget();stop=min(start+16,n);batch=stop-start
                                x=torch.from_numpy(target[start:stop]).to(opt.device)
                                gt=torch.zeros_like(x);mask=torch.zeros_like(x,dtype=torch.bool)
                                if stratum_index:
                                    gt[:,:20]=x[:,:20]+context[start:stop,:20].to(opt.device);mask[:,:20]=True
                                condition=normalize_prefix_condition(x,dict(gt=gt,outpainting_mask=mask))
                                kwargs=dict(audio_emb=torch.from_numpy(features['aud_feat'][start:stop]).to(opt.device),
                                    person_id=torch.nn.functional.one_hot(torch.from_numpy(features['id'][start:stop]).to(opt.device).long().reshape(-1),num_classes=30).float(),
                                    length=torch.full((batch,),34,dtype=torch.long,device=opt.device),pe_type=opt.PE,
                                    add_cond={'pretrain_aud_feat':torch.from_numpy(features['pretrain_aud_feat'][start:stop]).to(opt.device)},y=condition)
                                draws.noise=noise[start:stop].to(opt.device);draws.tau=tau;draws.noise_draws=draws.time_draws=0
                                rng=torch.random.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
                                with torch.no_grad():output=fm(types.SimpleNamespace(prefix_condition=True),model,x,None,kwargs)
                                assert draws.noise_draws==draws.time_draws==1
                                assert torch.equal(rng,torch.random.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
                                pred=output['pred_x0'].detach().cpu();truth=output['target_x0'].detach().cpu()
                                cc={k:v.detach().cpu() for k,v in condition.items()}
                                assert torch.isfinite(pred).all() and torch.isfinite(truth).all()
                                obj=Loss();obj.opt=opt;obj.real_x0=truth;obj.fm_prefix_condition=cc
                                obj.axis_angle_mean=torch.from_numpy(mean);obj.axis_angle_std=torch.from_numpy(std)
                                anchored=anchor_known_prefix(pred,truth,cc)
                                jp=obj._gesture_angular_kinematics(anchored)[2]
                                jt=obj._gesture_angular_kinematics(truth)[2]
                                valid=future_derivative_mask(torch.ones(batch,34),cc,order=3)
                                fw=temporal_frame_weights(31,free_tail_frames=cfg['temporal_free_tail_frames'],free_tail_weight=cfg['temporal_free_tail_weight'],
                                    boundary_prefix_frames=cfg['temporal_boundary_prefix_frames'],boundary_radius=cfg['temporal_boundary_radius'],boundary_weight=cfg['temporal_boundary_weight'],
                                    derivative_order=3,device='cpu',dtype=torch.float32)
                                weights=valid*torch.where(known_frame_mask(cc).any(dim=1,keepdim=True),fw[None],torch.ones_like(fw)[None])
                                assert (weights.sum(dim=1)>0).all()
                                norm=weights/weights.sum(dim=1,keepdim=True)
                                errors=(jp-jt).square().sum(dim=-1)
                                predicted=jp.square().sum(dim=-1);reference=jt.square().sum(dim=-1);cross=(jp*jt).sum(dim=-1)
                                original=cfg['jerk_loss_weight']*((errors/3*jw[None,None]).sum(dim=-1)/jw.sum()*norm).sum(dim=1)
                                for bi in range(batch):
                                    index=indices[start+bi];identity=dict(model=model_row['name'],cache_index=index,source_axis=(start+bi)//4,window_axis=(start+bi)%4,stratum=stratum,seed=seed,flow_time=tau)
                                    expected=old_index[model_row['name'],index,stratum,seed,tau]
                                    difference=abs(float(original[bi])-expected);max_match=max(max_match,difference)
                                    assert difference<=p['original_match_absolute']+p['original_match_relative']*abs(expected),'Original jerk scalar fingerprint mismatch'
                                    for region,ids in groups.items():
                                        average=lambda value:float((value[bi,:,ids].mean(dim=-1)*norm[bi]).sum())
                                        regional_weighted=((errors[bi,:,ids]/3*jw[ids]).sum(dim=-1)/jw[ids].sum()*norm[bi]).sum()*cfg['jerk_loss_weight']
                                        rows.append(dict(**identity,region=region,paired_error_energy=average(errors),prediction_self_energy=average(predicted),
                                            target_self_energy=average(reference),cross_alignment=average(cross),original_weighted_regional_loss=float(regional_weighted),
                                            contribution_to_original_loss=float(regional_weighted*jw[ids].sum()/jw.sum()),original_full_jerk_loss=float(original[bi])))
                                destination=OUT/f'capture_{len(captures):03d}_v1.npz'
                                with destination.open('xb') as f:np.savez_compressed(f,predicted_gesture=anchored[:,:,:141].numpy(),target_gesture=truth[:,:,:141].numpy(),frame_weights=weights.numpy(),indices=np.asarray(indices[start:stop],dtype=np.int64))
                                captures.append(dict(model=model_row['name'],stratum=stratum,seed=seed,flow_time=tau,output=binding(destination)))
                                del output,x,kwargs,condition,pred,truth,cc,anchored,jp,jt
            finally:hook.remove()
            assert l.model_hash(model)==before and all(p.grad is None and not p.requires_grad for p in model.parameters())
            states.append(dict(model=model_row['name'],state_sha256_before_after=before,frozen=True))
            del model;gc.collect();torch.cuda.empty_cache()
            save(model_row['name']+'_progress_v1.json',dict(completed=True,model_calls=calls,scalar_rows=len(rows),capture_count=len(captures)))
        assert calls==192 and len(rows)==11520 and len(captures)==192
        assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes_cap']
        for b in p['input_bindings']:check(b)
        save('regional_rows_v1.json',dict(status='ALL1920_PREDICTIONS_CAPTURED_REGIONAL_READOUT_COMPLETE',records=rows))
        save('worker_result_v1.json',dict(status='REGIONAL_ZERO_UPDATE_READOUT_COMPLETE',model_calls=calls,predictions=1920,rows=len(rows),captures=captures,
            models=states,old_scalar_fingerprint_max_difference=max_match,worker_seconds=time.monotonic()-began,
            host_RSS_peak_bytes=rss_peak,GPU_allocated_peak_bytes=torch.cuda.max_memory_allocated(),GPU_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            new_model_outputs='single GT-bridge reconstructions only; no sampler/RK4',new_labels='old dev100 archives reused; selected20 windows',
            optimizer_updates=0,backward_calls=0,RK4_calls=0,new_full_quality_scores=0,queued_actions=[]))
        print(json.dumps(dict(status='REGIONAL_READOUT_COMPLETE',model_calls=calls,scalar_rows=len(rows),seconds=time.monotonic()-began)),flush=True)
    except Exception as exc:
        save('worker_failure_v1.json',dict(status='STOP_NO_AUTO_RETRY',error=repr(exc),actual_model_calls=calls,completed_scalar_rows=len(rows),captures=captures,parameter_updates=0,queued_actions=[]));raise


def run():
    import psutil
    prepare();p=read(OUT/'protocol_v1.json');started=time.monotonic();nonce=os.urandom(24).hex()
    save('owner_token_v1.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=nonce))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',C010_REGIONAL_NONCE=nonce)
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        reason=None;peak=0;seen={}
        while child.poll() is None:
            try:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                for proc in tree:seen[proc.pid]=proc.create_time()
                total=sum(proc.memory_info().rss for proc in tree if proc.is_running());peak=max(peak,total)
                if time.monotonic()-started>p['owner_seconds'] or total>p['host_RSS_cap_bytes'] or (OUT/'STOP').exists():
                    reason='OWNER_WALL_RSS_OR_STOP'
                    for proc in reversed(tree):
                        try:proc.kill()
                        except psutil.Error:pass
                    break
            except psutil.NoSuchProcess:pass
            time.sleep(.2)
        child.wait(timeout=20)
    remaining=[]
    for pid,created in seen.items():
        try:
            if psutil.Process(pid).create_time()==created:remaining.append(pid)
        except psutil.NoSuchProcess:pass
    ok=child.returncode==0 and reason is None and not remaining
    save('owner_result_v1.json',dict(status='COMPLETE_REGIONAL_ZERO_UPDATE' if ok else 'STOP_NO_AUTO_RETRY',exit_code=child.returncode,
        stop_reason=reason,worker_tree_exited=not remaining,remaining_pids=remaining,observed_processes=seen,
        wall_seconds=time.monotonic()-started,host_tree_RSS_peak_bytes=peak,parameter_updates=0,queued_actions=[]))
    print(json.dumps(read(OUT/'owner_result_v1.json')),flush=True)
    return 0 if ok else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:worker()
    else:sys.exit(run())
