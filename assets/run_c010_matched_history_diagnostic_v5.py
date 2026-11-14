"""One owned, bounded E9 inference diagnostic; no trainer or optimizer path."""
from pathlib import Path
import argparse
import ast
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry4'
CASE='c010_matched_history_readonly'
SEEDS=(144123,244123)
TAUS=(.25,.5,.75)
EXPECTED='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
CHECKPOINT='checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CONFIG='bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json'
GROUPS=(dict(source_index=3,batch_index=3,batch_size=4,bank='bvh_output/official_diffsheg/paired_diagnostic_v1/inputs.npz',
             archive='bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/normalized_outputs.npz'),
        dict(source_index=5,batch_index=1,batch_size=2,bank='bvh_output/official_diffsheg/shared_speaker_replication_v1/inputs.npz',
             archive='bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/normalized_outputs.npz'))
CAPS=dict(wall_time_seconds=900.,case_wall_time_seconds=900.,host_rss_bytes=8<<30,
          cuda_allocated_bytes=2<<30,cpu_gradient_storage_bytes=1,case_ids=[CASE],
          startup_grace_seconds=60.,heartbeat_timeout_seconds=90.,poll_seconds=.2,
          terminate_grace_seconds=2.,kill_wait_seconds=2.)


def read(p):return json.loads(Path(p).read_text('utf-8'))


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def bind(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p))


def save(p,data):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def atomic(p,data):
    temp=Path(p).with_suffix('.tmp')
    save(temp,data);os.replace(temp,p)


def arrhash(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def prepare():
    import numpy as np
    assert not OUT.exists(),'Never overwrite or automatically retry an existing run.'
    loc=read(ROOT/'logs/c010_reported_motion_localization_20261022/result_v1.json')
    old={b['path']:b for b in loc['input_bindings']}
    source_paths=['models/transformer.py','models/flow_matching.py','utils/prefix_conditioning.py',
                  'utils/rotation_temporal.py','utils/rollout_process_supervisor.py',
                  'assets/run_e9_solver_comparison.py',
                  'assets/run_c010_matched_history_diagnostic_v5.py',
                  'assets/analyze_c010_matched_history_diagnostic_v5.py']
    # Bind every Python dependency used by the two production model modules.
    source_paths += [p.relative_to(ROOT).as_posix() for folder in ('models','datasets','utils')
                     for p in (ROOT/folder).glob('*.py')]
    source_paths=list(dict.fromkeys(p for p in source_paths if (ROOT/p).exists()))
    paths=source_paths+[CHECKPOINT,CONFIG,
        'logs/e172_batch4_quality_first_20261011/execution_protocol_v1.json',
        'logs/e167_solver_comparison_quality_first_v2_20261011/execution_protocol_v2.json',
        'logs/c010_training_rollout_gap_20261022/delivery_verification_v1.json',
        'logs/c010_reported_motion_localization_20261022/result_v1.json',
        'logs/c010_reported_motion_localization_20261022/localized_arrays_v1.npz',
        'logs/c010_E9_Lawrence6_two_anchor_20261021/anchor_E1/render_plan_v1.json',
        'logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E1/render_plan_v1.json',
        'article/thesis_draft.md','article/experiment_results.md',
        'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json']
    paths += ['logs/c010_matched_history_environment_probe_20261022/observed_environment_v1.json','logs/c010_matched_history_environment_probe_20261022/supervisor_receipt.json']
    paths += [g[k] for g in GROUPS for k in ('bank','archive')]
    bindings=[bind(p) for p in dict.fromkeys(paths)]
    for b in bindings:
        if b['path'] in old:assert b==old[b['path']],b['path']
    ck=next(b for b in bindings if b['path']==CHECKPOINT)
    assert ck['bytes']==1878148394 and ck['sha256']=='7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
    # CPU fixture checks the precise intervention and replay scheduling, not model quality.
    a=np.arange(4*34*192,dtype=np.float32).reshape(4,34,192)
    truth=-a
    original=a[:,:20].copy();changed=original.copy();changed[3]=truth[3,:20]
    assert np.array_equal(changed[:3],original[:3]) and np.array_equal(changed[3],truth[3,:20])
    for seed in SEEDS:
        for wi in (1,2,3):
            left=np.random.default_rng(seed+wi).normal(size=(4,34,192))
            right=np.random.default_rng(seed+wi).normal(size=(4,34,192))
            assert np.array_equal(left,right)
    OUT.mkdir()
    accepted=read(ROOT/'logs/c010_matched_history_diagnostic_20261022_retry1/CPU_preflight_v1.json')
    assert accepted['returncode']==0
    accepted_plan=read(ROOT/'logs/c010_matched_history_diagnostic_20261022_retry1/execution_plan_v1.json')
    supervisor_binding=next(b for b in accepted_plan['input_bindings'] if b['path']=='utils/rollout_process_supervisor.py')
    assert bind('utils/rollout_process_supervisor.py')==supervisor_binding
    stop=read(ROOT/'logs/c010_matched_history_stop_probe_20261022/supervisor_receipt.json')
    assert stop['stop_reason']=='CASE_WALL_DEADLINE' and stop['cleanup_verified']
    assert stop['remaining_running_pids']==[] and stop['remaining_zombie_pids']==[]
    save(OUT/'CPU_preflight_v1.json',dict(status='EXACT_UNCHANGED_SUPERVISOR_PRIOR_FOUR_CHECK_PASS_AND_NEW_OWNED_WALL_STOP_PASS',
        prior_acceptance=bind('logs/c010_matched_history_diagnostic_20261022_retry1/CPU_preflight_v1.json'),
        supervisor_source=supervisor_binding,
        fresh_wall_stop=bind('logs/c010_matched_history_stop_probe_20261022/supervisor_receipt.json'),
        retained_intermittent_test_failure=bind('logs/c010_matched_history_diagnostic_20261022_retry2/CPU_preflight_v1.json'),
        limitation='A repeat of the short hang-tree unittest stopped fail-closed with generic ValueError; direct same-budget owned wall probe subsequently observed deadline stop and empty tree. Failed fixture retained, no changed supervisor or widened budget.',
        paired_noise_fixture=True,only_selected_batch_member_changed=True,model_calls=0,training_updates=0))
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    from assets.run_e9_solver_comparison import current_environment,current_device_identity
    environment=current_environment(torch)
    oldp=read(ROOT/'logs/e172_batch4_quality_first_20261011/execution_protocol_v1.json')
    assert environment==oldp['target_preflight']['environment'],'Environment drift; no new model job.'
    assert torch.cuda.is_available() and __import__('psutil').virtual_memory().available>10<<30
    probe_root=ROOT/'logs/c010_matched_history_environment_probe_20261022'
    observed=read(probe_root/'observed_environment_v1.json')['after']
    assert read(probe_root/'supervisor_receipt.json')['completed'] is True
    assert {k:v for k,v in observed.items() if k!='platform'}=={k:v for k,v in environment.items() if k!='platform'}
    host_environment=environment
    environment=observed
    identity=current_device_identity(torch,torch.device('cuda:0'))
    assert identity==oldp['target_preflight']['device_identity'],'GPU target changed.'
    save(OUT/'execution_plan_v1.json',dict(status='FROZEN_READY_FOR_ONE_ZERO_UPDATE_DIAGNOSTIC',
        previous_CPU_attempt='logs/c010_matched_history_diagnostic_20261022/CPU_preflight_v1.json: import path failure, no model loaded or sampled',
        authorization='User: 按你的思路推进; bounded fixed-noise history diagnostic, no additional training.',
        input_bindings=bindings,environment=environment,host_environment=host_environment,device_identity=identity,device='cuda:0',
        environment_report_difference='Owned Windows child reports26100, host/original protocol26220. All Python/Torch/CUDA/cuDNN/NumPy fields match. New job binds exact observed child environment and requires full bitwise replay before intervention.',
        previous_owned_attempt='retry1 stopped at environment comparison; retry3 stopped on aud_latent_dim launcher attribute before model construction. Both field_calls0 and no checkpoint load. Old attempts preserved.',
        deterministic_flags=oldp['target_preflight']['deterministic_flags'],checkpoint_encoder_sha256=EXPECTED,
        groups=GROUPS,seeds=SEEDS,flow_times=TAUS,solver='rk4',steps=50,
        postprocessing=dict(release_blend=0,angular_limit=0,smoothing=0),
        intervention='Original batch shape retained. Only selected member history changes: all192 pose+face channels use corresponding GT20. Other batch members remain frozen nuisance context; their outputs are not analyzed.',
        paired_rng='seed_base+window_index, reset before each production sample; compare exact initial noise and prefix noise tensors and post-sampler RNG states.',
        replay_gate='All16 raw batch-window outputs (four tracks times four windows), bitwise entire original batch, before any GT-history model intervention.',
        single_pass='After replay acceptance: x_tau on target/noise linear path; known channels use the supplied history and same prefix noise. Three times .25/.5/.75, anchor known prefix in x0 estimate. Not an ODE-state estimate or an independent quality gate.',
        scope='Four exposed motion tracks, same speaker,60 committed frames. GT condition is an oracle diagnostic; no GT frames in release material. First-window proxies separate. No recursive feedback from GT-history intervention.',
        expected_field_calls=5684,field_call_cap=5700,expected_ODE_windows=28,
        budget=CAPS,max_output_array_bytes=32<<20,automatic_retries=0,budget_extension=False,
        new_updates=0,training_authorized=False,default_changed=False,sealed_holdout_read=False,
        CPU_preflight_binding=bind(OUT/'CPU_preflight_v1.json')))
    print('Prepared one bounded diagnostic. No model loaded or sampled.')


def execute():
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from utils.rollout_process_supervisor import supervise_worker
    plan=read(OUT/'execution_plan_v1.json')
    assert plan['status']=='FROZEN_READY_FOR_ONE_ZERO_UPDATE_DIAGNOSTIC'
    started=time.monotonic()
    for b in plan['input_bindings']:assert bind(b['path'])==b,b['path']
    receipt=supervise_worker([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'worker'],
        OUT/'runtime',{**plan['budget'],'aggregate_started_monotonic':started},cwd=ROOT)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


def worker():
    import numpy as np
    import psutil
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    runtime=OUT/'runtime';plan=read(OUT/'execution_plan_v1.json')
    assert os.environ['DIFFSHEG_SUPERVISOR_DIR']==str(runtime.resolve())
    nonce=os.environ['DIFFSHEG_SUPERVISOR_NONCE']
    deadline=float(os.environ['DIFFSHEG_SUPERVISOR_AGGREGATE_DEADLINE'])
    seq,calls,last=0,0,-1e30
    torch=None;model=None

    def beat(stage,force=False):
        nonlocal seq,last
        now=time.monotonic()
        assert now<deadline and not (runtime/'stop_requested.json').exists(),'Deadline/owned stop'
        assert psutil.Process().memory_info().rss<plan['budget']['host_rss_bytes']
        allocated=int(torch.cuda.memory_allocated()) if torch is not None else 0
        reserved=int(torch.cuda.memory_reserved()) if torch is not None else 0
        assert allocated<=plan['budget']['cuda_allocated_bytes']
        assert calls<=plan['field_call_cap']
        if now<=last:return  # Coarse Windows monotonic clock: never emit duplicate timestamps.
        if force or now-last>.5:
            seq+=1;last=now
            atomic(runtime/'heartbeat.json',dict(schema_version=1,nonce=nonce,pid=os.getpid(),seq=seq,
                case_id=CASE,stage=stage,monotonic_seconds=now,cuda_allocated_bytes=allocated,
                cuda_reserved_bytes=reserved,cpu_gradient_storage_bytes=0,optimizer_updates=0))

    try:
        beat('loading',True)
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch as framework
        torch=framework
        from assets.run_e9_solver_comparison import nested_tensor_hash,current_environment,current_device_identity
        from models.transformer import UniDiffuser
        from models.flow_matching import FlowMatching
        assert current_environment(torch)==plan['environment']
        device=torch.device('cuda:0');torch.cuda.set_device(device)
        assert current_device_identity(torch,device)==plan['device_identity']
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.set_default_dtype(torch.float32)
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.cuda.set_per_process_memory_fraction((2<<30)/torch.cuda.get_device_properties(device).total_memory,device)
        for b in plan['input_bindings']:
            assert bind(b['path'])==b,b['path'];beat('input_identity')
        cfg=SimpleNamespace(**read(ROOT/CONFIG))
        cfg.mode,cfg.is_train,cfg.device='test',False,device
        cfg.resume,cfg.reset_lr,cfg.new_cache,cfg.rebuild_motion_cache=False,False,False,False
        cfg.fm_solver,cfg.fm_sample_steps='rk4',50
        cfg.fm_transition_blend=0;cfg.fm_rotation_speed_limit_deg=0.;cfg.fm_rotation_smoothing_strength=0.
        cfg.visualize_unify_x0_step=0;cfg.mean_pose_path=None
        model=UniDiffuser(opt=cfg,input_feats=cfg.net_dim_pose,audio_dim=cfg.audio_dim,
            aud_latent_dim=cfg.audio_latent_dim,style_dim=cfg.style_dim,num_frames=cfg.n_poses,
            num_layers=cfg.num_layers,latent_dim=cfg.latent_dim,no_clip=cfg.no_clip,no_eff=cfg.no_eff,pe_type=cfg.PE)
        state=torch.load(str(ROOT/CHECKPOINT),map_location='cpu',mmap=True)
        assert nested_tensor_hash(state['encoder'],torch)==EXPECTED
        model.load_state_dict(state['encoder'],strict=True);del state
        model.requires_grad_(False);model.eval();model.to(device)
        before=nested_tensor_hash(model.state_dict(),torch);assert before==EXPECTED
        diffusion=FlowMatching(cfg)
        assert diffusion.transition_blend==diffusion.rotation_speed_limit_deg==diffusion.rotation_smoothing_strength==0
        def hook(module,args):
            nonlocal calls
            calls+=1;beat('sampling')
        handle=model.register_forward_pre_hook(hook)
        archive_data={};banks={};outarrays={};replay=[];noise_records=[]
        for group in GROUPS:
            si=group['source_index']
            with np.load(ROOT/group['bank'],allow_pickle=False) as z:
                banks[si]={k:z[k][:,:4].copy() if k in ('mel','hubert','speaker','target') else z[k].copy()
                           for k in ('mel','hubert','speaker','target','aa_mean','aa_std')}
            with np.load(ROOT/group['archive'],allow_pickle=False) as z:archive_data[si]=z['step_50'][:,:,:4].copy()

        def prepared(group,wi,prefix):
            bank=banks[group['source_index']];batch=group['batch_size'];shape=(batch,34,192)
            context=torch.zeros(shape,device=device);mask=torch.zeros(shape,dtype=torch.bool,device=device)
            if prefix is not None:
                context[:,:20]=torch.from_numpy(prefix).to(device);mask[:,:20]=True
            condition=dict(gt=context,outpainting_mask=mask)
            kwargs=dict(audio_emb=torch.from_numpy(bank['mel'][:,wi]).to(device),
                length=torch.full((batch,),34,dtype=torch.long,device=device),
                person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['speaker'][:,wi]).to(device).long().reshape(-1),num_classes=cfg.speaker_dim).float(),
                add_cond=dict(pretrain_aud_feat=torch.from_numpy(bank['hubert'][:,wi]).to(device)),y=condition,pe_type=cfg.PE)
            return shape,condition,kwargs

        def seed(value):
            random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)

        def production(group,base,wi,prefix,kind):
            shape,condition,kwargs=prepared(group,wi,prefix)
            seed(base+wi)
            rng=torch.cuda.get_rng_state(device).clone()
            initial=torch.randn(*shape,device=device);prefixnoise=torch.randn_like(condition['gt'])
            expected_rng=torch.cuda.get_rng_state(device).clone()
            initial_np=initial.cpu().numpy();prefix_np=prefixnoise.cpu().numpy()
            torch.cuda.set_rng_state(rng,device)
            start=calls
            sample=diffusion.sample_with_inpaint(model,shape,model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=device)
            torch.cuda.synchronize(device)
            assert calls-start==200 and torch.equal(torch.cuda.get_rng_state(device),expected_rng)
            assert torch.equal(sample[condition['outpainting_mask']],condition['gt'][condition['outpainting_mask']])
            row=dict(source_index=group['source_index'],seed=base,window_index=wi,condition=kind,
                initial_noise_sha256=arrhash(initial_np),prefix_noise_sha256=arrhash(prefix_np),
                rng_after_sha256=arrhash(expected_rng.cpu().numpy()),field_calls=200)
            noise_records.append(row)
            return sample.cpu().numpy().copy(),(initial,prefixnoise),condition,kwargs

        def proxies(group,base,wi,prefix,noises,condition,kwargs,kind):
            target=torch.from_numpy(banks[group['source_index']]['target'][:,wi]).to(device)
            mask=condition['outpainting_mask'];x0=torch.where(mask,condition['gt'],target)
            epsilon=torch.where(mask,noises[1],noises[0])
            for tau in TAUS:
                xt=(1.-tau)*x0+tau*epsilon
                v=model(xt,timesteps=torch.full((group['batch_size'],),tau*1000.,device=device),**kwargs)
                estimate=torch.where(mask,condition['gt'],xt-tau*v)
                key=f's{group["source_index"]}_seed{base}_w{wi}_{kind}_tau{int(tau*100):02d}'
                outarrays[key]=estimate[group['batch_index']].cpu().numpy().copy()

        # All replay gates finish before any oracle-history intervention or proxy calls.
        for group in GROUPS:
            si=group['source_index'];diffusion.set_axis_angle_stats(banks[si]['aa_mean'],banks[si]['aa_std'],141)
            for seed_index,base in enumerate(SEEDS):
                for wi in range(4):
                    prefix=None if wi==0 else archive_data[si][seed_index,:,wi-1,10:30]
                    sample,_,_,_=production(group,base,wi,prefix,'raw_replay')
                    expected=archive_data[si][seed_index,:,wi]
                    exact=np.array_equal(sample,expected)
                    replay.append(dict(source_index=si,seed=base,window_index=wi,
                        batch_bitwise_exact=exact,max_abs_error=float(np.max(np.abs(sample-expected)))))
                    assert exact,'Archived full-batch replay failed; no intervention permitted.'
                    outarrays[f's{si}_seed{base}_w{wi}_raw']=sample[group['batch_index']].copy()
                    beat('replay',True)
        save(runtime/'replay_gate_v1.json',dict(status='ALL16_ORIGINAL_BATCH_WINDOWS_BITWISE_EXACT',rows=replay,field_calls=calls))
        assert calls==3200
        for group in GROUPS:
            si=group['source_index'];diffusion.set_axis_angle_stats(banks[si]['aa_mean'],banks[si]['aa_std'],141)
            for seed_index,base in enumerate(SEEDS):
                for wi in range(4):
                    prefix=None if wi==0 else archive_data[si][seed_index,:,wi-1,10:30]
                    shape,condition,kwargs=prepared(group,wi,prefix)
                    seed(base+wi)
                    noises=(torch.randn(*shape,device=device),torch.randn_like(condition['gt']))
                    proxies(group,base,wi,prefix,noises,condition,kwargs,'raw')
                    if wi==0:continue
                    changed=prefix.copy();changed[group['batch_index']]=banks[si]['target'][group['batch_index'],wi,:20]
                    assert all(np.array_equal(changed[i],prefix[i]) for i in range(group['batch_size']) if i!=group['batch_index'])
                    sample,pairednoise,newcondition,newkwargs=production(group,base,wi,changed,'GT_history')
                    assert torch.equal(noises[0],pairednoise[0]) and torch.equal(noises[1],pairednoise[1])
                    rawnoise=next(r for r in noise_records if (r['source_index'],r['seed'],r['window_index'],r['condition'])==(si,base,wi,'raw_replay'))
                    assert all(rawnoise[k]==noise_records[-1][k] for k in ('initial_noise_sha256','prefix_noise_sha256','rng_after_sha256'))
                    outarrays[f's{si}_seed{base}_w{wi}_GT_history']=sample[group['batch_index']].copy()
                    proxies(group,base,wi,changed,pairednoise,newcondition,newkwargs,'GT_history')
                    assert sum(a.nbytes for a in outarrays.values())<plan['max_output_array_bytes']
                    with (runtime/f'pair_s{si}_seed{base}_w{wi}_v1.npz').open('xb') as f:
                        np.savez(f,**{k:a for k,a in outarrays.items() if k.startswith(f's{si}_seed{base}_w{wi}_')})
                    beat('paired_diagnostic',True)
        assert calls==plan['expected_field_calls']
        handle.remove()
        after=nested_tensor_hash(model.state_dict(),torch);assert before==after==EXPECTED
        assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert not any(n.startswith('trainers') for n in sys.modules)
        with (runtime/'diagnostic_outputs_v1.npz').open('xb') as f:np.savez(f,**outarrays)
        save(runtime/'paired_noise_evidence_v1.json',dict(rows=noise_records,all12_pairs_identical_noise=True))
        del model,diffusion;model=None;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize(device)
        for b in plan['input_bindings']:
            assert bind(b['path'])==b,b['path'];beat('final_identity')
        save(runtime/'worker_report_v1.json',dict(status='ZERO_UPDATE_MATCHED_DIAGNOSTIC_COMPLETE_REQUIRES_REVIEW',
            replay_windows=16,paired_interventions=12,field_calls=calls,model_hash_before=before,model_hash_after=after,
            optimizer_updates=0,training_authorized=False,default_changed=False,outputs_binding=bind(runtime/'diagnostic_outputs_v1.npz'),
            input_bindings_unchanged=True,all12_pairs_identical_noise=True,precision='float32',source_only_no_trainer=True))
        beat('finished',True)
        save(runtime/'worker_finish.json',dict(schema_version=1,nonce=nonce,pid=os.getpid(),
            status='WORKER_COMPLETE_REQUIRES_REVIEW',case_ids=[CASE],optimizer_updates=0,
            training_authorized=False,heartbeat_seq=seq))
    except BaseException as error:
        save(runtime/'failure_v1.json',dict(status='STOP_INCOMPLETE',type=type(error).__name__,error=str(error),
            field_calls=calls,optimizer_updates=0,automatic_retries=0,budget_extension=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','execute','worker'))
    args=parser.parse_args();globals()[args.mode]()
