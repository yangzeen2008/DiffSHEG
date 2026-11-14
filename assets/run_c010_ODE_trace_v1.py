"""Observe original RK4/50 inputs and vector fields without changing sampling."""
from pathlib import Path
import argparse,ast,gc,json,os,random,sys,time
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import run_c010_matched_history_diagnostic_v5 as base

OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'
PRIOR=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry4'
CASE='c010_original_RK4_observational_trace'
CAPS={**base.CAPS,'case_ids':[CASE]}


def save(p,data):base.save(p,data)


class TraceObserver:
    """Hooks return None, never replace model inputs/outputs or draw noise."""
    def __init__(self,batch_index,beat):
        self.bi=batch_index;self.beat=beat;self.calls=0
        self.inputs=[];self.fields=[];self.times=[]

    def before(self,module,args,kwargs):
        self.beat('sampling')
        assert len(args)>=1 and 'timesteps' in kwargs
        self.times.append(float(kwargs['timesteps'][0].detach().cpu().item())/1000.)
        if self.calls%4==0:
            self.inputs.append(args[0][self.bi].detach().cpu().numpy().copy())

    def after(self,module,args,kwargs,output):
        self.fields.append(output[self.bi].detach().cpu().numpy().copy())
        self.calls+=1
        assert self.calls<=200


def prepare():
    assert not OUT.exists(),'Never overwrite a frozen run.'
    previous=base.read(PRIOR/'execution_plan_v1.json')
    receipt=base.read(PRIOR/'runtime/supervisor_receipt.json')
    assert receipt['completed'] and receipt['cleanup_verified']
    for b in previous['input_bindings']:assert base.bind(b['path'])==b,b['path']
    new_paths=['assets/run_c010_ODE_trace_v1.py','assets/analyze_c010_ODE_trace_v1.py',
               'assets/verify_c010_ODE_trace_v1.py',
               'assets/analyze_c010_matched_history_diagnostic_v6.py',
               'logs/c010_matched_history_diagnostic_20261022_retry4/runtime/diagnostic_outputs_v1.npz',
               'logs/c010_matched_history_diagnostic_20261022_retry4/next_ODE_trace_design_v1.json',
               'logs/c010_matched_history_diagnostic_20261022_retry4/runtime/worker_report_v1.json',
               'logs/c010_matched_history_diagnostic_20261022_retry4/runtime/paired_noise_evidence_v1.json',
               'logs/c010_matched_history_diagnostic_20261022_retry4/runtime/supervisor_receipt.json',
               'logs/c010_matched_history_diagnostic_20261022_retry4/execution_plan_v1.json']
    bindings=list({b['path']:b for b in previous['input_bindings']+[base.bind(p) for p in new_paths]}.values())
    # Test the actual hook interface, tensor copying and zero intervention on CPU.
    import torch
    class Fixture(torch.nn.Module):
        def forward(self,x,timesteps):return x*.5+timesteps[:,None,None]*.001
    model=Fixture();observer=TraceObserver(0,lambda stage:None)
    pre=model.register_forward_pre_hook(observer.before,with_kwargs=True)
    post=model.register_forward_hook(observer.after,with_kwargs=True)
    x=torch.arange(2*34*192,dtype=torch.float32).reshape(2,34,192)
    for i in range(200):
        t=torch.full((2,),float(1000-i))
        out=model(x,timesteps=t)
        assert torch.equal(out,x*.5+t[:,None,None]*.001)
    pre.remove();post.remove()
    assert observer.calls==200 and len(observer.inputs)==50 and len(observer.fields)==200
    assert np.array_equal(observer.inputs[0],x[0].numpy())
    cfg=base.read(ROOT/base.CONFIG)
    required=('net_dim_pose','audio_dim','audio_latent_dim','style_dim','n_poses','num_layers','latent_dim','no_clip','no_eff','PE','speaker_dim')
    assert all(k in cfg for k in required)
    # This exact, unchanged supervisor already passed actual owned termination/RSS tests.
    accepted=base.read(ROOT/'logs/c010_matched_history_diagnostic_20261022_retry1/CPU_preflight_v1.json')
    stop=base.read(ROOT/'logs/c010_matched_history_stop_probe_20261022/supervisor_receipt.json')
    assert accepted['returncode']==0 and stop['cleanup_verified'] and stop['stop_reason']=='CASE_WALL_DEADLINE'
    OUT.mkdir()
    save(OUT/'CPU_preflight_v1.json',dict(status='ACTUAL_CPU_HOOK_INTERFACE_PASS_NO_MODEL_JOB',
        hook_calls=observer.calls,k1_inputs=len(observer.inputs),field_outputs=len(observer.fields),
        fixture_outputs_unchanged=True,fixture_context='Tiny CPU analytic function only, not E9 or GPU replay.',
        supervisor_source=base.bind('utils/rollout_process_supervisor.py'),
        owned_wall_proof=base.bind('logs/c010_matched_history_stop_probe_20261022/supervisor_receipt.json'),
        previous_acceptance=base.bind('logs/c010_matched_history_diagnostic_20261022_retry1/CPU_preflight_v1.json'),
        E9_field_calls=0,optimizer_updates=0))
    save(OUT/'execution_plan_v1.json',dict(status='FROZEN_ONE_OBSERVATIONAL_TRACE_READY',
        authorization='User explicitly requests actual sampling-stage jitter localization, no additional training.',
        input_bindings=bindings,environment=previous['environment'],device_identity=previous['device_identity'],
        environment_note=previous['environment_report_difference'],groups=base.GROUPS,seeds=base.SEEDS,
        checkpoint_encoder_sha256=base.EXPECTED,solver='rk4',steps=50,expected_field_calls=3200,field_call_cap=3200,
        budget=CAPS,max_trace_bytes=128<<20,trace_stage_indices0=list(range(50)),
        focus_stage_indices0=[0,12,25,37,49],nominal_focus_tau=[1.,.76,.50,.26,.02],
        trace='All50 projected k1 inputs and all200 RK4 field outputs for the selected member, actual model time values; original full batch kept for RNG/replay.',
        replay='All16 original full-batch final outputs must be bitwise equal to frozen archives. Observation does not alter inputs, outputs or random stream.',
        scope='Same four exposed trajectories, first four windows each; original saved own-history conditions only, no GT-history intervention or new source.',
        analysis=['Raw x_tau is a noisy solver state, never a directly playable motion quality claim.',
                  'Anchor known history in x_tau-tau*v_k1 estimates before physical metrics; retain state/field/estimate separately.',
                  'Compare all50 on-trajectory estimates with final output, GT and existing target-linear-path proxies; actual tau differs from old .25/.75 by.01 at focus.',
                  'Reconstruct RK4 updates and temporal third differences in normalized coordinates as algebra checks, not additive attribution of world-space hand jerk.',
                  'Separate seam, generated-only interior, pose and local amplitude. Report all dependent windows without selecting thresholds or a good checkpoint.'],
        new_updates=0,training_authorized=False,default_changed=False,sealed_holdout_read=False,automatic_retries=0))
    print('CPU interface passed; frozen trace ready, no E9 model loaded.')


def execute():
    from utils.rollout_process_supervisor import supervise_worker
    plan=base.read(OUT/'execution_plan_v1.json');started=time.monotonic()
    assert plan['status']=='FROZEN_ONE_OBSERVATIONAL_TRACE_READY'
    for b in plan['input_bindings']:assert base.bind(b['path'])==b,b['path']
    result=supervise_worker([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'worker'],
        OUT/'runtime',{**CAPS,'aggregate_started_monotonic':started},cwd=ROOT)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def worker():
    import psutil
    runtime=OUT/'runtime';plan=base.read(OUT/'execution_plan_v1.json')
    assert os.environ['DIFFSHEG_SUPERVISOR_DIR']==str(runtime.resolve())
    nonce=os.environ['DIFFSHEG_SUPERVISOR_NONCE'];deadline=float(os.environ['DIFFSHEG_SUPERVISOR_AGGREGATE_DEADLINE'])
    torch=None;seq=0;last=-1e30;calls=0
    def beat(stage,force=False):
        nonlocal seq,last
        now=time.monotonic();assert now<deadline and not (runtime/'stop_requested.json').exists()
        assert psutil.Process().memory_info().rss<CAPS['host_rss_bytes'] and calls<=3200
        allocated=int(torch.cuda.memory_allocated()) if torch is not None else 0
        reserved=int(torch.cuda.memory_reserved()) if torch is not None else 0
        assert allocated<=CAPS['cuda_allocated_bytes']
        if now<=last:return
        if force or now-last>.5:
            seq+=1;last=now
            base.atomic(runtime/'heartbeat.json',dict(schema_version=1,nonce=nonce,pid=os.getpid(),seq=seq,
                case_id=CASE,stage=stage,monotonic_seconds=now,cuda_allocated_bytes=allocated,
                cuda_reserved_bytes=reserved,cpu_gradient_storage_bytes=0,optimizer_updates=0))
    try:
        beat('loading',True);os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch as framework
        torch=framework
        from models.transformer import UniDiffuser
        from models.flow_matching import FlowMatching
        from assets.run_e9_solver_comparison import nested_tensor_hash,current_environment,current_device_identity
        assert current_environment(torch)==plan['environment']
        device=torch.device('cuda:0');torch.cuda.set_device(device)
        assert current_device_identity(torch,device)==plan['device_identity']
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.set_default_dtype(torch.float32);torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.cuda.set_per_process_memory_fraction((2<<30)/torch.cuda.get_device_properties(device).total_memory,device)
        for b in plan['input_bindings']:assert base.bind(b['path'])==b,b['path'];beat('input_identity')
        cfg=SimpleNamespace(**base.read(ROOT/base.CONFIG))
        cfg.mode,cfg.is_train,cfg.device='test',False,device
        cfg.resume,cfg.reset_lr,cfg.new_cache,cfg.rebuild_motion_cache=False,False,False,False
        cfg.fm_solver,cfg.fm_sample_steps='rk4',50
        cfg.fm_transition_blend=0;cfg.fm_rotation_speed_limit_deg=0.;cfg.fm_rotation_smoothing_strength=0.
        cfg.visualize_unify_x0_step=0;cfg.mean_pose_path=None
        model=UniDiffuser(opt=cfg,input_feats=cfg.net_dim_pose,audio_dim=cfg.audio_dim,aud_latent_dim=cfg.audio_latent_dim,
            style_dim=cfg.style_dim,num_frames=cfg.n_poses,num_layers=cfg.num_layers,latent_dim=cfg.latent_dim,
            no_clip=cfg.no_clip,no_eff=cfg.no_eff,pe_type=cfg.PE)
        state=torch.load(str(ROOT/base.CHECKPOINT),map_location='cpu',mmap=True)
        assert nested_tensor_hash(state['encoder'],torch)==base.EXPECTED
        model.load_state_dict(state['encoder'],strict=True);del state
        model.requires_grad_(False);model.eval();model.to(device)
        before=nested_tensor_hash(model.state_dict(),torch);assert before==base.EXPECTED
        diffusion=FlowMatching(cfg);replays=[];exports=0
        assert diffusion.transition_blend==diffusion.rotation_speed_limit_deg==diffusion.rotation_smoothing_strength==0
        for group in base.GROUPS:
            si=group['source_index'];bi=group['batch_index'];batch=group['batch_size'];shape=(batch,34,192)
            with np.load(ROOT/group['bank'],allow_pickle=False) as z:
                bank={k:z[k].copy() for k in ('mel','hubert','speaker','aa_mean','aa_std')}
            with np.load(ROOT/group['archive'],allow_pickle=False) as z:archive=z['step_50'][:,:,:4].copy()
            diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
            mel=torch.from_numpy(bank['mel'][:,:4]).to(device);hubert=torch.from_numpy(bank['hubert'][:,:4]).to(device)
            for seed_index,seed_base in enumerate(base.SEEDS):
                for wi in range(4):
                    context=torch.zeros(shape,device=device);mask=torch.zeros(shape,dtype=torch.bool,device=device)
                    if wi:
                        context[:,:20]=torch.from_numpy(archive[seed_index,:,wi-1,10:30]).to(device);mask[:,:20]=True
                    condition=dict(gt=context,outpainting_mask=mask)
                    kwargs=dict(audio_emb=mel[:,wi],length=torch.full((batch,),34,dtype=torch.long,device=device),
                        person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['speaker'][:,wi]).to(device).long().reshape(-1),num_classes=cfg.speaker_dim).float(),
                        add_cond=dict(pretrain_aud_feat=hubert[:,wi]),y=condition,pe_type=cfg.PE)
                    random.seed(seed_base+wi);np.random.seed(seed_base+wi);torch.manual_seed(seed_base+wi);torch.cuda.manual_seed_all(seed_base+wi)
                    rng=torch.cuda.get_rng_state(device).clone()
                    initial=torch.randn(*shape,device=device);prefixnoise=torch.randn_like(context)
                    expected_rng=torch.cuda.get_rng_state(device).clone();torch.cuda.set_rng_state(rng,device)
                    def observe_beat(stage):
                        nonlocal calls
                        calls+=1;beat(stage)
                    observer=TraceObserver(bi,observe_beat)
                    pre=model.register_forward_pre_hook(observer.before,with_kwargs=True)
                    post=model.register_forward_hook(observer.after,with_kwargs=True)
                    sample=diffusion.sample_with_inpaint(model,shape,model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=device)
                    torch.cuda.synchronize(device);pre.remove();post.remove()
                    actual=sample.cpu().numpy();expected=archive[seed_index,:,wi]
                    assert observer.calls==200 and np.array_equal(actual,expected),'Observation altered full-batch replay.'
                    assert torch.equal(torch.cuda.get_rng_state(device),expected_rng)
                    trace=dict(x_k1=np.stack(observer.inputs),v_stages=np.stack(observer.fields).reshape(50,4,34,192),
                        times=np.asarray(observer.times).reshape(50,4),final=actual[bi].copy(),
                        solver_grid=torch.linspace(1.,0.,51,device=device).cpu().numpy(),
                        known_context=context[bi].cpu().numpy(),known_mask=mask[bi].cpu().numpy(),
                        initial_noise=initial[bi].cpu().numpy(),prefix_noise=prefixnoise[bi].cpu().numpy())
                    exports+=sum(a.nbytes for a in trace.values());assert exports<plan['max_trace_bytes']
                    path=runtime/f'trace_s{si}_seed{seed_base}_w{wi}_v1.npz'
                    with path.open('xb') as f:np.savez(f,**trace)
                    row=dict(source_index=si,seed=seed_base,window_index=wi,original_batch_size=batch,
                        batch_bitwise_exact=True,max_abs_error=0.,field_calls=200,trace_binding=base.bind(path),
                        initial_noise_sha256=base.arrhash(initial.cpu().numpy()),prefix_noise_sha256=base.arrhash(prefixnoise.cpu().numpy()))
                    replays.append(row);save(runtime/f'replay_s{si}_seed{seed_base}_w{wi}_v1.json',row)
                    save(runtime/f'progress_{len(replays):02d}_v1.json',dict(completed_windows=len(replays),field_calls=calls))
                    beat('window_saved',True)
                    del observer,trace,sample,actual,initial,prefixnoise
            del mel,hubert,bank,archive
        assert calls==3200 and len(replays)==16
        after=nested_tensor_hash(model.state_dict(),torch);assert before==after==base.EXPECTED
        assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert not any(n.startswith('trainers') for n in sys.modules)
        del model,diffusion;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize(device)
        for b in plan['input_bindings']:assert base.bind(b['path'])==b,b['path'];beat('final_identity')
        save(runtime/'worker_report_v1.json',dict(status='ALL16_TRACED_WINDOWS_BITWISE_REPLAY_COMPLETE',
            replays=replays,field_calls=calls,model_hash_before=before,model_hash_after=after,
            actual_trace_bytes=exports,optimizer_updates=0,training_authorized=False,default_changed=False,input_bindings_unchanged=True))
        beat('finished',True)
        save(runtime/'worker_finish.json',dict(schema_version=1,nonce=nonce,pid=os.getpid(),status='WORKER_COMPLETE_REQUIRES_REVIEW',
            case_ids=[CASE],optimizer_updates=0,training_authorized=False,heartbeat_seq=seq))
    except BaseException as error:
        save(runtime/'failure_v1.json',dict(status='STOP_INCOMPLETE',error_type=type(error).__name__,error=str(error),field_calls=calls,optimizer_updates=0))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','execute','worker'));args=p.parse_args();globals()[args.mode]()
