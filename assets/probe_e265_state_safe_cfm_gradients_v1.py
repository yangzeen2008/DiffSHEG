# -*- coding: utf-8 -*-
"""Real full joint CFM gradient pair, zero updates, native owned GPU workers."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e265_state_safe_cfm_gradient_pair_20261013';OUT=ROOT/NS
SOURCE='assets/probe_e265_state_safe_cfm_gradients_v1.py'
PLAN='logs/e263_training_inference_contract_20261013_r2/next_real_gradient_review_design_v1.json'
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER


def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']


def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) if OUT.exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())


def prepare():
    import subprocess
    common.framework_free();require(not OUT.exists(),'Fresh bounded namespace')
    plan=json.loads((ROOT/PLAN).read_bytes())
    require(not plan['training_authorized'] and plan['fixed_seed']==263123,'Fixed diagnostic plan')
    for row in plan['sources']:
        require(snapshot(row['path'])['binding']==row,'Unchanged production source')
    old=json.loads((ROOT/'logs/e250_cold_sampling_cost_20261013/protocol_v1.json').read_bytes())
    materials=[]
    for role,b in [('config',next(x['binding'] for x in old['materials'] if x['role']=='config')),
                   ('checkpoint',plan['checkpoint_expected_historical_binding']),('bank',plan['original_train_bank']),('supplement',plan['supplement'])]:
        row=snapshot(b['path']);require(row['binding']==b,'Actual material full raw SHA revalidated')
        materials.append(dict(role=role,**row))
    files=set(common.HELPERS)|{SOURCE,'assets/probe_e250_cold_sampling_cost_v2.py'}
    for folder in ('models','datasets','utils','trainers'):
        files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Bounded source closure')
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    preflight=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(preflight.returncode==0,'Physical GPU inventory')
    gpu=[x.strip() for x in preflight.stdout.decode('utf8').strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Original GPU with8GiB free')
    protected=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e263_training_inference_contract_20261013_r2').iterdir()) if x.is_file()]
    protected+=[snapshot('article/thesis_draft.md'),snapshot(PLAN)]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_REAL_JOINT_CFM_GRADIENT_PAIR',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['cold','known20'],seed=263123,batch_shape=[4,34,192],window_index=0,
        cases_per_fresh_worker=1,passes=['eager','nonreentrant_recompute'],model_mode='train',
        whole_model_checkpoint=True,preserve_rng_state=True,checkpoint_early_stop=False,
        prefix_context_noise_std=.02,original_mix_probability=.2,diagnostic_extreme_masks=True,
        full_loss='Original DDPMTrainer_beat.forward + backward_G; all active joint loss terms and actual sem',
        trainer_constructor_bypassed='Use original class __new__; initialize only attributes read by full forward/backward_G; no wandb or optimizer construction',
        gradient_atol=1e-6,gradient_rtol=1e-5,these_tolerances_are_numerical_not_quality=True,
        owner_seconds=600,worker_seconds=180,watchdog_seconds=200,host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,
        export_bytes=32<<20,reserve_bytes=1<<20,gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,
        precision='float32',BN_policy='Public torch.func.functional_call with separate cloned starting buffers only during actual recomputation; main buffers identical to eager; restore all original buffers after each diagnostic pass',
        actual_expected_joint_forward_calls=3,optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,
        RK4_graph_gradient_gate_completion='0/2 unchanged',quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,
        timing_scope='Synchronized real trainer.forward + backward_G + functional autograd.grad; excludes loading, hashes, CPU export and comparisons',
        preflight_GPU=preflight.stdout.decode('utf8')))
    print(json.dumps(dict(status='PREPARED_E264_REAL_CFM_PAIR',sources=len(sources),materials=len(materials))))


def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['cold','known20'] and p['optimizer_updates']==0,'Exact bounded diagnostic')


def run():
    import subprocess
    common.framework_free();p=load('protocol_v1.json');check(p)
    require(not (OUT/'run_consumed_v1.json').exists(),'One execution, no automatic retry')
    qpc,jobs,closer,support=common.helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_sec=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_sec,wall_seconds=p['owner_seconds'])
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
    results=[];errors=[];job=None;active=None;construction_error=None;last=first['tick'];peak=0;started=time.monotonic();cleanup=None
    def budget():
        nonlocal last,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now);require(last<=tick<descriptor['owner_deadline_tick'],'Parent QPC deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if job is not None:
            members=job.members();require(len(members)<=3,'Bounded owned process count');rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss);require(rss<=p['host_rss_bytes'],'Owned tree RSS cap')
        require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Export reserve')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:construction_error=e;raise
        for case in p['order']:
            budget();start=clock.sample()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
            command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',case]
            with (OUT/f'{case}_stdout.txt').open('xb') as stdout,(OUT/f'{case}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{case}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),case=case,descriptor=descriptor,case_start_sample=start,
                    case_deadline_tick=min(descriptor['owner_deadline_tick'],start['tick']+p['worker_seconds']*start['frequency_hz']),command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<start['tick']+p['watchdog_seconds']*now['frequency_hz'],'Worker watchdog');time.sleep(.1)
                require(active.returncode==0,'Real gradient worker succeeded')
                signal=support.wait_original_process_signal(active,time.monotonic()+2)
                close=closer.close_original_popen_handle(active);active=None
                require(close['physical_handle_closed'] and close['primary_failure'] is None,'Original process handle physically closed')
                result=load(f'worker_{case}_result.json');require(result['status']=='PASS_REAL_FULL_CFM_GRADIENT_PAIR' and result['case']==case,'Complete real pair result')
                require(result['state_hash_before']==result['state_hash_after']==ENCODER and result['optimizer_updates']==0,'Restored full original encoder')
                result.update(parent_popen_close=close,parent_process_signal_wait=signal);results.append(result)
        budget()
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if construction_error is not None:
            try:job=jobs.recover_failed_job(construction_error)
            except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=stage,type=type(e).__name__,message=str(e))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:
        errors.append(dict(type='CleanupIncomplete',message='Owned Job empty and physically closed required'))
    for row in p['sources']+p['protected']:
        try:verify(row)
        except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    status='PASS_TWO_CASE_REAL_FULL_CFM_GRADIENT_REVIEW' if not errors and len(results)==2 else 'FAIL_REAL_FULL_CFM_GRADIENT_REVIEW'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=0,training_authorized=False,
        complete_RK4_graph_gradient_gates='0/2 unchanged',CFM_one_forward_diagnostic_cases=len(results),quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(case):
    p=load('protocol_v1.json');check(p);request=load(f'request_{case}.json')
    require(case in p['order'] and os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'],'Original direct worker identity')
    require(sys.argv==request['command'][6:] and snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Exact worker args/protocol')
    qpc,unused,unused,unused=common.helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now);require(last<=tick<request['case_deadline_tick'],'Worker original QPC deadline');last=tick
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['cuda_allocated_bytes'],'CUDA allocator cap')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as actual_torch
    torch=actual_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Bound actual GPU runtime')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(p['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    source_rows={x['binding']['path']:x for x in p['sources']};leaves={};executed=[]
    for package in ('models','datasets','utils','trainers'):
        require(package not in sys.modules,'Fresh project namespace');module=types.ModuleType(package);module.__path__=[];module.__package__=package;module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in source_rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(source_rows[path],budget);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__)
            verify(source_rows[path],budget);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            require(name in leaves and target is None,'Only byte-bound real project leaves: '+name)
            source=leaves[name];return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    model_module=importlib.import_module('models.transformer');trainer_module=importlib.import_module('trainers.ddpm_beat_trainer')
    flow_module=importlib.import_module('models.flow_matching');prefix_module=importlib.import_module('utils.prefix_conditioning')
    from torch.utils import checkpoint as cp
    from assets import probe_development_sampling_source_cost_v7 as hasher
    material={x['role']:x['binding']['path'] for x in p['materials']}
    config=json.loads((ROOT/material['config']).read_bytes());opt=types.SimpleNamespace(**config)
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.visualize_unify_x0_step=0
    opt.batch_size=4;opt.gradient_diagnostics_every=0
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hasher.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Actual full E9 encoder content')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(True);model.to(opt.device).train()
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==ENCODER,'Actual model full state')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['supplement'],allow_pickle=False) as z:extra={k:z[k].copy() for k in z.files}
    target=torch.from_numpy(arrays['target'][:,0].copy()).to(opt.device);mel=torch.from_numpy(arrays['mel'][:,0].copy()).to(opt.device)
    hubert=torch.from_numpy(arrays['hubert'][:,0].copy()).to(opt.device);sem=torch.from_numpy(extra['sem'][:,0].copy()).to(opt.device)
    speaker=torch.from_numpy(arrays['speaker'][:,0,0].copy()).to(opt.device).long();pid=torch.nn.functional.one_hot(speaker,num_classes=30).float()
    require(target.shape==(4,34,192) and sem.shape==(4,34) and bool((sem>0).all()),'Actual complete motion and semantic inputs')
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    condition=prefix_module.make_training_prefix_condition(target,prefix_frames=20,unconditional_probability=1. if case=='cold' else 0.,context_noise_std=.02)
    context=condition['gt'].detach().clone().requires_grad_(True);condition=dict(gt=context,outpainting_mask=condition['outpainting_mask'])
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();buffers={n:v.detach().clone() for n,v in model.named_buffers()}
    parameters=list(model.named_parameters());calls=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[];saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
    def observer(name):
        def observed(module,args):
            budget();require(module.training and torch.is_grad_enabled(),'Real train-mode differentiable call');calls[name]+=1
            require(calls[name]<=3,'Bounded actual module calls')
        return observed
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(module.register_forward_pre_hook(observer(name)))
    class Recompute(torch.nn.Module):
        def __init__(self,real):super().__init__();self.real=real
        def generate_src_mask(self,*args):return self.real.generate_src_mask(*args)
        def forward(self,*args,**kwargs):
            # Real network and the same parameter objects in both passes.
            # Only replay gets isolated starting buffers; public functional_call
            # restores module tensor bindings when its context exits.
            starting_buffers={n:v.detach().clone() for n,v in self.real.named_buffers()}
            actual_parameters=dict(self.real.named_parameters())
            replaying=False
            @contextlib.contextmanager
            def replay_context():
                nonlocal replaying
                require(not replaying,'No nested replay context')
                replaying=True
                try:yield
                finally:replaying=False
            def actual_field(*inputs,**conditions):
                if replaying:
                    return torch.func.functional_call(self.real,(actual_parameters,starting_buffers),inputs,conditions,strict=True)
                return self.real(*inputs,**conditions)
            return cp.checkpoint(actual_field,*args,use_reentrant=False,preserve_rng_state=True,
                context_fn=lambda:(contextlib.nullcontext(),replay_context()),**kwargs)
    records=[];eager=None;comparisons=[]
    for mode in p['passes']:
        budget();torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
        with torch.no_grad():
            for name,value in model.named_buffers():value.copy_(buffers[name])
        encoder=model if mode=='eager' else Recompute(model)
        trainer=trainer_module.DDPMTrainer_beat.__new__(trainer_module.DDPMTrainer_beat)
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,9;trainer.encoder=encoder;trainer.diffusion=flow_module.FlowMatching(opt)
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none');trainer.axis_angle_mean=torch.from_numpy(arrays['aa_mean']).float()
        trainer.axis_angle_std=torch.from_numpy(arrays['aa_std']).float();trainer.face_std=arrays['face_std'];trainer.in_sem=sem
        require(not hasattr(trainer,'opt_encoder'),'No optimizer object created')
        trainer.diffusion.set_axis_angle_stats(arrays['aa_mean'],arrays['aa_std'],141)
        prior=dict(calls);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample()
        with cp.set_checkpoint_early_stop(False):
            trainer.forward((mel,target,pid),add_cond=dict(pretrain_aud_feat=hubert),inpaint_dict=condition)
            losses=trainer.backward_G();require(bool(torch.isfinite(trainer.final_loss)),'Finite original complete objective')
            expected_terms={'loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec','loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec'}
            require(set(trainer.loss_terms)==expected_terms,'All original joint loss terms, including actual semantic x0')
            grads=torch.autograd.grad(trainer.final_loss,[v for n,v in parameters]+[context],allow_unused=True)
        torch.cuda.synchronize();end=clock.sample();budget()
        require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Production mode flags restored')
        require(all(v.grad is None for n,v in parameters),'Functional gradients; no .grad accumulation')
        values=[None if g is None else g.detach().cpu().numpy().copy() for g in grads]
        require(all(g is None or np.isfinite(g).all() for g in values),'Every actual network/input gradient finite')
        prediction=trainer.fake_noise.detach().cpu().numpy().copy();times=trainer.fm_training_times.cpu().numpy().copy();flow_target=trainer.real_noise.detach().cpu().numpy().copy()
        post={n:v.detach().clone() for n,v in model.named_buffers()};bn=[]
        for n in post:
            if not torch.equal(post[n],buffers[n]):
                bn.append(dict(name=n,max_abs_change=float((post[n]-buffers[n]).abs().max()),counter_increment=int((post[n]-buffers[n]).item()) if n.endswith('num_batches_tracked') else None))
        require(any(x['name'].endswith('num_batches_tracked') for x in bn),'Actual BN train-mode buffer update observed')
        require(all(x['counter_increment']==1 for x in bn if x['counter_increment'] is not None),'Actual main BN updates once in eager and isolated recompute')
        delta={key:calls[key]-prior[key] for key in calls};require(all(x==(1 if mode=='eager' else 2) for x in delta.values()),'Real full field/module counts')
        record=dict(mode=mode,losses=losses,flow_times=times.tolist(),actual_counts=delta,forward_and_grad_start=start,forward_and_grad_end=end,
            forward_and_grad_seconds=(end['tick']-start['tick'])/end['frequency_hz'],cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),BN_buffer_changes=bn,
            prefix_gradient_is_None=values[-1] is None,prefix_gradient_max_abs=None if values[-1] is None else float(np.max(np.abs(values[-1]))))
        if mode=='eager':eager=dict(grads=values,prediction=prediction,times=times,target=flow_target,losses=losses,post_buffers={n:v.detach().clone() for n,v in post.items()})
        else:
            require(np.array_equal(eager['prediction'],prediction) and np.array_equal(eager['times'],times) and np.array_equal(eager['target'],flow_target),'Exact real prediction, noise target and random continuous times')
            require(eager['losses']==losses,'Exact complete joint loss terms')
            require(all(torch.equal(v,eager['post_buffers'][n]) for n,v in post.items()),'All main-model buffers equal eager after actual recompute')
            for (name,param),old,new in zip(parameters,eager['grads'][:-1],values[:-1]):
                require((old is None)==(new is None),'None gradient equivalence: '+name)
                if old is None:comparisons.append(dict(name=name,shape=list(param.shape),both_None=True));continue
                difference=np.abs(old.astype(np.float64)-new.astype(np.float64));allowed=p['gradient_atol']+p['gradient_rtol']*np.abs(old.astype(np.float64))
                require(bool((difference<=allowed).all()),'Per-element paired actual parameter gradient: '+name)
                comparisons.append(dict(name=name,shape=list(param.shape),both_None=False,both_zero=bool(not np.count_nonzero(old) and not np.count_nonzero(new)),
                    eager_L2=float(np.linalg.norm(old.astype(np.float64))),max_abs_diff=float(difference.max()),bitwise_equal=bool(np.array_equal(old,new))))
            require((eager['grads'][-1] is None)==(values[-1] is None),'Prefix gradient presence equality')
            if values[-1] is not None:require(np.allclose(eager['grads'][-1],values[-1],atol=p['gradient_atol'],rtol=p['gradient_rtol']),'Prefix gradient equality')
        records.append(record)
        del grads,values,trainer,encoder,prediction,flow_target,times,post
        with torch.no_grad():
            for name,value in model.named_buffers():value.copy_(buffers[name])
        require(all(torch.equal(v,buffers[n]) for n,v in model.named_buffers()),'All original buffers exactly restored')
        import gc;gc.collect();torch.cuda.empty_cache();budget()
    for hook in hooks:hook.remove()
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(after==before==ENCODER,'Full original parameter/buffer state restored')
    require(calls==dict(joint=3,audio=3,expression=3,gesture=3),'Complete actual call counts')
    require(len(comparisons)==len(parameters),'Every named actual parameter covered')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    result=dict(status='PASS_REAL_FULL_CFM_GRADIENT_PAIR',case=case,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        state_hash_before=before,state_hash_after=after,records=records,per_parameter_comparisons=comparisons,
        actual_counts=calls,parameter_tensor_count=len(parameters),finite_parameter_gradient_count=sum(not x['both_None'] for x in comparisons),
        nonzero_parameter_gradient_count=sum(not x['both_None'] and not x['both_zero'] for x in comparisons),
        bitwise_equal_parameter_gradient_count=sum(not x['both_None'] and x['bitwise_equal'] for x in comparisons),
        maximum_gradient_abs_difference=max((x.get('max_abs_diff',0.) for x in comparisons),default=0.),
        actual_production_full_joint_loss=True,actual_sem_used=True,ordinary_vs_recompute_checked=True,
        BN_buffers_naturally_equal=True,BN_buffers_explicitly_restored=True,optimizer_updates=0,training_authorized=False,
        RK4_graph_gradient_gate_completion='0/2 unchanged',source_modules_executed=executed,quality='NOT_EVALUATED',independent_review=False)
    del eager,model,context,target,mel,hubert,pid,sem,buffers;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{case}_result.json',result);print(json.dumps(dict(status=result['status'],case=case,parameters=len(comparisons),max_gradient_diff=result['maximum_gradient_abs_difference'])));return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_CFM_PAIR_NO_EXECUTION')
