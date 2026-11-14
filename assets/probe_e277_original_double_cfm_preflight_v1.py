# -*- coding: utf-8 -*-
"""Real full joint CFM gradient pair, zero updates, native owned GPU workers."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e277_original_double_cfm_preflight_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e277_original_double_cfm_preflight_v1.py'
PLAN='logs/e276_live_four_window_contract_20261014_r3/next_live_gpu_design_v1.json'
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
    common.framework_free();require(not OUT.exists(),'Fresh native short preflight namespace')
    plan=json.loads((ROOT/PLAN).read_bytes())
    require(snapshot(plan['parent_binding']['path'])['binding']==plan['parent_binding'],'Actual E276 CPU result')
    require(snapshot(plan['adapter_binding']['path'])['binding']==plan['adapter_binding'],'Reviewed original-noise boundary')
    original=json.loads((ROOT/'logs/e275_real_rk4_float64_combination_20261014/next_live_four_window_contract_design_v1.json').read_bytes())
    materials=[]
    for role,b in zip(('config','checkpoint','bank'),original['material_bindings']):
        row=snapshot(b['path']);require(row['binding']==b,'Full original material SHA');materials.append(dict(role=role,**row))
    for b in original['source_bindings']:require(snapshot(b['path'])['binding']==b,'Original production source')
    files=set(common.HELPERS)|{SOURCE,plan['adapter_binding']['path'],'assets/probe_e265_state_safe_cfm_gradients_v1.py','assets/probe_e275_real_rk4_float64_combination_v1.py'}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Full source closure cap')
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Original physical GPU with8GiB free')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md')]
    for ns in ('logs/e276_live_four_window_contract_20261014_r3','logs/e275_real_rk4_float64_combination_20261014'):
        protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_ORIGINAL_DOUBLE_CFM_AND_CUDA_NOISE_SHORT_PREFLIGHT',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],adapter_binding=plan['adapter_binding'],order=['cold','self_history'],original_cases=plan['original_cases'],
        seed=1144123,batch_shape=[4,34,192],passes=['eager','nonreentrant_recompute'],model_mode='train',precision='Actual double E9 network; original float32 true inputs/labels/CFM noise/time factories',
        original_CFM_prefix_policy='Actual original trainer default24/mix0.2/noise0.02, no forced extreme mask; exact original case activewindow arrays',
        whole_model_checkpoint=True,preserve_rng_state=True,checkpoint_early_stop=False,actual_expected_joint_forward_calls=3,
        gradient_atol=1e-6,gradient_rtol=1e-4,owner_seconds=600,worker_seconds=180,watchdog_seconds=205,host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,
        export_bytes=32<<20,reserve_bytes=1<<20,gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,
        derived_float64_encoder_sha256='96b4d5740f0ac7faf6aca0e417e35242afe0317cd6d8de13291cb76dbaf88463',
        CUDA_boundary_scope='Exact production sampler AST before velocity definition plus real prefix helpers; actual GPU draws/RNG, cold32 and live64 prefix, no network substitute',
        BN_policy='E265 real public functional_call separate cloned starting buffers only on recompute; main counter once; exact buffer/parameter restoration',
        parameter_VJPs_per_worker=2,full_parameter_map_export=False,raw_gradient_sample_points_per_parameter=8,
        optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,RK4_graph_gradient_gate_completion='0/2 unchanged',quality='NOT_EVALUATED',
        training_admission='NO_GO',independent_review=False,preflight_GPU=inventory.stdout.decode()))
    save('implementation_review_v1.json',dict(status='AUTHOR_IMPLEMENTATION_REVIEW_READY_SHORT_BOUNDED_GPU',independent_review=False,
        protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],GPU_scope='Two original-source batch4 CFM pairs, three actual fields per worker; five CUDA preamble seeds, no RK4 trajectory',
        storage='At most two CPU156M double gradient maps plus one ephemeral actual GPU VJP; fixed samples only exported, streaming comparisons',
        stop='Owned native Job/QPC/STOP/RSS/CUDA/time/export caps and original Popen physical close',optimizer_updates=0,
        authorization='Latest direct continuation of E276 planned local short preflight; full four-window budget not issued'))
    print('PREPARED_E277_ORIGINAL_DOUBLE_CFM_SHORT_PREFLIGHT')

def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['cold','self_history'] and p['optimizer_updates']==0,'Exact bounded diagnostic')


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
                require(result['state_hash_before']==result['state_hash_after']==p['derived_float64_encoder_sha256'] and result['roundtrip_encoder_hash']==ENCODER and result['optimizer_updates']==0,'Restored full original encoder')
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
    status='PASS_TWO_ORIGINAL_CASE_DOUBLE_CFM_CUDA_PREFLIGHT' if not errors and len(results)==2 else 'FAIL_REAL_FULL_CFM_GRADIENT_REVIEW'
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
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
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
    import ast,gc
    from utils.window_stitching import make_prefix_inpaint
    from assets.diagnostic_original_noise64_v1 import OriginalNoise64Boundary
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    require(bank['target'].shape==(2,5,34,192) and int(bank['speaker'][0,0,0])==1 and bank['sem'].shape==(2,5,34),'Actual original Scott full bank')
    entry_cpu_rng=torch.get_rng_state().clone();entry_cuda_rng=torch.cuda.get_rng_state().clone()
    # Exact original sampler statements before it defines or calls velocity.
    tree=ast.parse((ROOT/'models/flow_matching.py').read_bytes());method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint')
    cut=next(i for i,n in enumerate(method.body) if isinstance(n,ast.FunctionDef) and n.name=='_velocity_inpaint')
    preamble=compile(ast.fix_missing_locations(ast.Module(body=method.body[:cut],type_ignores=[])),str(ROOT/'models/flow_matching.py'),'exec')
    opt=types.SimpleNamespace(**json.loads((ROOT/material['config']).read_bytes()))
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.visualize_unify_x0_step=0
    opt.mean_pose_path=None;opt.batch_size=4;opt.gradient_diagnostics_every=0
    diffusion=flow_module.FlowMatching(opt);diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    shape=(1,34,192);exported={};noise_records=[]
    for w in range(5):
        budget();torch.manual_seed(144123+w);torch.cuda.manual_seed_all(144123+w)
        if w==0:
            gt=torch.zeros(shape,device=opt.device);mask=torch.zeros_like(gt,dtype=torch.bool);condition=dict(gt=gt,outpainting_mask=mask);history=None
        else:
            history=(torch.from_numpy(bank['target'][0,w-1]).unsqueeze(0).to(opt.device).double()+2.**-35).requires_grad_(True)
            condition=make_prefix_inpaint(torch.zeros_like(history),history,20,lookahead_frames=4);gt=condition['gt']
        def prefix(value):
            env=dict(torch=torch,self=diffusion,shape=shape,model_kwargs={},inpaint_dict=dict(gt=value,outpainting_mask=condition['outpainting_mask']),
                progress=False,device=opt.device,normalize_prefix_condition=prefix_module.normalize_prefix_condition)
            exec(preamble,env);return env
        reference=prefix(gt.detach().float());expected_cpu=torch.get_rng_state().clone();expected_cuda=torch.cuda.get_rng_state().clone()
        torch.manual_seed(144123+w);torch.cuda.manual_seed_all(144123+w)
        with OriginalNoise64Boundary(gt,shape):actual=prefix(gt)
        require(torch.equal(expected_cpu,torch.get_rng_state()) and torch.equal(expected_cuda,torch.cuda.get_rng_state()),'Exact actual CUDA/CPU original factory RNG consumption')
        require(torch.equal(actual['img'].float(),reference['img']) and torch.equal(actual['noise_for_gt'],reference['noise_for_gt']),'All actual CUDA factory values byte-identical')
        normalized=actual['conditional_model_kwargs']['y']
        require(normalized['gt'].dtype==torch.float64 and torch.equal(normalized['gt'],gt.double()) and torch.equal(normalized['outpainting_mask'],condition['outpainting_mask']),'Original full prefix precision/mask preserved')
        count=0
        if history is not None:
            hg,=torch.autograd.grad(normalized['gt'].sum(),history)
            require(torch.equal(hg[:,10:30],torch.ones_like(hg[:,10:30])) and not torch.count_nonzero(hg[:,:10]) and not torch.count_nonzero(hg[:,30:]),'True GPU live20 prefix gradient ownership')
            count=int(torch.count_nonzero(hg))
        for key in ('img','noise_for_gt'):
            exported[f'noise_w{w}_{key}_reference']=reference[key].detach().cpu().numpy().copy()
            exported[f'noise_w{w}_{key}_actual']=actual[key].detach().cpu().numpy().copy()
        noise_records.append(dict(window=w,seed=144123+w,known_frames=0 if w==0 else 20,CUDA_factory_values_exact=True,CUDA_RNG_exact=True,CPU_RNG_exact=True,
            prefix_gradient_nonzero=count,prefix_double_values_exact=True,image_dtype=str(actual['img'].dtype),known_noise_dtype=str(actual['noise_for_gt'].dtype)))
        del actual,reference,normalized,gt,condition,history
    torch.set_rng_state(entry_cpu_rng);torch.cuda.set_rng_state(entry_cuda_rng)
    require(torch.equal(entry_cpu_rng,torch.get_rng_state()) and torch.equal(entry_cuda_rng,torch.cuda.get_rng_state()),'Boundary restores entering RNG')
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hasher.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Complete actual E9 source value hash')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(True);model.to(opt.device).eval()
    original_dtypes={n:v.dtype for n,v in model.state_dict().items()};model.double()
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==p['derived_float64_encoder_sha256'],'Same actual derived double E9')
    saved_modes={n:m.training for n,m in model.named_modules()};saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
    model.train();buffers={n:v.detach().clone() for n,v in model.named_buffers()}
    parameters=list(model.named_parameters());require(len(parameters)==552 and all(v.dtype==torch.float64 and v.grad is None for n,v in parameters),'Complete double parameters')
    case_row=p['original_cases'][0 if case=='cold' else 1];indices=case_row['window_indices']
    target=torch.from_numpy(bank['target'][0,indices].copy()).to(opt.device);mel=torch.from_numpy(bank['mel'][0,indices].copy()).to(opt.device)
    hubert=torch.from_numpy(bank['hubert'][0,indices].copy()).to(opt.device);sem=torch.from_numpy(bank['sem'][0,indices].copy()).to(opt.device)
    speaker=torch.from_numpy(bank['speaker'][0,indices,0].copy()).to(opt.device).long();pid=torch.nn.functional.one_hot(speaker,num_classes=30).float()
    require(target.shape==(4,34,192) and sem.shape==(4,34) and bool((sem>0).all()),'Actual full original motion/sem batch')
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed']);cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
    calls=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[];phase='eager';feature_records={};feature_counts={};raw_sample_layout=[];sample_values={}
    def observe(name):
        def hook(module,args):
            budget();require(module.training and torch.is_grad_enabled(),'Actual full train-mode call');calls[name]+=1;require(calls[name]<=3,'Three actual fields cap')
        return hook
    for n,m in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(m.register_forward_pre_hook(observe(n)))
    def bridge(name):
        def hook(module,args):
            budget();require(len(args)==1 and args[0].dtype==torch.float32 and not args[0].requires_grad,'Original actual no-grad timefeature32')
            raw=args[0].detach().cpu().numpy().copy();feature_records.setdefault(name,[]).append(raw);feature_counts[name]=feature_counts.get(name,0)+1
            cast=args[0].double();require(torch.equal(cast.float(),args[0]),'Exact original timefeatures at double Linear');return (cast,)
        return hook
    time_modules={n:m for n,m in model.named_modules() if n=='time_embed' or n.endswith('.time_embed')}
    require(set(time_modules)=={'time_embed','encoder_exp.time_embed','encoder_ges.time_embed'},'Actual three time Linear modules')
    for n,m in time_modules.items():hooks.append(m.register_forward_pre_hook(bridge(n)))
    def cast(value):
        if isinstance(value,torch.Tensor):return value.double() if value.is_floating_point() else value
        if isinstance(value,dict):return {k:cast(v) for k,v in value.items()}
        if isinstance(value,tuple):return tuple(cast(v) for v in value)
        return value
    class Field(torch.nn.Module):
        def __init__(self,recompute):super().__init__();self.real=model;self.recompute=recompute
        def generate_src_mask(self,*args):return self.real.generate_src_mask(*args)
        def forward(self,*args,**conditions):
            require(args[0].dtype==torch.float32 and conditions['timesteps'].dtype==torch.float32,'Original true CFM noisy input and time32')
            inputs=cast(args);kwargs=cast(conditions)
            if not self.recompute:return self.real(*inputs,**kwargs)
            starting={n:v.detach().clone() for n,v in self.real.named_buffers()};params=dict(self.real.named_parameters());replaying=False
            @contextlib.contextmanager
            def replay_context():
                nonlocal replaying
                replaying=True
                try:yield
                finally:replaying=False
            def actual(*a,**k):
                return torch.func.functional_call(self.real,(params,starting),a,k,strict=True) if replaying else self.real(*a,**k)
            return cp.checkpoint(actual,*inputs,use_reentrant=False,preserve_rng_state=True,context_fn=lambda:(contextlib.nullcontext(),replay_context()),**kwargs)
    eager=None;comparisons=[];records=[]
    for phase in p['passes']:
        budget();torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
        with torch.no_grad():
            for n,v in model.named_buffers():v.copy_(buffers[n])
        trainer=trainer_module.DDPMTrainer_beat.__new__(trainer_module.DDPMTrainer_beat)
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,9;trainer.encoder=Field(phase!='eager');trainer.diffusion=diffusion
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none');trainer.axis_angle_mean=torch.from_numpy(bank['aa_mean']);trainer.axis_angle_std=torch.from_numpy(bank['aa_std'])
        trainer.face_std=bank['face_std'];trainer.in_sem=sem;require(not hasattr(trainer,'opt_encoder'),'No optimizer construction')
        prior=dict(calls);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample()
        with cp.set_checkpoint_early_stop(False):
            trainer.forward((mel,target,pid),add_cond=dict(pretrain_aud_feat=hubert))
            losses=trainer.backward_G()
            expected={'loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec','loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec'}
            require(set(trainer.loss_terms)==expected and bool(torch.isfinite(trainer.final_loss)),'All nine actual full joint CFM terms')
            require(trainer.fake_noise.dtype==torch.float64 and trainer.real_noise.dtype==torch.float32 and trainer.real_x0.dtype==torch.float32,'Explicit real mixed loss precision contract')
            gradients=torch.autograd.grad(trainer.final_loss,[v for n,v in parameters],allow_unused=True)
        torch.cuda.synchronize();end=clock.sample();budget();require(all(v.grad is None for n,v in parameters),'Functional gradients, no .grad accumulation')
        values=[None if g is None else g.detach().cpu().numpy().copy() for g in gradients]
        require(all(g is None or g.dtype==np.float64 and np.isfinite(g).all() for g in values),'Finite true double parameter gradients')
        for key,tensor in [('prediction',trainer.fake_noise),('target',trainer.real_noise),('flow_time',trainer.fm_training_times),('prefix_gt',trainer.fm_prefix_condition['gt']),('prefix_mask',trainer.fm_prefix_condition['outpainting_mask'])]:
            exported[phase+'_'+key]=tensor.detach().cpu().numpy().copy()
            if phase!='eager':require(np.array_equal(exported['eager_'+key],exported[phase+'_'+key]),'Exact original field/random/prefix parity: '+key)
        # Fixed samples taken directly from actual unscaled full gradients.
        cursor=0;raw=[]
        for (n,v),g in zip(parameters,values):
            inds=sorted(set(k*(v.numel()-1)//7 for k in range(8)))
            if phase=='eager':raw_sample_layout.append(dict(name=n,shape=list(v.shape),start=cursor,count=len(inds),indices=inds,gradient_None=g is None))
            raw.append(np.full(len(inds),np.nan) if g is None else g.reshape(-1)[inds].copy());cursor+=len(inds)
        require(all(g is not None for g in values),'Full actual original CFM connects552 parameters');sample_values[phase]=np.concatenate(raw)
        post={n:v.detach().clone() for n,v in model.named_buffers()};changed=[]
        for n,v in post.items():
            if not torch.equal(v,buffers[n]):changed.append(dict(name=n,max_abs_change=float((v-buffers[n]).abs().max()),counter_increment=int((v-buffers[n]).item()) if n.endswith('num_batches_tracked') else None))
        require(any(x['counter_increment']==1 for x in changed) and all(x['counter_increment']==1 for x in changed if x['counter_increment'] is not None),'Actual main BN counters advance exactly once')
        delta={n:calls[n]-prior[n] for n in calls};require(all(v==(1 if phase=='eager' else 2) for v in delta.values()),'True ordinary/recompute network counts')
        records.append(dict(mode=phase,losses=losses,actual_counts=delta,seconds=(end['tick']-start['tick'])/end['frequency_hz'],BN_buffer_changes=changed,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),known_frames_per_row=trainer.fm_prefix_condition['outpainting_mask'].all(-1).sum(1).tolist()))
        if phase=='eager':eager=dict(grads=values,losses=losses,buffers=post)
        else:
            require(eager['losses']==losses and all(torch.equal(v,eager['buffers'][n]) for n,v in post.items()),'All terms and main buffers exactly equal')
            for (n,v),a,b in zip(parameters,eager['grads'],values):
                require((a is None)==(b is None),'Gradient topology: '+n)
                if a is None:comparisons.append(dict(name=n,shape=list(v.shape),both_None=True));continue
                maxdiff=0.;over=different=0
                af=a.reshape(-1);bf=b.reshape(-1)
                for s in range(0,len(af),262144):
                    budget();aa=af[s:s+262144];bb=bf[s:s+262144];difference=np.abs(aa-bb)
                    maxdiff=max(maxdiff,float(difference.max()));over+=int(np.count_nonzero(difference>p['gradient_atol']+p['gradient_rtol']*np.abs(aa)));different+=int(np.count_nonzero(aa!=bb))
                comparisons.append(dict(name=n,shape=list(v.shape),coordinates=v.numel(),both_None=False,both_zero=not np.count_nonzero(a) and not np.count_nonzero(b),
                    over_tolerance=over,different_coordinates=different,max_abs_diff=maxdiff,bitwise_equal=different==0))
                require(over==0,'All actual parameter coordinates paired within original tolerance: '+n)
        del gradients,values,trainer,post;gc.collect();torch.cuda.empty_cache()
        with torch.no_grad():
            for n,v in model.named_buffers():v.copy_(buffers[n])
        require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Mode options unchanged')
    require(calls==dict(joint=3,audio=3,expression=3,gesture=3),'All actual field counts')
    require(all(v==3 for v in feature_counts.values()),'Actual timefeature Linear counts')
    for n,rows in feature_records.items():
        require(len(rows)==3 and all(np.array_equal(rows[0],x) for x in rows),'All original no-grad timefeatures identical on ordinary/initial/replay')
        exported['timefeature_'+n]=rows[0]
    for h in hooks:h.remove()
    for n,m in model.named_modules():m.training=saved_modes[n]
    torch.set_rng_state(entry_cpu_rng);torch.cuda.set_rng_state(entry_cuda_rng)
    require(torch.equal(entry_cpu_rng,torch.get_rng_state()) and torch.equal(entry_cuda_rng,torch.cuda.get_rng_state()),'All entering RNG restored')
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(after==before,'Entire actual double parameter/buffer state restored')
    roundtrip=hasher.nested_tensor_hash({n:v.to(original_dtypes[n]) for n,v in model.state_dict().items()},torch,check=budget);require(roundtrip==ENCODER,'Source-value encoder roundtrip exact')
    exported.update(sample_eager=sample_values['eager'],sample_recompute=sample_values['nonreentrant_recompute'])
    array_path=OUT/f'raw_{case}_v1.npz'
    with array_path.open('xb') as f:np.savez_compressed(f,**exported)
    require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Raw export bounded')
    result=dict(status='PASS_REAL_FULL_CFM_GRADIENT_PAIR',case=case,original_case=case_row,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        state_hash_before=before,state_hash_after=after,roundtrip_encoder_hash=roundtrip,records=records,per_parameter_comparisons=comparisons,
        actual_counts=calls,noise_boundary_records=noise_records,raw_sample_layout=raw_sample_layout,raw_binding=snapshot(NS+'/'+array_path.name)['binding'],
        parameter_tensor_count=len(parameters),parameter_coordinates=sum(v.numel() for n,v in parameters),
        over_tolerance=sum(x.get('over_tolerance',0) for x in comparisons),max_abs_gradient_difference=max(x.get('max_abs_diff',0.) for x in comparisons),
        bitwise_equal_parameter_gradient_count=sum(x.get('bitwise_equal',False) for x in comparisons),
        real_model_and_full_CFM=True,original_true_labels_noise_times_float32=True,actual_network_float64=True,actual_sem_used=True,
        BN_replay_isolated=True,all_original_state_and_RNG_modes_restored=True,optimizer_updates=0,training_authorized=False,
        quality='NOT_EVALUATED',independent_review=False,original_full_four_window_gate='0/2 unchanged',source_modules_executed=executed)
    del eager,model,target,mel,hubert,pid,sem,buffers;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{case}_result.json',result);print(json.dumps(dict(status=result['status'],case=case,parameters=len(comparisons),max_gradient_diff=result['max_abs_gradient_difference'])),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_ORIGINAL_DOUBLE_CFM_SHORT_PREFLIGHT')
