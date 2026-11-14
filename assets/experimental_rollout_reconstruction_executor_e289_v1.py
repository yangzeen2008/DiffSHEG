# -*- coding: utf-8 -*-
"""Owned single reconstruction ablation, historical E287 output references.

Only --prepare-trial is preparation. --start-trial requires the human to start
exactly this two-update/1200-second trial. No validation or automatic reruns.
New full parameter VJP and optimizer path remain unexecuted until that trial.
"""
from pathlib import Path
import gc,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/experimental_rollout_reconstruction_executor_e289_v1.py'
PROPOSAL='logs/e289_reconstruction_preparation_20261014/proposal_v1.json'
NS=None;OUT=None

def namespace(mode):
    global NS,OUT
    require(mode=='trial','Only separately authorized reconstruction trial')
    NS='logs/e289_reconstruction_local_trial_20261014'
    OUT=ROOT/NS
def export_bytes():
    return sum(p.stat().st_size for p in OUT.iterdir() if p.is_file() and not p.name.endswith('_weights.pt')) if OUT.exists() else 0
def weight_bytes():
    return sum(p.stat().st_size for p in OUT.glob('*_weights.pt')) if OUT.exists() else 0
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<4<<20 and export_bytes()+len(raw)+(1<<20)<32<<20,'Metadata cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def load(name):return json.loads((OUT/name).read_bytes())
def helpers():
    unused,jobs,closer,support=common.helpers()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    return qpc,jobs,closer,support

def prepare(mode):
    import ctypes,shutil,subprocess
    namespace(mode);common.framework_free();require(not OUT.exists(),'Fresh run namespace')
    plan=json.loads((ROOT/PROPOSAL).read_bytes())
    quality=json.loads((ROOT/'logs/e285_precision_pair_preparation_20261014/quality_pipeline_CPU_review_v1.json').read_bytes())
    for b in plan['source_bindings']+plan['protected_bindings']+quality['source_bindings']+quality['raw_bindings']:require(snapshot(b['path'])['binding']==b,'Frozen paired preparation preserved')
    prior=json.loads((ROOT/'logs/e284_original_two_fresh_branch_cold_reference_20261014/protocol_v1.json').read_bytes())
    CPU=json.loads((ROOT/'logs/e289_reconstruction_preparation_20261014/CPU_output_objective_review_v1.json').read_bytes())
    require(CPU['status']=='PASS_REAL_OUTPUT_COMPONENT_SELECTION_CPU_ONLY','New reconstruction output selection reviewed; no parameter VJP claim')
    require(len(plan['arms'])==1 and plan['arms'][0]['name']=='original_plus_rollout_reconstruction','Only new two-update arm')
    files=set(common.HELPERS)|{SOURCE,'assets/experimental_rollout_reconstruction_kernel_e289_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/development_sampling_owned_clock_e279_v1.py','assets/development_sampling_qpc_contract_e279_v1.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py'}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    files.update({'assets/experimental_rollout_component_recipe_e289_v1.py','assets/experimental_rollout_archive_quality_e289_v1.py'})
    sources=[snapshot(s) for s in sorted(files)]
    for s in files:compile((ROOT/s).read_bytes(),s,'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Bound GPU8GiB free')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory.available>=16<<30,'Free host16GiB')
    require(shutil.disk_usage(ROOT).free>=8<<30,'Free disk8GiB')
    protected=[snapshot(PROPOSAL),snapshot('article/thesis_draft.md')]
    for folder in ('logs/e285_precision_pair_preparation_20261014','logs/e284_original_two_fresh_branch_cold_reference_20261014','logs/e283_original_two_fresh_branch_self_reference_20261014_r2'):
        protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/folder).iterdir()) if x.is_file())
    protected.append(snapshot('assets/experimental_rollout_pair_executor_v2.py'))
    protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_pair_executor_validation_20261014_r2').iterdir()) if x.is_file())
    protected.append(snapshot('assets/experimental_rollout_pair_executor_v1.py'))
    protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_pair_executor_validation_20261014').iterdir()) if x.is_file())
    protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_buffer_export_revision_20261014').iterdir()) if x.is_file())
    if mode=='trial':
        validated=json.loads((ROOT/'logs/e286_pair_executor_validation_20261014_r3/author_review_v1.json').read_bytes())
        require(validated['status']=='AUTHOR_REVIEW_REAL_PAIR_EXECUTOR_ZERO_UPDATE_COMPLETE','Actual validation reviewed before trial preparation')
        protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_pair_executor_validation_20261014_r3').iterdir()) if x.is_file())
    for folder in ('logs/e286_local_pair_trial_20261014_r3','logs/e289_reconstruction_preparation_20261014'):
        protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/folder).iterdir()) if x.is_file())
    protocol=dict(schema='real_pair_owned_execution_v1',mode=mode,sources=sources,materials=prior['materials'],protected=protected,proposal_binding=snapshot(PROPOSAL)['binding'],quality_source_bindings=quality['source_bindings'],plan=plan,expected_source_Adam_hash='a085aef7d5964e55a63adbe70a016fe99796b411f457c75fb373b8abb4231799',derived_encoder_hash=prior['derived_float64_encoder_sha256'],expected_saved_step=1510,owner_seconds=900 if mode=='validation' else 1200,worker_seconds=780 if mode=='validation' else 1080,watchdog_seconds=805 if mode=='validation' else 1105,host_rss_bytes=8<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,weight_archive_bytes=0 if mode=='validation' else 3*(1<<29),reserve_bytes=1<<20,field_cap=7002,optimizer_updates=2,physical_preflight=dict(free_host_bytes=memory.available,GPU_inventory=inventory.stdout.decode()),training_authorized=False if mode=='validation' else 'requires_explicit_human_start_before_start_trial_command',independent_review=False)
    OUT.mkdir();print(json.dumps(dict(status='PREPARED_REAL_RECONSTRUCTION_'+mode.upper(),binding=save('protocol_v1.json',protocol))))

def check(p):
    for s in p['sources']:verify(s)
    require(p['mode']=='trial' and p['field_cap']==7002 and p['optimizer_updates']==2 and len(p['plan']['arms'])==1 and p['owner_seconds']==1200 and p['worker_seconds']==1080 and p['watchdog_seconds']==1105,'Fixed one-arm two-update scope; original wall caps')

def fresh_resource_preflight():
    import ctypes,shutil,subprocess
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Fresh bound GPU8GiB free before consuming trial')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory.available>=16<<30 and shutil.disk_usage(ROOT).free>=8<<30,'Fresh host16GiB and disk8GiB before consuming trial')


def run(mode):
    import subprocess
    namespace(mode);common.framework_free();p=load('protocol_v1.json');check(p);require(p['mode']==mode,'Explicit mode')
    require(not (OUT/'run_consumed_v1.json').exists(),'One run; no automatic retries')
    fresh_resource_preflight()
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=p['owner_seconds'])
    save('run_consumed_v1.json',dict(mode=mode,pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
    started=time.monotonic();last=first['tick'];job=None;active=None;construction=None;peak=0;errors=[];result=None;cleanup=None
    def budget():
        nonlocal last,peak
        sample=clock.sample();tick=qpc.require_domain(descriptor,sample);require(last<=tick<descriptor['owner_deadline_tick'],'Original owner deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if job is not None:
            members=job.members();require(len(members)<=3,'Owned process limit');rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss);require(rss<=p['host_rss_bytes'],'Owned RSS cap')
        require(export_bytes()+p['reserve_bytes']<=p['export_bytes'] and weight_bytes()<=p['weight_archive_bytes'],'Owned output caps')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:construction=e;raise
        budget();start=clock.sample()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
        command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',mode]
        with (OUT/'stdout.txt').open('xb') as stdout,(OUT/'stderr.txt').open('xb') as stderr:
            active=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
            save('request_v1.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),mode=mode,descriptor=descriptor,case_start_sample=start,case_deadline_tick=min(descriptor['owner_deadline_tick'],start['tick']+p['worker_seconds']*start['frequency_hz']),command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(active)
            while active.poll() is None:
                budget();now=clock.sample();require(now['tick']<start['tick']+p['watchdog_seconds']*now['frequency_hz'],'Worker watchdog');time.sleep(.1)
            require(active.returncode==0,'Real paired worker completed')
            signal=support.wait_original_process_signal(active,time.monotonic()+2);closed=closer.close_original_popen_handle(active);active=None
            require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Physical process handle close')
            result=load('worker_result_v1.json');require(result['mode']==mode and result['optimizer_updates']==p['optimizer_updates'],'Exact paired completion')
            result.update(parent_popen_close=closed,parent_process_signal_wait=signal)
        budget()
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=stage,type=type(e).__name__,message=str(e))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Job empty/close required'))
    for s in p['sources']+p['protected']:
        try:verify(s)
        except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    status='COMPLETE_REAL_RECONSTRUCTION_'+mode.upper() if not errors else 'FAIL_REAL_RECONSTRUCTION_'+mode.upper()
    report=dict(status=status,mode=mode,result=result,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=(result or {}).get('optimizer_updates',0 if mode=='validation' else None),quality='NOT_EVALUATED',independent_review=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',report),errors=errors)));return 0 if not errors else 1

def worker(mode):
    namespace(mode);p=load('protocol_v1.json');check(p);request=load('request_v1.json')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and sys.argv==request['command'][6:],'Direct original worker identity')
    require(snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'] and p['mode']==mode,'Bound mode/protocol')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now);require(last<=tick<request['case_deadline_tick'],'Original worker deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP');require(export_bytes()+p['reserve_bytes']<=p['export_bytes'] and weight_bytes()<=p['weight_archive_bytes'],'Output cap')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['cuda_allocated_bytes'],'CUDA cap')
    for s in p['materials']:verify(dict(binding=s['binding'],identity=s['identity']),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch as real_torch
    torch=real_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Bound actual CUDA runtime')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Prior ambient RNG states were hashed, not exported. Match case-local
    # stochastic factories and full output bytes; do not claim their global
    # ambient RNG hashes can be restored in a different process.
    import random
    random.seed(144123);np.random.seed(144123);torch.manual_seed(144123);torch.cuda.manual_seed_all(144123)
    torch.cuda.set_per_process_memory_fraction(p['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    rows={s['binding']['path']:s for s in p['sources']};leaves={};executed=[]
    for package in ('models','datasets','utils','trainers'):
        require(package not in sys.modules,'Fresh real leaf namespace');module=types.ModuleType(package);module.__package__=package;module.__path__=[];module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(rows[path],budget);module.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),module.__file__,'exec'),module.__dict__);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            require(name in leaves and target is None,'Only frozen project leaves');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from models.transformer import UniDiffuser
    from assets import probe_development_sampling_source_cost_v7 as hasher
    from assets.experimental_rollout_reconstruction_kernel_e289_v1 import collect_step
    from assets.experimental_rollout_pair_quality_v1 import compare_case
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges,actual_full_unit_objectives
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import execution_state_hash
    materials={s['role']:s['binding']['path'] for s in p['materials']}
    with np.load(ROOT/materials['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    cases=[s['case'] for s in p['plan']['arms'][0]['shared']['steps']]
    arrays={};buffer_pool={};buffer_layout_mapping=[];records=[];initials=[];counts=dict(joint=0,audio=0,expression=0,gesture=0);stage='init';updates=0;arm_outputs={};source_receipts=[]
    def digest(v):return hasher.nested_tensor_hash(v,torch,check=budget)
    def observer(name):
        def hook(module,args):
            budget();counts[name]+=1;require(counts[name]<=p['field_cap'],'Actual field cap')
        return hook
    def load_runtime():
        source=torch.load(str(ROOT/materials['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
        config=json.loads((ROOT/materials['config']).read_bytes());require(source['config']==config and source['ep']==9,'Saved E9 config/epoch exactly bound')
        require(digest(source['encoder'])==ENCODER and digest(source['opt_encoder'])==p['expected_source_Adam_hash'],'Full actual E9 weights and saved Adam identity')
        opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False;opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1;opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
        # Constructor initialization is discarded by the exact E9 load, and
        # must not advance the persistent RNG differently on the second arm.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(144123)
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        model.load_state_dict(source['encoder'],strict=True);model.requires_grad_(True);model.to(opt.device).eval().double()
        require(digest(model.state_dict())==p['derived_encoder_hash'],'Original losslessly promoted Double state')
        optimizer=torch.optim.Adam(model.parameters(),lr=opt.lr,foreach=False)
        saved=source['opt_encoder'];groups=saved['param_groups'];require(len(groups)==1 and len(groups[0]['params'])==552 and len(saved['state'])==552,'Complete saved Adam mapping')
        wanted=dict(lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
        require(all(groups[0][k]==v for k,v in wanted.items()),'Saved Adam settings match paired proposal')
        optimizer.load_state_dict(saved);optimizer.param_groups[0]['foreach']=False
        moment_bytes=0;step_payloads=[]
        for (name,param),pid in zip(model.named_parameters(),groups[0]['params']):
            budget();original=saved['state'][pid];actual=optimizer.state[param]
            require(set(actual)==set(original)=={'step','exp_avg','exp_avg_sq'} and int(original['step'])==int(actual['step'])==p['expected_saved_step'],'Saved complete Adam step1510')
            require(actual['step'].dtype==original['step'].dtype and actual['step'].device.type=='cpu' and torch.equal(actual['step'],original['step']),'Exact CPU Adam counter retained')
            for key in ('exp_avg','exp_avg_sq'):
                require(original[key].dtype==torch.float32 and actual[key].dtype==torch.float64 and actual[key].device==param.device and actual[key].shape==param.shape and torch.isfinite(actual[key]).all() and torch.equal(actual[key].float().cpu(),original[key]),'All real moment values losslessly promoted')
                moment_bytes+=actual[key].numel()*actual[key].element_size()
            step_payloads.append(dict(name=name,shape=list(param.shape),saved_id=pid,step=int(actual['step'])))
        require(moment_bytes==2496675584 and all(q.grad is None for q in model.parameters()),'Complete moment storage and empty .grad')
        receipt=dict(source_encoder_hash=ENCODER,source_Adam_hash=p['expected_source_Adam_hash'],moment_bytes=moment_bytes,parameters=step_payloads,scalar_steps_preserved=True,all_moment_values_lossless=True,actual_settings={k:optimizer.param_groups[0][k] for k in wanted},foreach=False,Double_Adam_hash=digest(optimizer.state_dict()))
        del source,saved,groups;gc.collect();torch.cuda.empty_cache();budget()
        sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
        return model,optimizer,opt,sampler,receipt
    def evaluate(model,sampler,opt,label,case):
        handles=install_time_linear_bridges(model)
        try:
            with torch.no_grad():result=run_stage0_rollout(sampler,ActualFloat64Field(model),case_features(bank,case,opt,opt.device),shape=(1,34,192),branch=case['mode'],mode='normal',seed=case['seed'],device=opt.device,before_forward=budget)
            objective=actual_full_unit_objectives(result,bank,case)
            for key,value in [('commit',result['committed'])]+([] if case['mode']=='cold_start' else [('warm',result['warmup_output']),('history',result['prefix_history'][0]['gt'][:,:20])]):arrays[label+'_'+case['mode']+'_'+key]=value.detach().cpu().numpy().copy()
            return objective['metrics']
        finally:
            for h in handles:h.remove()
    def apply_collected(model,optimizer,collected,dry):
        nonlocal updates
        params=list(model.named_parameters());buffers=dict(model.named_buffers());b0={n:v.detach().clone() for n,v in buffers.items()};b1=collected['original_post_forward_buffers']
        require(list(b1)==list(buffers) and len(collected['named_gradients'])==552,'Full named gradient/buffer mapping')
        for n,v in buffers.items():
            require(b1[n].shape==v.shape and b1[n].dtype==v.dtype,'Full original B1 shape/dtype')
            if n.endswith('num_batches_tracked'):require(int(b1[n])-int(v)==1,'B1 counter increments exactly once')
        try:
            for (n,param),(gn,g) in zip(params,collected['named_gradients']):
                budget();require(n==gn and g.device.type=='cpu' and g.dtype==param.dtype and g.shape==param.shape and param.grad is None,'Exact full gradient assignment')
                param.grad=g.to(param.device)
            before=float(torch.nn.utils.clip_grad_norm_([q for n,q in params],.5,error_if_nonfinite=True,foreach=False));budget()
            after=float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(q.grad) for n,q in params])))
            require(after<=.5+1e-12,'Actual clipped global L2 bound')
            if not dry:
                optimizer.step();updates+=1;budget()
            # Both modes exercise the exact commit location after consumed graphs;
            # zero-update validation subsequently restores B0 in finally.
            with torch.no_grad():
                for n,v in buffers.items():v.copy_(b1[n].to(v.device))
            require(all(torch.equal(v.cpu(),b1[n]) for n,v in buffers.items()),'Full original B1 committed exactly once')
            return dict(preclip_L2=before,postclip_L2=after,clip_max_norm=.5,clip_foreach=False,B1_committed_once=True,optimizer_step_executed=not dry)
        finally:
            optimizer.zero_grad(set_to_none=True)
            if dry:
                with torch.no_grad():
                    for n,v in buffers.items():
                        if not torch.equal(v,b0[n]):v.copy_(b0[n])
    for arm_index,arm in enumerate(p['plan']['arms']):
        stage='load_'+arm['name'];t=time.monotonic();model,optimizer,opt,sampler,receipt=load_runtime();source_receipts.append(receipt)
        initial=dict(model=digest(model.state_dict()),Adam=digest(optimizer.state_dict()),execution=execution_state_hash(model,opt.device));initials.append(initial)
        hooks=[model.register_forward_pre_hook(observer('joint')),model.encoder_aud.register_forward_pre_hook(observer('audio')),model.encoder_exp.register_forward_pre_hook(observer('expression')),model.encoder_ges.register_forward_pre_hook(observer('gesture'))]
        archived_worker=json.loads((ROOT/'logs/e286_local_pair_trial_20261014_r3/worker_result_v1.json').read_bytes())
        require(arm_index==0 and all(initial[k]==archived_worker['initial_states'][0][k]==archived_worker['initial_states'][1][k] for k in ('model','Adam')),'New complete model/Double Adam equals both historical starts; ambient RNG not exported')
        print(json.dumps(dict(stage=stage,seconds=time.monotonic()-t,CUDA_allocated_bytes=torch.cuda.memory_allocated(),moment_bytes=receipt['moment_bytes'])),flush=True)
        if arm_index==0:
            for case in cases:
                stage='initial_'+case['mode'];t=time.monotonic();before_counts=dict(counts);evaluate(model,sampler,opt,'initial',case)
                ns='logs/e284_original_two_fresh_branch_cold_reference_20261014' if case['mode']=='cold_start' else 'logs/e283_original_two_fresh_branch_self_reference_20261014_r2'
                old=json.loads((ROOT/ns/('worker_cold_result.json' if case['mode']=='cold_start' else 'worker_self_history_result.json')).read_bytes())
                with np.load(ROOT/old['raw_binding']['path'],allow_pickle=False) as z:
                    for key in ('commit',) if case['mode']=='cold_start' else ('commit','warm','history'):require(arrays['initial_'+case['mode']+'_'+key].tobytes()==z['ordinary_'+key].tobytes(),'Actual initial output reproduces archived Double E9')
                records.append(dict(stage=stage,seconds=time.monotonic()-t,actual_counts={n:counts[n]-before_counts[n] for n in counts}))
                print(json.dumps(records[-1]),flush=True)
        for case in cases:
            stage=arm['name']+'_'+case['mode'];t=time.monotonic();before_counts=dict(counts)
            collected=collect_step(model,sampler,opt,bank,case,arm=arm['name'],check=budget,epoch=9)
            require({n:counts[n]-before_counts[n] for n in counts}==dict.fromkeys(counts,collected['expected_field_calls']),'Actual real kernel calls match complete scope')
            full=hashlib.sha256();sample=[];total_coordinates=0
            for n,g in collected['named_gradients']:
                budget();a=g.numpy();full.update(n.encode());full.update(str(tuple(a.shape)).encode());full.update(memoryview(a).cast('B'));flat=a.reshape(-1);sample.append(flat[sorted(set(k*(len(flat)-1)//7 for k in range(8)))].copy());total_coordinates+=len(flat)
            require(total_coordinates==156042224,'Complete collected map')
            if mode=='validation':
                ns='logs/e284_original_two_fresh_branch_cold_reference_20261014' if case['mode']=='cold_start' else 'logs/e283_original_two_fresh_branch_self_reference_20261014_r2'
                old=json.loads((ROOT/ns/('worker_cold_result.json' if case['mode']=='cold_start' else 'worker_self_history_result.json')).read_bytes())
                require(full.hexdigest()==old['gradient_digests']['original_combined' if arm['name']=='original_only' else 'total_combined'],'Actual library full gradient reproduces already-validated direction')
            arrays['sample_'+stage]=np.concatenate(sample)
            for tag,values in [('B0',dict(model.named_buffers())),('B1',collected['original_post_forward_buffers'])]:
                for n,v in values.items():
                    budget();a=v.detach().cpu().numpy().copy();sig=(str(a.dtype),tuple(a.shape),hashlib.sha256(memoryview(a).cast('B')).hexdigest())
                    key=buffer_pool.get(sig)
                    if key is None:
                        key='buffer_value_'+str(len(buffer_pool));buffer_pool[sig]=key;arrays[key]=a
                    else:require(arrays[key].tobytes()==a.tobytes(),'All pooled actual buffer bytes identical')
                    buffer_layout_mapping.append(dict(stage=stage,tag=tag,name=n,array_key=key));del a
            applied=apply_collected(model,optimizer,collected,mode=='validation')
            records.append(dict(stage=stage,seconds=time.monotonic()-t,actual_counts={n:counts[n]-before_counts[n] for n in counts},gradient_digest=full.hexdigest(),CFM_terms=collected['original_loss_terms'],rollout_terms=collected['rollout_loss_terms'],rollout_coefficients=collected['rollout_coefficients'],selected_components=collected['rollout_selected_components'],parameter_VJPs=collected['parameter_vjps'],apply=applied))
            del collected,g,flat,sample;gc.collect();torch.cuda.empty_cache();budget();print(json.dumps(records[-1]),flush=True)
        if mode=='trial':
            arm_outputs[arm['name']]={}
            for case in cases:
                stage='final_'+arm['name']+'_'+case['mode'];t=time.monotonic();before_counts=dict(counts);arm_outputs[arm['name']][case['mode']]=evaluate(model,sampler,opt,arm['name'],case)
                records.append(dict(stage=stage,seconds=time.monotonic()-t,actual_counts={n:counts[n]-before_counts[n] for n in counts}))
            model_state={n:v.detach().cpu() for n,v in model.state_dict().items()}
            require(sum(v.numel()*v.element_size() for v in model_state.values())<int(1.5*(1<<30)),'Finite per-arm inference weight archive')
            with (OUT/(arm['name']+'_weights.pt')).open('xb') as f:torch.save(dict(encoder=model_state,optimizer_updates=2,config_precision='experimental_float64',source_checkpoint=materials['checkpoint']),f)
            del model_state
        final=dict(model=digest(model.state_dict()),Adam=digest(optimizer.state_dict()),execution=execution_state_hash(model,opt.device))
        if mode=='validation':require(final==initial and all(q.grad is None for q in model.parameters()),'Real model/Adam/execution fully restored after validation')
        else:
            require(all(int(s['step'])==1512 for s in optimizer.state.values()),'Exactly two real Adam updates per arm')
            require(all(q.grad is None for q in model.parameters()),'Final .grad empty')
        records.append(dict(stage='end_'+arm['name'],initial=initial,final=final))
        for h in hooks:h.remove()
        del hooks,model,optimizer,opt,sampler;gc.collect();torch.cuda.empty_cache();budget()
    from assets.experimental_rollout_archive_quality_e289_v1 import compare_saved_outputs
    archive_binding=p['plan']['archived_raw_binding'];require(snapshot(archive_binding['path'])['binding']==archive_binding,'Frozen historical raw outputs')
    with np.load(ROOT/archive_binding['path'],allow_pickle=False) as z:archived={k:z[k].copy() for k in z.files if not k.startswith(('buffer_value_','sample_'))}
    comparisons=compare_saved_outputs(bank,cases,archived,arrays,budget)
    for case in cases:
        mode_name=case['mode'];oldscreen=archived_worker['quality_comparisons'][mode_name];replay=comparisons['archived_full_vs_archived_baseline'][mode_name]
        require(replay['status']==oldscreen['status']=='LOCAL_REGRESSION_STOP' and replay['regression_count']==oldscreen['regression_count'],'Historical negative screen reproduced without reopening full recipe')
    require(updates==p['optimizer_updates'] and counts==dict.fromkeys(counts,p['field_cap']),'Exact total calls and update count')
    raw_path=OUT/'raw_v1.npz';estimate=sum(v.nbytes for v in arrays.values());require(estimate<24<<20,'Raw data reserve')
    with raw_path.open('xb') as f:np.savez_compressed(f,**arrays)
    budget();report=dict(status='COMPLETE_REAL_RECONSTRUCTION_'+mode.upper(),mode=mode,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],actual_counts=counts,source_receipts=source_receipts,records=records,initial_states=initials,historical_model_Adam_start_exact=True,case_seed_contract_same=True,ambient_RNG_NOT_historical_identity=True,historical_reference_NOT_contemporaneous_rerun=True,optimizer_updates=updates,optimizer_step_peak_NOT_measured=False,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),raw_binding=snapshot(NS+'/raw_v1.npz')['binding'],raw_array_count=len(arrays),buffer_layout_mapping=buffer_layout_mapping,buffer_unique_array_count=len(buffer_pool),quality_comparisons=comparisons,quality='NOT_EVALUATED',no_automatic_extension=True,executed_sources=executed,independent_review=False)
    print(json.dumps(dict(status=report['status'],binding=save('worker_result_v1.json',report))),flush=True)

def main():
    args=sys.argv[1:]
    if args==['--prepare-trial']:prepare('trial');return 0
    if args==['--start-trial']:return run('trial')
    if len(args)==2 and args[0]=='--worker':worker(args[1]);return 0
    raise SystemExit('Use --prepare-trial or separately human-authorized --start-trial; never automatically runs')
if __name__=='__main__':sys.exit(main())
