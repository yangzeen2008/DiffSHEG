"""Unexecuted owned single same-point direction04 JVP, original zero-update case."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e497_same_point_direction04_v1.py'
HELPER='assets/fixed_parameter_combination_e466_v1.py'
NS='logs/e497_same_point_direction04_20261020';OUT=ROOT/NS
PREP='logs/e496_existing_direction04_preparation_20261020'
SCOPE=PREP+'/next_one_same_point_JVP_execution_scope_v1.json'
STAGED_PLAN=PREP+'/prepared_same_point_JVP_execution_plan_v1.json'
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify
_PHASE_FACTORY_CUSTODY={}

def read(path):return json.loads((ROOT/path).read_bytes())


def load(name):return read(NS+'/'+name)


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');require(len(raw)<24<<20,'Bounded one-point artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def arm(phase):
    c.framework_free();token=load('run_consumed_v1.json');require(os.getppid()==token['parent_pid'] and os.environ.get('E497_NONCE')==token['nonce'] and os.environ.get('E497_PHASE')==phase,'Original owned phase worker identity');require(c.snapshot(NS+'/execution_plan_v1.json')['binding']==token['execution_plan_binding'],'Original owned execution plan SHA');return load('execution_plan_v1.json')


def phase_job_helpers(phase):
    require(phase in ('GPU','CPU') and phase not in _PHASE_FACTORY_CUSTODY,
            'Each distinct phase gets one independent factory, no phase retry')
    qpc,unused,closer,support=c.helpers()
    source=read(PREP+'/worker_environment_contract_v1.json')['phase_job_factory_source']
    verify(source)
    factory=qpc.load_bound_module(source['binding'])
    _PHASE_FACTORY_CUSTODY[phase]=factory
    return qpc,factory,closer,support


def worker_environment(phase,nonce):
    require(phase in ('GPU','CPU'),'Only original GPU/CPU worker phases')
    return dict(os.environ,E497_NONCE=nonce,E497_PHASE=phase,
        CUDA_VISIBLE_DEVICES=c.UUID if phase=='GPU' else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')


def verify_worker_environment(phase):
    c.framework_free()
    contract=read(PREP+'/worker_environment_contract_v1.json')
    expected=contract['expected_'+phase]
    observed={key:os.environ.get(key) for key in expected}
    require(os.environ.get('E497_PHASE')==phase and bool(os.environ.get('E497_NONCE'))
            and observed==expected,'Original complete worker environment before framework import')
    return dict(phase=phase,environment=observed,frameworks_imported=False,
        CUBLAS_configuration_checked_before_any_Torch_import=True)


def gpu_worker():
    plan=arm('GPU');began=time.monotonic();protocol=read(plan['original_runtime_protocol_binding']['path']);catalog=read(plan['direction_catalog_binding']['path']);readiness=read(plan['CPU_readiness_binding']['path']);torch=None;peak=0
    save('GPU_environment_before_framework_v1.json',verify_worker_environment('GPU'))
    candidate=read(plan['candidate_binding']['path']);require(catalog['candidate_binding']==plan['candidate_binding'] and [v['coefficient'] for v in catalog['directions']]==candidate['coefficients'] and len(candidate['coefficients'])==23,'Only the unchanged reviewed E461 coefficient vector, no old point or repair')
    sys.addaudithook(lambda event,args:require(event!='subprocess.Popen','No child processes in original GPU worker'))
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import psutil
    proc=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-began<1800,'REAL_POINT_GPU_WORKER_WALL_LIMIT');require(peak<8<<30,'REAL_POINT_GPU_WORKER_HOST_RSS');require(not (OUT/'STOP.json').exists(),'REAL_POINT_STOP')
        require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Real point output32MiB')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<6<<30,'Original GPU allocated6GiB cap')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    require(not list(OUT.glob('candidate_output_capture_v1.json')),'No repeated GPU candidate capture')
    for row in protocol['materials']:
        if row['role'] in ('checkpoint','config','bank','raw_B1','anchor_raw','prior_anchor_parity'):verify({k:row[k] for k in ('binding','identity')},budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as real_torch
    torch=real_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and
            torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Actual bound CUDA')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(protocol['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    import random
    random.seed(144123);np.random.seed(144123);torch.manual_seed(144123);torch.cuda.manual_seed_all(144123)
    rows={s['binding']['path']:s for s in protocol['sources']};leaves={};executed=[]
    for package in ('models','datasets','utils','trainers'):
        require(package not in sys.modules,'Fresh real package')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    leaves['models.physical_current_reference']=protocol['reference_sources']['current_condition']
    leaves['models.physical_complete_reference']=protocol['reference_sources']['complete_condition']
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];verify(rows[path],budget);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            require(name in leaves and target is None,'Bound real leaves');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),
                submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from models.transformer import UniDiffuser as OriginalModel
    from models.physical_current_reference import UniDiffuser as CurrentReference
    from models.physical_complete_reference import UniDiffuser as CompleteReference
    from assets import probe_development_sampling_source_cost_v7 as hasher
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state,execution_state_hash
    from torch.utils.checkpoint import set_checkpoint_early_stop
    from torch.nn.utils.stateless import _reparametrize_module
    from utils.rollout_objectives import compute_rollout_objectives
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_B1'],allow_pickle=False) as z:
        archived=z['ordinary_B1'].copy();B1={name[10:]:z[name].copy() for name in z.files if name.startswith('buffer_B1_')}
    config=json.loads((ROOT/material['config']).read_bytes());source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Exact same actual E9')
    require(config['fm_expression_condition']=='x0' and config['fm_prefix_condition'],'Actual FM x0 and live known-prefix path')
    require(digest({n:torch.from_numpy(v) for n,v in B1.items()})==protocol['B1_hash'],'Every actual B1 buffer')
    with np.load(ROOT/material['anchor_raw'],allow_pickle=False) as z:archived_full={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    archived=archived_full['fixed_candidate_committed']
    opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
    opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1;opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(144123)
        model=CompleteReference(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True);del source;gc.collect();model.eval().double().cpu()
    before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Exact same Double E9 source before temporary inference')
    params=list(model.named_parameters());buffers=dict(model.named_buffers());objects={n:id(v) for n,v in params};buffer_objects={n:id(v) for n,v in buffers.items()}
    layout=[];offset=0
    for name,v in params:layout.append(dict(name=name,shape=list(v.shape),offset=offset,count=v.numel()));offset+=v.numel()
    candidate_review=catalog;require(offset==156042224 and len(params)==552 and len(buffers)==8 and layout==candidate_review['named_layout'],'Every original552 parameter name/shape/offset')
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141);features=case_features(bank,protocol['case'],opt,opt.device)

    from assets.fixed_parameter_combination_e466_v1 import stream_anchor_state_hash,stream_fixed_candidate_state,parameter_named_digest
    params_cpu=dict(params)
    expected_normalized=[read(b['path'])['rounded_normalized_named_digest'] for b in readiness['map_review_bindings']]
    anchor_hash=stream_anchor_state_hash(np=np,torch=torch,params_cpu=params_cpu,B1=B1,catalog=catalog,root=ROOT,budget=budget,require=require)
    require(anchor_hash==protocol['temporary_anchor_hash'],'All exact original functional E346 parameter and B1 bytes before any candidate')
    state,construction=stream_fixed_candidate_state(np=np,torch=torch,params_cpu=params_cpu,B1=B1,catalog=catalog,readiness=readiness,root=ROOT,device=opt.device,budget=budget,require=require,expected_normalized_digests=expected_normalized)
    require(parameter_named_digest(state=state,layout=layout,budget=budget)==construction['candidate_parameter_named_digest'],'Actual functional GPU candidate tensors equal streamed CPU construction bytes')
    require(digest({n:state[n] for n in buffers})==protocol['B1_hash'],'Original8 B1 buffers unchanged in functional candidate')
    construction_binding=save('fixed_parameter_construction_receipt_v1.json',construction)
    parity=read(protocol['prior_anchor_parity_binding']['path']);require(c.snapshot(protocol['prior_anchor_parity_binding']['path'],budget)['binding']==protocol['prior_anchor_parity_binding'] and parity['point']=='anchor_E346' and parity['temporary_point_state_hash']==anchor_hash and parity['original_source_restored'] and parity['original_objects_restored'],'Verified archived original anchor forward parity reused, no fresh anchor forward')
    from assets.same_point_direction04_jvp_e496_v1 import stream_existing_direction,run_same_point_direction
    direction,direction_receipt=stream_existing_direction(root=ROOT,np=np,torch=torch,device=opt.device,budget=budget,require=require,common=c)
    direction_binding=save('existing_direction04_materialization_v1.json',direction_receipt)
    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Original no reverse graph/eval JVP')
            calls[name]+=1;require(calls[name]<=800,'One full existing-direction JVP, no replay')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    before_probe=source_probe();point_hash=digest(state);capture_binding=None;started=time.monotonic()
    def on_capture(captured):
        nonlocal capture_binding
        primal,tangent,prefix=captured
        raw={**{'primal_'+n:t.numpy().copy() for n,t in primal.items()},**{'tangent_'+n:t.numpy().copy() for n,t in tangent.items()}}
        require(len(raw)==22 and all(np.isfinite(v).all() for v in raw.values()),'Complete actual22-array capture')
        with (OUT/'direction_primal_and_tangent_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
        capture_binding=save('direction_capture_v1.json',dict(status='UNADMITTED_CURRENT_POINT_JVP_CAPTURE',raw_binding=c.snapshot(NS+'/direction_primal_and_tangent_v1.npz',budget)['binding'],prefix_facts=prefix,admitted=False))
    try:
        result=run_same_point_direction(root=ROOT,model=model,sampler=sampler,features=features,primal_state=state,unit_parameter_direction=direction,direction_receipt=direction_receipt,device=opt.device,seed=protocol['case']['seed'],budget=budget,source_probe=source_probe,require=require,construction=construction,on_capture=on_capture)
    finally:
        for h in handles:h.remove()
    torch.cuda.synchronize()
    require(capture_binding is not None and result['all13_actual_E470_arrays_exact'] and calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'One complete same-point JVP and exact actual current primals')
    require(source_probe()==before_probe and digest(state)==point_hash and all(v.grad is None for n,v in params),'Source and temporary point fully restored/no source gradients')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All consumed map identities unchanged')
    receipt=dict(status='COMPLETE_ONE_SAME_E470_POINT_DIRECTION04_JVP_CAPTURE_NO_ADMISSION',raw_binding=load('direction_capture_v1.json')['raw_binding'],capture_binding=capture_binding,construction_binding=construction_binding,direction_binding=direction_binding,state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,temporary_point_hash=point_hash,temporary_point_unchanged=True,all13_actual_E470_arrays_exact=True,actual_counts=calls,actual_JVP_seconds=time.monotonic()-started,GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),new_unique_parameter_points=0,new_parameter_JVPs=1,new_VJP_calls=0,new_gradient_directions=0,optimizer_updates=0,quality='163/173_SAME_POINT_NOT_REEVALUATED',current_direction_admitted=False)
    del result,state,direction,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    save('GPU_worker_result_v1.json',receipt)

def cpu_worker():
    plan=arm('CPU');began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment('CPU'))
    physical=read(plan['physical_plan_binding']['path']);protocol=read(plan['original_runtime_protocol_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)
    phase=load('GPU_owned_phase_outcome_v1.json');from assets.finalize_e431_screen23_v1 import closed
    require(not phase['errors'] and phase['resources_closed'] and closed(phase['owned_cleanup']),'Actual GPU resources closed before CPU review')
    gpu=load('GPU_worker_result_v1.json')
    require(gpu['source_probe_restored'] and gpu['temporary_point_unchanged'] and gpu['all13_actual_E470_arrays_exact'] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800),'Complete actual current JVP and source restoration')
    for key in ('raw_binding','capture_binding','construction_binding','direction_binding'):require(c.snapshot(gpu[key]['path'])['binding']==gpu[key],'Actual saved worker artifact SHA')
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);require(time.monotonic()-began<120 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Current response CPU120 seconds/2GiB/STOP');require(not torch.cuda.is_initialized(),'No CUDA initialization in CPU review')
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    captured=archive(gpu['raw_binding']['path'])
    from assets.same_point_direction04_jvp_e496_v1 import load_reference,validate_capture
    reference=load_reference(root=ROOT,np=np,require=require)
    validate_capture(np=np,primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')},tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')},archived=reference,require=require)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.current_point_response_e496_v1 import review
    old=archive(physical['inputs']['arrays']['binding']['path'])
    details=review(np,torch,captured,archive(physical['inputs']['bank']['binding']['path']),read(physical['inputs']['model']['binding']['path']),read(plan['response_numeric_binding']['path']),read(plan['current_details_binding']['path']),old['native_plus'],old['primitive_response'],budget,require)
    b=save('current173_and5985_response_and_all_guards_v1.json',details)
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_CURRENT_POINT_DIRECTION04_CPU_REVIEW',details_binding=b,raw_binding=gpu['raw_binding'],current_direction_admitted=True,actual_point_passed=False,same_point_quality='163/173_UNCHANGED_REJECTED',native_responses=173,primitive_responses=5985,physical_sides=11970,OR_alternatives=13680,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,parameter_AD_calls=0,CPU_output_geometry_dual_levels=1,new_parameter_points=0,optimizer_updates=0))

def resource_inventory(plan):
    c.framework_free();result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);host_ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    import shutil
    disk=shutil.disk_usage(ROOT).free;parts=[s.strip() for s in result.stdout.strip().split(',')]
    free_mib=int(parts[2]) if len(parts)==3 and parts[2].isdigit() else -1
    ready=(result.returncode==0 and len(parts)==3 and parts[:2]==[c.UUID,c.GPU_NAME] and free_mib>=10240 and host_ok and memory.available>=16<<30 and disk>=2<<30)
    value=dict(status='RESOURCE_READY_BEFORE_GPU_CONSUMPTION' if ready else 'RESOURCE_NOT_READY_CASE_NOT_CONSUMED',nvidia_returncode=result.returncode,nvidia_stdout=result.stdout,nvidia_stderr=result.stderr,host_available_bytes=int(memory.available),disk_free_bytes=disk,ready=bool(ready),GPU_initialized=False,model_calls=0,actual_case_consumed=False)
    path=ROOT/PREP/('runtime_resource_inventory_'+uuid.uuid4().hex+'.json')
    with path.open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,separators=(',',':'))
    return ready,c.snapshot(str(path))['binding']


def owned_phase(phase,argument,wall,RSS,nonce,owner_started):
    unused,jobs,closer,support=phase_job_helpers(phase);job=proc=construction=cleanup=None;errors=[];began=time.monotonic();peak_members=peak_rss=0
    def budget():
        nonlocal peak_members,peak_rss
        require(time.monotonic()-owner_started<2100,'ONE_POINT_OWNER2100_WALL');require(time.monotonic()-began<wall,'ONE_POINT_PHASE_WALL');require(not (OUT/'STOP.json').exists(),'ONE_POINT_OWNER_STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak_members=max(peak_members,len(members));peak_rss=max(peak_rss,rss)
            require(len(members)<=1,'ONE_POINT_OWNED_MEMBER_COUNT');require(rss<RSS,'ONE_POINT_OWNED_RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(phase+'_stdout.txt')).open('xb') as stdout,(OUT/(phase+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),argument],cwd=ROOT,env=worker_environment(phase,nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        require(proc.returncode==0,'Owned '+phase+' worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'])
    if not closed:errors.append(dict(type='NativeCleanupFailure',message='Original '+phase+' Job/process handle closure not confirmed'))
    record=dict(status='COMPLETE_OWNED_'+phase+'_PHASE' if not errors else 'STOP_OWNED_'+phase+'_PHASE',errors=errors,owned_cleanup=cleanup,resources_closed=closed,phase_seconds=time.monotonic()-began,peak_member_count=peak_members,peak_RSS_bytes=peak_rss)
    save(phase+'_owned_phase_outcome_v1.json',record);return record


def run():
    c.framework_free();require(not OUT.exists(),'One fresh fixed-parameter actual attempt only');scope=read(SCOPE);plan=read(STAGED_PLAN)
    require(plan['owner_seconds']==2100 and plan['GPU_worker_seconds']==1800 and plan['GPU_watchdog_seconds']==1860 and plan['CPU_review_seconds']==120 and plan['field_cap']==800 and plan['maximum_new_parameter_points']==0 and plan['maximum_parameter_JVPs']==1,'Exact prepared single-point budgets and field cap')
    from assets.finalize_e431_screen23_v1 import closed
    previous=read(scope['CPU_readiness_outcome_binding']['path']);require(not previous['errors'] and closed(previous['owned_cleanup']),'Original full-map CPU readiness resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):require(c.snapshot(b['path'])['binding']==b,'Frozen actual-point scope')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)
    ready,inventory=resource_inventory(plan)
    if not ready:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_WORKER_NO_CASE_CONSUMED',inventory_binding=inventory)),flush=True);return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,maximum_existing_point_JVPs=1,automatic_retries=0));began=time.monotonic()
    GPU=owned_phase('GPU','--gpu-worker',1860,8<<30,nonce,began);CPU=None;errors=list(GPU['errors'])
    if not errors:
        if time.monotonic()-began>=1920:errors.append(dict(type='OwnerReserveStop',message='Original CPU review and cleanup reserve unavailable before owner2100'))
        else:CPU=owned_phase('CPU','--cpu-worker',150,2<<30,nonce,began);errors.extend(CPU['errors'])
    review=load('CPU_review_v1.json') if CPU is not None and not CPU['errors'] else None
    if time.monotonic()-began>=2100:errors.append(dict(type='OwnerWallStop',message='Owner2100 deadline exceeded; no scientific admission'))
    result=dict(status='COMPLETE_ONE_SAME_POINT_JVP_AND_CURRENT_CPU_REVIEW' if not errors else 'STOP_ONE_SAME_POINT_JVP_NO_AUTOMATIC_RETRY',errors=errors,owner_seconds=time.monotonic()-began,GPU_phase_binding=c.snapshot(NS+'/GPU_owned_phase_outcome_v1.json')['binding'],CPU_phase_binding=c.snapshot(NS+'/CPU_owned_phase_outcome_v1.json')['binding'] if CPU else None,actual_point_passed=review['actual_point_passed'] if review else None,new_unique_parameter_points=0,parameter_JVPs_attempted=1,optimizer_updates=0,training_authorized=False,checkpoint_promotion_authorized=False)
    save('actual_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],actual_point_passed=result['actual_point_passed'],errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Prepared one-case execution only')
