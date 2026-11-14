# coding: utf-8
"""Prepared one fixed real parameter forward, original case, zero optimizer updates."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e470_real_fixed_point_v2.py'
HELPER='assets/fixed_parameter_combination_e466_v1.py'
NS='logs/e470_real_fixed_point_20261020_v2';OUT=ROOT/NS
PREP='logs/e469_original_environment_20261020_v2'
SCOPE=PREP+'/next_one_GPU_fixed_parameter_forward_scope_v1.json'
STAGED_PLAN=PREP+'/prepared_real_fixed_point_execution_plan_v1.json'
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');require(len(raw)<24<<20,'Bounded one-point artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def arm(phase):
    c.framework_free();token=load('run_consumed_v1.json');require(os.getppid()==token['parent_pid'] and os.environ.get('E470_NONCE')==token['nonce'] and os.environ.get('E470_PHASE')==phase,'Original owned phase worker identity');require(c.snapshot(NS+'/execution_plan_v1.json')['binding']==token['execution_plan_binding'],'Original owned execution plan SHA');return load('execution_plan_v1.json')
_PHASE_FACTORY_CUSTODY={}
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
    return dict(os.environ,E470_NONCE=nonce,E470_PHASE=phase,
        CUDA_VISIBLE_DEVICES=c.UUID if phase=='GPU' else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')

def verify_worker_environment(phase):
    c.framework_free()
    contract=read(PREP+'/worker_environment_contract_v1.json')
    expected=contract['expected_'+phase]
    observed={key:os.environ.get(key) for key in expected}
    require(os.environ.get('E470_PHASE')==phase and bool(os.environ.get('E470_NONCE'))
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
    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Original no-grad evaluation only');calls[name]+=1;require(calls[name]<=800,'One fixed real point800 fields, no replay')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
    handles+=install_time_linear_bridges(model)
    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    before_probe=source_probe();started=time.monotonic();point_hash=None
    try:
        with _reparametrize_module(model,state,tie_weights=True,strict=True):
            point_hash=digest(model.state_dict());require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual original B1 at forward entry')
            with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                with torch.no_grad():result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,shape=(1,34,192),branch='cold_start',mode='normal',seed=protocol['case']['seed'],device=opt.device,before_forward=budget)
            raw={'fixed_candidate_committed':result['committed'].detach().cpu().numpy().copy()}
            for i,v in enumerate(result['outputs']):raw['fixed_candidate_window_'+str(i)]=v.detach().cpu().numpy().copy()
            for i,v in enumerate(result['prefix_history']):raw['fixed_candidate_prefix_'+str(i)]=v['gt'].detach().cpu().numpy().copy();raw['fixed_candidate_mask_'+str(i)]=v['outpainting_mask'].detach().cpu().numpy().copy()
            del result
            require(len(raw)==13 and set(raw)==set(archived_full) and all(v.shape==archived_full[k].shape and v.dtype==archived_full[k].dtype and np.isfinite(v).all() for k,v in raw.items()),'Full original13 actual candidate arrays before output capture')
            with (OUT/'finite_point_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
            capture=save('candidate_output_capture_v1.json',dict(status='UNADMITTED_FIXED_PARAMETER_OUTPUT_BEFORE_POST_FORWARD_HASHES',raw_binding=c.snapshot(NS+'/finite_point_outputs_v1.npz',budget)['binding'],point_state_hash_before=point_hash,construction_binding=construction_binding,admitted=False,training_authorized=False))
            require(digest(model.state_dict())==point_hash and digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual temporary point and B1 unchanged after no-grad rollout')
        torch.cuda.synchronize();require(source_probe()==before_probe and all(v.grad is None for n,v in params),'Full source values/options/RNG/objects/versions restored and no source gradients')
    finally:
        for handle in handles:handle.remove()
    require(calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'Exactly800 original full-case field calls for each network')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Every original consumed map identity unchanged')
    receipt=dict(status='COMPLETE_ONE_REAL_FIXED_PARAMETER_FORWARD_NO_QUALITY_ADMISSION',raw_binding=load('candidate_output_capture_v1.json')['raw_binding'],capture_binding=capture,construction_binding=construction_binding,candidate_binding=plan['candidate_binding'],CPU_readiness_binding=plan['CPU_readiness_binding'],original_anchor_hash=anchor_hash,point_state_hash=point_hash,state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,original_parameter_buffer_objects_and_versions_restored=True,execution_state_hash_restored=True,actual_counts=calls,forward_and_postcheck_seconds=time.monotonic()-started,GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),new_parameter_points=1,new_VJP_calls=0,new_JVP_calls=0,optimizer_updates=0,source_model_updates=0,candidate_checkpoints_written=0,verified_archived_anchor_reused=True,fresh_anchor_forward=False,prior_anchor_parity_binding=protocol['prior_anchor_parity_binding'],durable_capture_before_expensive_post_hashes=True,actual_maps_all_full_SHA_verified_by_construction=True,executed_original_sources=executed,quality='NOT_EVALUATED',training_authorized=False)
    del state,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget();save('GPU_worker_result_v1.json',receipt)

def cpu_worker():
    plan=arm('CPU');began=time.monotonic();gpu_out=load('GPU_owned_phase_outcome_v1.json');gpu=load('GPU_worker_result_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    require(not gpu_out['errors'] and closed(gpu_out['owned_cleanup']) and gpu['source_probe_restored'] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800),'Complete actual GPU capture and closed original GPU process before CPU phase')
    save('CPU_environment_before_framework_v1.json',verify_worker_environment('CPU'))
    physical=read(plan['physical_plan_binding']['path']);protocol=read(plan['original_runtime_protocol_binding']['path'])
    sys.addaudithook(lambda event,args:require(event!='subprocess.Popen','No child processes in CPU review'))
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-began<120,'ACTUAL_POINT_CPU_REVIEW_WALL_LIMIT');require(peak<2<<30,'ACTUAL_POINT_CPU_REVIEW_RSS');require(not (OUT/'STOP.json').exists(),'ACTUAL_POINT_CPU_STOP');require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'Fresh CPU review no model/trainer/CUDA initialization')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    require(c.snapshot(gpu['raw_binding']['path'],budget)['binding']==gpu['raw_binding']==load('candidate_output_capture_v1.json')['raw_binding'],'Actual durable13-array output unchanged through GPU restoration')
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    get=lambda k:read(physical['inputs'][k]['binding']['path'])
    raw=archive(gpu['raw_binding']['path']);old=archive(physical['inputs']['anchor_raw']['binding']['path']);old={k:v for k,v in old.items() if k.startswith('fixed_candidate_')}
    require(set(raw)==set(old) and len(raw)==13 and all(v.shape==old[k].shape and v.dtype==old[k].dtype and np.isfinite(v).all() for k,v in raw.items()),'Every actual original13 array complete and finite')
    require(not raw['fixed_candidate_prefix_0'].any() and not raw['fixed_candidate_mask_0'].any(),'Original empty initial history')
    for i in range(4):
        mask=raw['fixed_candidate_mask_'+str(i)];require(mask.tobytes()==old['fixed_candidate_mask_'+str(i)].tobytes(),'Original known-mask coordinates')
        require(np.array_equal(raw['fixed_candidate_window_'+str(i)][mask],raw['fixed_candidate_prefix_'+str(i)][mask]),'Actual known generated-history values retained')
        if i:require(np.array_equal(raw['fixed_candidate_prefix_'+str(i)][:,:20],raw['fixed_candidate_window_'+str(i-1)][:,10:30]),'All3 internal generated-history recurrences')
    committed=np.concatenate([raw['fixed_candidate_window_0'][:,:30]]+[raw['fixed_candidate_window_'+str(i)][:,20:30] for i in range(1,4)],axis=1)
    require(committed.tobytes()==raw['fixed_candidate_committed'].tobytes(),'Actual unique committed60-frame stitching')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.current28_native_gate_e375_v1 import evaluate
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    bank=archive(physical['inputs']['bank']['binding']['path']);B1=archive(physical['inputs']['raw_B1']['binding']['path'])['ordinary_B1'];anchor=old['fixed_candidate_committed'];y=raw['fixed_candidate_committed'];model=get('model')
    with torch.no_grad():
        native=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=B1),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,require)
        values=primitive_values(np,torch,y,bank,model,native['profiles']['fixed_candidate'],budget,require)
    guards=review_primitive_values(values,model);passed=bool(native['full_finite_gate_accepted'] and not guards['failed_physical_sides'] and guards['all_OR_passed'])
    proxy=archive(plan['physical_proxy_binding']['path'])['output_proxy_committed'];error=y-proxy
    details=save('actual_native_and_physical_all_original_gates_v1.json',dict(evidence_kind='ONE_REAL_FIXED_PARAMETER_NETWORK_POINT_ZERO_OPTIMIZER_UPDATES',raw_binding=gpu['raw_binding'],candidate_binding=plan['candidate_binding'],construction_binding=gpu['construction_binding'],native=native,physical=guards,all5985_actual_values=[dict(index=i,key=r['key'],value=values[i]) for i,r in enumerate(model['primitive_rows'])],actual_point_all_original_gates_passed=passed,output_proxy_comparison=dict(maximum_absolute_coordinate_difference=float(np.max(np.abs(error))),squared_coordinate_difference=float(np.sum(error*error)),includes_parameter_accumulation_and_addition_rounding=True,not_a_pure_network_Hessian_measurement=True),no_scientific_tolerance_relaxation=True,training_authorized=False,checkpoint_promotion_authorized=False))
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_REAL_FIXED_POINT_FULL_NATIVE_AND_PHYSICAL_CPU_REVIEW',details_binding=details,raw_binding=gpu['raw_binding'],actual_point_passed=passed,passed_native173=native['passed_original173_metrics'],passed_canonical42=native['passed_original42_regions'],passed_floor1440=native['passed_lower_floors'],physical_failed_sides=len(guards['failed_physical_sides']),OR_groups_passed=sum(v['passed'] for v in guards['OR_groups']),OR_alternatives=guards['OR_alternatives_checked'],CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,source_and_GPU_resources_restored_before_CPU=True,new_parameter_points=1,new_optimizer_updates=0,new_AD_calls=0,training_authorized=False))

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
    require(plan['owner_seconds']==2100 and plan['GPU_worker_seconds']==1800 and plan['GPU_watchdog_seconds']==1860 and plan['CPU_review_seconds']==120 and plan['field_cap']==800 and plan['maximum_new_parameter_points']==1,'Exact prepared single-point budgets and field cap')
    from assets.finalize_e431_screen23_v1 import closed
    previous=read(scope['CPU_readiness_outcome_binding']['path']);require(not previous['errors'] and closed(previous['owned_cleanup']),'Original full-map CPU readiness resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):require(c.snapshot(b['path'])['binding']==b,'Frozen actual-point scope')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)
    ready,inventory=resource_inventory(plan)
    if not ready:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_WORKER_NO_CASE_CONSUMED',inventory_binding=inventory)),flush=True);return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,maximum_candidates=1,automatic_retries=0));began=time.monotonic()
    GPU=owned_phase('GPU','--gpu-worker',1860,8<<30,nonce,began);CPU=None;errors=list(GPU['errors'])
    if not errors:
        if time.monotonic()-began>=1920:errors.append(dict(type='OwnerReserveStop',message='Original CPU review and cleanup reserve unavailable before owner2100'))
        else:CPU=owned_phase('CPU','--cpu-worker',150,2<<30,nonce,began);errors.extend(CPU['errors'])
    review=load('CPU_review_v1.json') if CPU is not None and not CPU['errors'] else None
    if time.monotonic()-began>=2100:errors.append(dict(type='OwnerWallStop',message='Owner2100 deadline exceeded; no scientific admission'))
    result=dict(status='COMPLETE_ONE_REAL_PARAMETER_POINT_AND_ORIGINAL_CPU_REVIEW' if not errors else 'STOP_ONE_REAL_PARAMETER_POINT_NO_AUTOMATIC_RETRY',errors=errors,owner_seconds=time.monotonic()-began,GPU_phase_binding=c.snapshot(NS+'/GPU_owned_phase_outcome_v1.json')['binding'],CPU_phase_binding=c.snapshot(NS+'/CPU_owned_phase_outcome_v1.json')['binding'] if CPU else None,actual_point_passed=review['actual_point_passed'] if review else None,new_parameter_points_attempted=1,optimizer_updates=0,training_authorized=False,checkpoint_promotion_authorized=False)
    save('actual_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],actual_point_passed=result['actual_point_passed'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Source preparation only; use an explicit prepared execution entry')
