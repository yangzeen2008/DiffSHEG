# coding: utf-8
"""One future fresh three-method cross-clip case, no training or refit."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.triplet_runtime_e524_v1 import *
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify

def gpu_worker():
    phase=role();require(phase in GPU_POINTS,'Original three actual GPU roles');plan=arm(phase);point=GPU_POINTS[phase];began=time.monotonic();protocol=read(plan['original_runtime_protocol_binding']['path']);catalog=read(plan['direction_catalog_binding']['path']);readiness=read(plan['CPU_readiness_binding']['path']);torch=None;peak=0
    save('GPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    if point=='fixed_E521':require_reference_handoff(plan)
    candidate=read(plan['candidate_binding']['path']);require(catalog['candidate_binding']==plan['candidate_binding'] and [v['coefficient'] for v in catalog['directions']]==candidate['coefficients'] and len(candidate['coefficients'])==23,'Only the unchanged reviewed E461 coefficient vector, no old point or repair')
    forbidden={str((ROOT/x).resolve()).casefold() for x in plan['GPU_forbidden_scoring_and_old_outputs']}
    def input_audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No GPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'GPU cannot open new scoring GT or old generated outputs')
    sys.addaudithook(input_audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import psutil
    proc=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-began<WORK[phase],'REAL_POINT_GPU_WORKER_WALL_LIMIT');require(peak<8<<30,'REAL_POINT_GPU_WORKER_HOST_RSS');require(not (OUT/'STOP.json').exists(),'REAL_POINT_STOP')
        deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<64<<20,'Whole triplet64MiB output cap')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<6<<30,'Original GPU allocated6GiB cap')
    for row in plan['sources']+plan['protected']:verify(row,budget)
    for binding in plan['GPU_input_bindings']:binding_check(binding,budget)
    require(not list((OUT/phase).glob('candidate_output_capture_v1.json')),'No repeated GPU candidate capture')
    for row in protocol['materials']:
        if row['role'] in ('checkpoint','config','raw_B1'):verify({k:row[k] for k in ('binding','identity')},budget)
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
    with np.load(ROOT/plan['generation_inputs_binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    require(set(bank)=={'audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std'},'Strict GT-free generation view')
    with np.load(ROOT/material['raw_B1'],allow_pickle=False) as z:
        B1={name[10:]:z[name].copy() for name in z.files if name.startswith('buffer_B1_')}
    config=json.loads((ROOT/material['config']).read_bytes());source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Exact same actual E9')
    require(config['fm_expression_condition']=='x0' and config['fm_prefix_condition'],'Actual FM x0 and live known-prefix path')
    require(digest({n:torch.from_numpy(v) for n,v in B1.items()})==protocol['B1_hash'],'Every actual B1 buffer')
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
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141);features=case_features(bank,plan['case'],opt,opt.device)

    from assets.fixed_triplet_state_e524_v1 import construct
    state,construction=construct(point=point,np=np,torch=torch,params_cpu=dict(params),B1=B1,catalog=catalog,
        readiness=readiness,root=ROOT,device=opt.device,budget=budget,require=require,plan=plan,read=read)
    construction_binding=save('fixed_parameter_construction_receipt_v1.json',construction)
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
            point_hash=digest(model.state_dict());require(point_hash==plan['expected_point_state_hashes'][point],'Exact original data-independent full state before new-case inference');require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual original B1 at forward entry')
            with isolated_model_state(model,seed=plan['case']['seed'],training=False,device=opt.device):
                with torch.no_grad():result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,shape=(1,34,192),branch='cold_start',mode='normal',seed=plan['case']['seed'],device=opt.device,before_forward=budget)
            raw={'fixed_candidate_committed':result['committed'].detach().cpu().numpy().copy()}
            for i,v in enumerate(result['outputs']):raw['fixed_candidate_window_'+str(i)]=v.detach().cpu().numpy().copy()
            for i,v in enumerate(result['prefix_history']):raw['fixed_candidate_prefix_'+str(i)]=v['gt'].detach().cpu().numpy().copy();raw['fixed_candidate_mask_'+str(i)]=v['outpainting_mask'].detach().cpu().numpy().copy()
            del result
            require(len(raw)==13 and raw['fixed_candidate_committed'].shape==(1,60,192) and all(np.isfinite(v).all() for v in raw.values()),'Complete fresh13-array capture, no archived prediction reuse')
            with (OUT/phase/'finite_point_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
            capture=save('candidate_output_capture_v1.json',dict(status='UNADMITTED_FIXED_PARAMETER_OUTPUT_BEFORE_POST_FORWARD_HASHES',raw_binding=c.snapshot(relative('finite_point_outputs_v1.npz'),budget)['binding'],point_state_hash_before=point_hash,construction_binding=construction_binding,admitted=False,training_authorized=False))
            require(digest(model.state_dict())==point_hash and digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual temporary point and B1 unchanged after no-grad rollout')
        torch.cuda.synchronize();require(source_probe()==before_probe and all(v.grad is None for n,v in params),'Full source values/options/RNG/objects/versions restored and no source gradients')
    finally:
        for handle in handles:handle.remove()
    require(calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'Exactly800 original full-case field calls for each network')
    for row in plan['sources']+plan['protected']:verify(row,budget)
    if point=='fixed_E521':
        for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Every original consumed map identity unchanged')
    receipt=dict(status='COMPLETE_ONE_REAL_FIXED_PARAMETER_FORWARD_NO_QUALITY_ADMISSION',raw_binding=load('candidate_output_capture_v1.json')['raw_binding'],capture_binding=capture,construction_binding=construction_binding,candidate_binding=plan['point_definition_bindings'][point],CPU_readiness_binding=plan['CPU_readiness_binding'],point_state_hash=point_hash,state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,original_parameter_buffer_objects_and_versions_restored=True,execution_state_hash_restored=True,actual_counts=calls,forward_and_postcheck_seconds=time.monotonic()-started,GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),existing_parameter_state_reconstructions=1,new_unique_parameter_definitions=0,new_VJP_calls=0,new_JVP_calls=0,optimizer_updates=0,source_model_updates=0,candidate_checkpoints_written=0,verified_archived_prediction_reused=False,fresh_case_forward=True,point=point,case_id=plan['case']['case_id'],durable_capture_before_expensive_post_hashes=True,actual_maps_all_full_SHA_verified_by_construction=True,executed_original_sources=executed,quality='NOT_EVALUATED',training_authorized=False)
    del state,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget();save('GPU_worker_result_v1.json',receipt)

if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Explicit prepared first-case entry only')
