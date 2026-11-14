"""Future owned reference-first two-case current-gradient JVP, never a training entry."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.retained_Scott_runtime_e568_v1 import *
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify
def gpu_worker():
    phase=role();require(phase in GPU_POINTS,'Original three actual GPU roles');plan=arm(phase);point=GPU_POINTS[phase];began=time.monotonic();protocol=read(plan['original_runtime_protocol_binding']['path']);catalog=read(plan['direction_catalog_binding']['path']);readiness=read(plan['CPU_readiness_binding']['path']);torch=None;peak=0
    save('GPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    candidate=read(plan['candidate_binding']['path']);require(catalog['candidate_binding']==plan['candidate_binding'] and [v['coefficient'] for v in catalog['directions']]==candidate['coefficients'] and len(candidate['coefficients'])==23,'Only the unchanged reviewed E461 coefficient vector, no old point or repair')
    forbidden={str((ROOT/x).resolve()).casefold() for x in plan['GPU_forbidden_scoring_and_old_outputs']}
    def input_audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No GPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'GPU cannot open new scoring GT or old generated outputs')
    sys.addaudithook(input_audit)
    reference=require_reference_closed()
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    binary_boundary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[relative('direction_primal_and_tangent_v1.npz')],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=require)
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
    require(not list((OUT/phase).glob('direction_capture_v1.json')),'No repeated GPU candidate capture')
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
    require(set(bank)==set(plan['generation_field_keys']),'Strict GT-free generation view')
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
    from assets.retained_Scott_direction_e568_v1 import stream_current_direction,run_same_point_direction
    direction,direction_receipt=stream_current_direction(root=ROOT,np=np,torch=torch,device=opt.device,budget=budget,require=require,common=c,reference=reference)
    direction_binding=save('current_gradient_direction_materialization_v1.json',direction_receipt)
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
        with (OUT/phase/'direction_primal_and_tangent_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
        capture_binding=save('direction_capture_v1.json',dict(status='UNADMITTED_CURRENT_POINT_JVP_CAPTURE',raw_binding=c.snapshot(relative('direction_primal_and_tangent_v1.npz'),budget)['binding'],prefix_facts=prefix,admitted=False))
    try:
        result=run_same_point_direction(root=ROOT,case_id=plan['case']['case_id'],model=model,sampler=sampler,features=features,primal_state=state,unit_parameter_direction=direction,direction_receipt=direction_receipt,device=opt.device,seed=plan['case']['seed'],budget=budget,source_probe=source_probe,require=require,construction=construction,on_capture=on_capture,reference=reference)
    finally:
        for h in handles:h.remove()
    torch.cuda.synchronize()
    require(capture_binding is not None and result['all13_actual_E521_arrays_exact'] and calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'One complete same-point JVP and exact actual current primals')
    require(source_probe()==before_probe and digest(state)==point_hash and all(v.grad is None for n,v in params),'Source and temporary point fully restored/no source gradients')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All consumed map identities unchanged')
    receipt=dict(status='COMPLETE_ONE_CURRENT_GRADIENT_JVP_NO_ADMISSION',case_id=plan['case']['case_id'],raw_binding=load('direction_capture_v1.json')['raw_binding'],capture_binding=capture_binding,construction_binding=construction_binding,direction_binding=direction_binding,state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,temporary_point_hash=point_hash,temporary_point_unchanged=True,all13_actual_E521_arrays_exact=True,actual_counts=calls,actual_JVP_seconds=time.monotonic()-started,GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),new_unique_parameter_points=0,new_parameter_JVPs=1,new_VJP_calls=0,new_gradient_directions=1,optimizer_updates=0,quality='CASE_SAVED_VALUE_RECHECK_REQUIRED',current_direction_admitted=False)
    del result,state,direction,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    save('GPU_worker_result_v1.json',receipt)


def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    gpu_phase=phase.replace('_CPU','_GPU');gpu=require_phase_closed(gpu_phase)
    blocked={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No CPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'No CPU model/checkpoint/map reads')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<120 and peak<2<<30 and not torch.cuda.is_initialized(),'CPU120s/2GiB/no CUDA')
    def arrays(b):
        binding_check(b,budget)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.retained_Scott_direction_e568_v1 import load_reference,validate_capture
    captured=arrays(gpu['raw_binding']);reference=load_reference(root=ROOT,np=np,require=require,case_id=plan['case']['case_id'])
    validate_capture(np=np,primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')},tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')},archived=reference,require=require)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(plan['original_runtime_protocol_binding']['path']),budget)
    from assets.case_response_e530_v1 import review
    spec=plan['case_specs'][CASE_INDEX[phase]];case=read(plan['joint_contract_binding']['path'])['cases'][CASE_INDEX[phase]]
    saved=read(case['saved_native_values_binding']['path']);native=saved['native']['profiles']['fixed_candidate'] if 'native' in saved else saved['native_profile']
    values=[r['value'] for r in saved['all5985_actual_values']] if 'all5985_actual_values' in saved else saved['primitive_values']
    result=review(np,torch,captured,arrays(spec['scoring_only_inputs_binding']),case,read(plan['physical_template_binding']['path']),read(spec['native_expression_context_binding']['path']),read(plan['response_numeric_binding']['path']),native,values,budget,require)
    from assets.retained_Scott_reference_e568_v1 import review_native4
    with np.load(ROOT/plan['native4_array_binding']['path'],allow_pickle=False) as z:q_arrays={k:z[k].copy() for k in z.files}
    result['current_native4_adjoint']=review_native4(np=np,captured=captured,q_arrays=q_arrays,
        seed=read(plan['native4_seed_binding']['path']),packet=read(plan['native4_design_binding']['path'])['cases'][CASE_INDEX[phase]],
        response=result,reference=require_reference_closed(),numeric=plan['native4_numerical_rules'],require=require,case_index=CASE_INDEX[phase])
    from assets.retained_Scott_reference_e568_v1 import review_mixed5
    result['current_mixed5_response']=review_mixed5(np=np,captured=captured,q_arrays=arrays(plan['mixed5_array_binding']),
        seed=read(plan['mixed5_seed_binding']['path']),packet=read(plan['mixed5_design_binding']['path'])['cases'][CASE_INDEX[phase]],
        response=result,bank=arrays(spec['scoring_only_inputs_binding']),numeric=plan['mixed5_numeric_rules'],
        proof=read(plan['mixed5_proof_binding']['path']),require=require,budget=budget,case_index=CASE_INDEX[phase])
    result['status']='COMPLETE_ONE_CASE_CURRENT_GRADIENT_RESPONSE'
    b=save('case173_and5985_directional_response_v1.json',result)
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_CASE_CURRENT_DIRECTION01_CPU_RESPONSE',case_id=case['case_id'],details_binding=b,raw_binding=gpu['raw_binding'],response_admitted=True,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CPU_output_geometry_dual_levels=1,new_network_AD_calls=0,new_parameter_points=0,optimizer_updates=0))


def reference_worker():
    phase=role();require(phase=='REFERENCE_CPU','Only first reference phase');plan=arm(phase)
    save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase));began=time.monotonic()
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    paths=[r['binding']['path'] for r in plan['reference_gradient_rows']]
    binary_boundary(root=ROOT,inputs=paths,outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p not in paths],require=require)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<WORK[phase] and peak<2<<30 and 'torch' not in sys.modules,'Reference420s/2GiB/no Torch')
    from assets.retained_Scott_reference_e568_v1 import stream_reference
    reference=stream_reference(root=ROOT,np=np,rows=plan['reference_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer'],budget=budget,require=require,identity=c.identity,plain=c.plain)
    prior=read(plan['prior_shared_review_binding']['path'])
    for i,key in enumerate(('Scott_norm2','Wayne_norm2')):
        require(abs(reference['source_squared_norms'][i]-prior['products'][key])<=reference['source_norm_arithmetic_allowances'][i]+prior['arithmetic_allowances'][key],'Original old case norm reconciled')
    require(abs(reference['source_cross']-prior['products']['cross'])<=reference['source_cross_arithmetic_allowance']+prior['arithmetic_allowances']['cross'],'Original cross reconciled')
    rb=save('actual_full_stable_current_gradient_reference_v1.json',reference);budget()
    save('reference_worker_result_v1.json',dict(status='COMPLETE_FULL_REFERENCE_BEFORE_ANY_GPU',reference_binding=rb,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_AD_calls=0,new_parameter_direction_file_exports=0))

if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--reference-worker']:reference_worker()
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Explicit prepared two-case direction entry only')
