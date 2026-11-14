"""Future owned two-case common E521 direction1 JVP, never a training entry."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.two_case_native4_owned_runtime_e556_v1 import *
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
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    binary_boundary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[relative(n) for n in ('checkpoint_primal_and_seed_v1.npz','native4_parameter_gradients.bin')],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=require)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import psutil
    proc=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);require(time.monotonic()-began<WORK[phase],'REAL_POINT_GPU_WORKER_WALL_LIMIT');require(peak<8<<30,'REAL_POINT_GPU_WORKER_HOST_RSS');require(not (OUT/'STOP.json').exists(),'REAL_POINT_STOP')
        deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<2800<<20,'Two raw gradients and bounded metadata output')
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
    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    from assets.case_native4_parameter_vjp_e556_v1 import run as pullback
    result=pullback(root=ROOT,np=np,torch=torch,model=model,sampler=sampler,features=features,state=state,
        plan=dict(plan,device=opt.device),protocol=protocol,budget=budget,require=require,source_probe=source_probe,
        output=OUT/phase,save=save,digest=digest)
    require(all(t.grad is None for n,t in params) and digest(model.state_dict())==before,'Original source restored/no gradients')
    torch.cuda.synchronize();budget()
    raw_binding=c.snapshot(relative('checkpoint_primal_and_seed_v1.npz'),budget)['binding']
    map_row=c.snapshot(relative('native4_parameter_gradients.bin'),budget);map_row['named_digest']=result['gradient']['named_digest']
    require(map_row['binding']['sha256']==result['gradient']['raw_sha256'],'Full exported map hash independently read')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed original maps retain identities')
    receipt=dict(result,status='COMPLETE_ONE_CASE_NATIVE4_VJP_UNADMITTED',case_id=plan['case']['case_id'],
        raw_binding=raw_binding,map_row=map_row,construction_binding=construction_binding,capture_binding=c.snapshot(relative('checkpoint_capture_v1.json'),budget)['binding'],
        GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    del result,state,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    save('GPU_worker_result_v1.json',receipt)

def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    gpu=[require_phase_closed(name) for name in GPU_POINTS];directions=plan['review_directions']
    rows=[r['map_row'] for r in gpu]+[dict(d['raw_gradient'],named_digest=d['direction_raw_named_digest']) for d in directions]
    allowed=[r['binding']['path'] for r in rows]+[g['raw_binding']['path'] for g in gpu]+[s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]+[plan['native4_array_binding']['path']]
    from assets.native3_binary_boundary_e546_r2_v1 import install
    install(root=ROOT,inputs=allowed,outputs=[],denied=[x for x in plan['blocked_parameter_paths'] if x not in allowed],require=c.require)
    from assets.worker_platform_cache_e390_v1 import install as platform
    platform(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<900 and peak<2<<30 and 'torch' not in sys.modules,'Shared CPU900s/2GiB/no Torch')
    from assets.shared_native4_parameter_review_e556_v1 import stream,compare
    result=stream(root=ROOT,np=np,rows=rows,layout=plan['named_layout'],directions=directions,budget=budget,require=require,identity=c.identity,plain=c.plain)
    admitted=compare(result,read(plan['native4_seed_binding']['path']),require)
    with np.load(ROOT/plan['native4_array_binding']['path'],allow_pickle=False) as z:seeds={k:z[k].copy() for k in z.files}
    for index,(label,g) in enumerate(zip(('Scott','Wayne'),gpu)):
        with np.load(ROOT/g['raw_binding']['path'],allow_pickle=False) as z:actual={k:z[k].copy() for k in z.files}
        require(len(actual)==15,'13 reference arrays and2 detached seeds per actual case')
        for key in ('cotangent','independent_cotangent'):
            want=seeds[label+'_'+key];require(actual[key].dtype==want.dtype and actual[key].shape==want.shape and actual[key].tobytes()==want.tobytes(),'Own case actual detached output seed byte exact')
        with np.load(ROOT/plan['case_specs'][index]['fixed_primal_reference_binding']['path'],allow_pickle=False) as z:
            for key in z.files:
                a=actual['primal_'+key[len('fixed_candidate_'):]];b=z[key]
                require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'All26 actual E521 checkpoint arrays byte exact')
    budget();details=save('stable_five_map_shared_review_v1.json',result)
    save('CPU_review_v1.json',dict(status='PASS_TWO_CASE_VJPS_THREE_ADJOINTS_AND_ROUNDED_SHARED_GRADIENT',details_binding=details,
        **admitted,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_AD_calls=0,optimizer_updates=0))

if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Explicit prepared two-case VJP entry only')
