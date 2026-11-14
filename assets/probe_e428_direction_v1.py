"""One future authorized real E346 forward-AD direction. --prepare is CPU only."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e428_direction_v1.py'
ADAPTER='assets/directional_response_forward_ad_e428_v1.py'
REVIEW='assets/audit_e428_direction_v1.py'
START='assets/start_e428_direction_v1.py'
COORD='logs/run_e428_direction_pipeline_20261018_v1.py'
BATCH_NS='logs/e428_reference_first_direction23_preparation_20261018'
DIRECTION_INDEX=22
NS=BATCH_NS;OUT=ROOT/NS
SCOPE='ONE_E428_REFERENCE_FIRST_DIRECTION_AND_CPU_TOTAL_2100_SECONDS'


def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) if OUT.exists() else 0
def map_bytes():return 0
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Output32MiB including metadata and capture')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def helpers():
    from assets import development_sampling_qpc_contract_e414_v1 as qpc
    unused,jobs,closer,support=common.helpers()
    return qpc,jobs,closer,support
def clean_row(row):return {k:row[k] for k in ('binding','identity')}


def resource_preflight():
    import ctypes,shutil,subprocess
    result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],capture_output=True,timeout=10)
    import datetime
    save('resource_inventory_before_worker_v1.json',dict(status='ACTUAL_RESOURCE_INVENTORY_BEFORE_INNER_JOB_OR_WORKER',
        observed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=result.returncode,
        stdout=result.stdout.decode('utf8',errors='replace'),stderr=result.stderr.decode('utf8',errors='replace'),
        required_free_MiB=10240,required_UUID=UUID,required_device_name=GPU_NAME,model_calls=0))
    row=result.stdout.decode().strip().split(',');require(result.returncode==0 and [x.strip() for x in row[:2]]==[UUID,GPU_NAME]
        and len(row)==3 and int(row[2])>=10240,'Fresh exact original GPU with10GiB free')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) and m.available>=16<<30,'Fresh host16GiB available')
    require(shutil.disk_usage(ROOT).free>=16<<30,'Fresh disk16GiB available')
    return dict(gpu_inventory=result.stdout.decode(),free_host_bytes=m.available,free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    raise RuntimeError('Only the frozen batch CPU builder prepares case protocols; no standalone prepare')


def check(protocol, *, verify_sources=True, budget=lambda:None):
    if verify_sources:
        for row in protocol['sources']:verify(row,budget)
    require(protocol['direction_index']==DIRECTION_INDEX and DIRECTION_INDEX==22 and protocol['direction_sign']==-1 and protocol['parameter_directions']==1 and protocol['field_cap']==800
        and protocol['owner_seconds']==2100 and protocol['worker_seconds']==480 and protocol['watchdog_seconds']==500
        and protocol['CPU_seconds']==240 and protocol['parameter_VJPs']==0 and protocol['new_parameter_points']==0
        and protocol['expected_raw_arrays']==22 and protocol['optimizer_updates']==0,'One fixed direction, shared2100 seconds, zero updates/points')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol,verify_sources=False)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single actual direction, no retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']==SCOPE and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding']
        and authorization['direct_human_reply_confirmed'] is True,'Separate actual human case authorization; CPU preparation does not authorize GPU')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();pipeline=load('pipeline_deadline_v1.json');d=pipeline['descriptor']
    require(pipeline['protocol_binding']==authorization['protocol_binding'] and os.getppid()==d['owner_pid'],'Original coordinator owns total clock before inventory/setup')
    phase=load('GPU_phase_deadline_v1.json');reference=load('stable_parameter_reference_v1.json')
    require(phase['descriptor']==d and phase['reference_binding']==snapshot(NS+'/stable_parameter_reference_v1.json')['binding'] and reference['status']=='PASS_E428_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP' and reference['raw_JVP_not_observed'],'Actual frozen parameter references before GPU')
    gpu_deadline=phase['supervisor_deadline_tick']
    began=time.monotonic();last=qpc.require_domain(d,clock.sample());job=proc=construction=cleanup=None;errors=[];result=None
    def budget():
        nonlocal last
        tick=qpc.require_domain(d,clock.sample());require(last<=tick<gpu_deadline,'GPU parent phase-relative480 within owner1780');last=tick
        require(not (OUT/'STOP.json').exists() and not (ROOT/BATCH_NS/'STOP.json').exists(),'Owned STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values())
            if not (len(members)<=1 and rss<protocol['host_rss_bytes']):
                save('actual_child_resource_guard_stop_facts_v1.json',dict(members=members,process_count=len(members),RSS_bytes=rss,
                    maximum_processes=1,RSS_limit_bytes=protocol['host_rss_bytes'],worker_pid=None if proc is None else proc.pid,
                    process_count_limit_failed=len(members)>1,RSS_limit_failed=rss>=protocol['host_rss_bytes'],sample=clock.sample(),
                    guard_thresholds_unchanged=True,automatic_retries=0))
                require(False,'Actual child RSS/process cap: '+json.dumps(dict(process_count=len(members),RSS_bytes=rss)))
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'],'Output cap')
    try:
        budget();inventory=resource_preflight();budget()
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_before_worker_v1.json',dict(actual_metadata=collect(),descriptor=d))
        budget()
        save('run_consumed_v1.json',dict(parent_pid=os.getpid(),descriptor=d,attempt=1,automatic_retries=0,inventory=inventory))
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
        command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker']
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=4)
            save('request_v1.json',dict(worker_pid=proc.pid,parent_pid=os.getpid(),command=command,descriptor=d,
                platform_metadata_binding=snapshot(NS+'/platform_metadata_before_worker_v1.json')['binding'],case_start_sample=clock.sample(),case_deadline_tick=gpu_deadline,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        require(proc.returncode==0,'Actual direction worker completion')
        result=load('worker_result_v1.json');require(result['status']=='COMPLETE_ONE_E428_DIRECTION_CAPTURE_NO_ADMISSION','Actual capture and restoration completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if job is not None or proc is not None or construction is not None:
            if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:
                errors.append(dict(type='CleanupIncomplete',message='Actual worker handle/Job must physically close'))
        else:
            require(not (OUT/'request_v1.json').exists(), 'No worker request if no inner resource construction was attempted')
    status='COMPLETE_ONE_E428_DIRECTION_CAPTURE_NO_ADMISSION' if not errors else 'E428_ONE_DIRECTION_STOP_NO_RETRY'
    b=save('actual_outcome_v1.json',dict(status=status,result=result,errors=errors,owned_cleanup=cleanup,
        inner_resources_never_constructed=(job is None and proc is None and construction is None),outer_elapsed_seconds=time.monotonic()-began,new_parameter_points=0,parameter_VJPs=0,optimizer_updates=0,quality='NOT_REEVALUATED',training_authorized=False))
    print(json.dumps(dict(status=status,binding=b,errors=errors)),flush=True);return int(bool(errors))


def worker():
    protocol=load('protocol_v1.json');check(protocol,verify_sources=False);request=load('request_v1.json')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and sys.argv==request['command'][6:],'Actual owned worker identity/args')
    require(snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Exact worker protocol')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None;next_scan=0
    def budget():
        nonlocal last,next_scan
        tick=qpc.require_domain(request['descriptor'],clock.sample());require(last<=tick<request['case_deadline_tick'],'Actual worker original shared480 deadline');last=tick
        require(not (OUT/'STOP.json').exists() and not (ROOT/BATCH_NS/'STOP.json').exists(),'Owned STOP')
        if tick>=next_scan:
            require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'],'Actual22-array/metadata cap')
            next_scan=tick+int(.1*request['descriptor']['frequency_hz'])
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=protocol['cuda_allocated_bytes'],'Actual CUDA hard allocated cap')
    save('worker_entry_before_input_hashes_v1.json',dict(worker_pid=os.getpid(),native_birth_100ns=common.native_birth()[0],sample=clock.sample(),CUDA_not_imported=True,model_calls=0))
    for row in protocol['sources']+protocol['protected']:verify(row,budget)
    # Full SHA for original maps happens during their single named streaming pass below.
    for row in protocol['materials']:
        if row['role'] not in ('anchor_delta','direction'):verify(clean_row(row),budget)
    save('worker_inputs_verified_before_CUDA_v1.json',dict(worker_pid=os.getpid(),sample=clock.sample(),CUDA_not_imported=True,model_calls=0))
    from assets.worker_platform_cache_e390_v1 import install
    require(snapshot(NS+'/platform_metadata_before_worker_v1.json',budget)['binding']==request['platform_metadata_binding'],'Original owned parent platform metadata binding')
    platform_fact=install(load('platform_metadata_before_worker_v1.json')['actual_metadata'],require)
    save('worker_actual_platform_cache_v1.json',platform_fact)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    import torch as real_torch
    torch=real_torch
    save('worker_imports_before_CUDA_checks_v1.json',dict(worker_pid=os.getpid(),sample=clock.sample(),CUDA_initialized=torch.cuda.is_initialized(),model_calls=0))
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1
        and torch.cuda.get_device_name(0)==GPU_NAME,'Exact actual CUDA runtime/device')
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
    entry=execution_state_hash(model,opt.device);params=list(model.named_parameters());buffers=dict(model.named_buffers());objects={n:id(v) for n,v in params};buffer_objects={n:id(v) for n,v in buffers.items()}
    layout=[];offset=0
    for name,v in params:layout.append(dict(name=name,shape=list(v.shape),offset=offset,count=v.numel()));offset+=v.numel()
    manifest=read(material['manifest']);require(offset==156042224 and len(params)==552 and len(buffers)==8 and layout==manifest['named_layout'],'Every original552 parameter name/shape/offset')
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141);features=case_features(bank,protocol['case'],opt,opt.device)
    from assets.one_direction_data_e384_v1 import stream
    from assets.directional_response_forward_ad_e428_v1 import run_one_direction
    material_rows={r['role']:r for r in protocol['materials']}
    state={name:torch.from_numpy(value).to(opt.device) for name,value in B1.items()};direction={}
    params_by_name=dict(params)
    def anchor_tensor(item,value):state[item['name']]=(params_by_name[item['name']].detach()+torch.from_numpy(value)).to(opt.device)
    anchor_input=stream(material_rows['anchor_delta'],layout,np,ROOT,common,budget,consume=anchor_tensor)
    from assets.reference_first_direction_e428_v1 import Materializer
    signed=Materializer(np=np,torch=torch,device=opt.device,protocol=protocol,require=require)
    direction_input=stream(material_rows['direction'],layout,np,ROOT,common,budget,consume=signed.consume,named_digest=protocol['direction_named_digest'])
    require(math.isclose(direction_input['squared_norm'],protocol['direction_raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12),'Actual complete source gradient norm, fixed normalization')
    direction=signed.direction;signed_receipt=signed.receipt()
    reference=load('stable_parameter_reference_v1.json')
    require(signed_receipt['rounded_direction_named_digest']==reference['rounded_direction_named_digest'],'Actual CPU/GPU same rounded direction names/shapes/bytes')
    require(abs(signed_receipt['actual_g_dot_constructed_d']-reference['new_composite_adjoint'])<=1e-12+1e-10*abs(reference['new_composite_adjoint']),'Actual self pairing versus frozen stable reference')
    signed_binding=save('signed_direction_materialization_v1.json',dict(**signed_receipt,source_gradient_full_SHA_and_named_digest=direction_input))
    require(digest(state)==protocol['temporary_anchor_hash'] and digest({n:state[n] for n in buffers})==protocol['B1_hash'],'Exact complete original E346 and B1, no new parameter point')
    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Eval and no reverse graph')
            calls[name]+=1;require(calls[name]<=800,'Exactly one direction and no replay')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),
            parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},
            parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    before_probe=source_probe();capture_binding=None
    def on_capture(captured):
        nonlocal capture_binding
        primal,tangent,prefix=captured
        raw={**{'primal_'+n:t.numpy().copy() for n,t in primal.items()},**{'tangent_'+n:t.numpy().copy() for n,t in tangent.items()}}
        require(len(raw)==22 and all(np.isfinite(v).all() for v in raw.values()),'Complete finite22 arrays before capture')
        require(export_bytes()+sum(v.nbytes for v in raw.values())+protocol['reserve_bytes']<protocol['export_bytes'],'Known raw capture bytes')
        budget()
        with (OUT/'direction_primal_and_tangent_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
        capture_binding=snapshot(NS+'/direction_primal_and_tangent_v1.npz',budget)['binding']
        save('direction_capture_v1.json',dict(status='UNADMITTED_ACTUAL_CAPTURE_PENDING_RESTORATION_AND_ALL28_REVIEW',raw_binding=capture_binding,
            primal_arrays=13,tangent_arrays=9,prefix_facts=prefix,admitted=False,training_authorized=False))
    torch.cuda.synchronize();start=clock.sample()
    try:
        result=run_one_direction(model=model,sampler=sampler,features=features,primal_state=state,unit_parameter_direction=direction,
            device=opt.device,seed=protocol['case']['seed'],budget=budget,source_probe=source_probe,require=require,
            authorized_case=dict(explicit_human_case_authorized=True,scope='ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD',parameter_directions_authorized=1),on_capture=on_capture)
    finally:
        for h in handles:h.remove()
    torch.cuda.synchronize();end=clock.sample()
    require(capture_binding is not None and calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'One actual trajectory, all800 network calls and durable raw output')
    require(source_probe()==before_probe and digest(state)==protocol['temporary_anchor_hash'] and all(v.grad is None for n,v in params),'Original source/restoration and temporary E346 unchanged')
    for row in protocol['sources']+protocol['protected']:verify(row,budget)
    for row in protocol['materials']:require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'All consumed original input identities stable')
    receipt=dict(status='COMPLETE_ONE_E428_DIRECTION_CAPTURE_NO_ADMISSION',pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        reference_binding=snapshot(NS+'/stable_parameter_reference_v1.json')['binding'],actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,direction_input=direction_input,named_layout=layout,signed_direction_binding=signed_binding,
        state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,
        temporary_E346_and_B1_restored=True,original_parameter_and_buffer_objects_and_versions_restored=True,
        durable_capture_before_post_hash=True,actual_forward_AD_seconds=(end['tick']-start['tick'])/end['frequency_hz'],
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        parameter_directions=1,parameter_VJPs=0,optimizer_updates=0,new_parameter_points=0,quality='NOT_REEVALUATED',executed_sources=executed,
        real_JVP_not_admitted_until_independent_CPU_and_coordinator_pass=True,training_authorized=False)
    del result,state,direction,signed,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    print(json.dumps(dict(status=receipt['status'],binding=save('worker_result_v1.json',receipt))),flush=True)
    return 0


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_NO_ACTUAL_MODEL_OR_GPU')
