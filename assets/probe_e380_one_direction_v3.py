"""One future authorized real E346 forward-AD direction. --prepare is CPU only."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e380_one_direction_v3.py'
ADAPTER='assets/directional_response_forward_ad_e380_v1.py'
REVIEW='assets/audit_e380_one_direction_v3.py'
START='assets/start_e380_one_direction_v3.py'
COORD='logs/run_e380_one_direction_pipeline_20261018_v3.py'
NS='logs/e380_one_direction_preparation_20261018_v3';OUT=ROOT/NS
SCOPE='ONE_E380_E346_FORWARD_AD_DIRECTION_AND_CPU_600_SECONDS'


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
    from assets import development_sampling_qpc_contract_e305_v1 as qpc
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
    require(shutil.disk_usage(ROOT).free>=2<<30,'Fresh disk2GiB available')
    return dict(gpu_inventory=result.stdout.decode(),free_host_bytes=m.available,free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh unconsumed single-direction protocol')
    prior=read('logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json')
    old=read('logs/e375_current28_fixed_point_20261018/protocol_v1.json')
    need_path='logs/e379_directional_response_feasibility_20261018_v2/next_one_direction_executor_preparation_requirements_v1.json'
    need=read(need_path);require(need['no_GPU_model_AD_or_solve_execution_authorized'],'CPU execution preparation only')
    mat={r['role']:r for r in prior['materials']}
    materials=[mat[k] for k in ('checkpoint','config','bank','raw_B1','anchor_raw',
        'quality_requirements','native_intervals','quality_reference','full_floors','finite_contract','quality_coverage')]
    materials+=[r for r in old['materials'] if r['role']=='anchor_delta']
    manifest_path='logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json'
    manifest=read(manifest_path);map_row=read('logs/e374_current28_candidate_20261018/materialization_plan_v1.json')['big_files'][0]
    require(map_row['binding']==manifest['current20_maps'][0]['binding'] and len(manifest['named_layout'])==552
        and manifest['current28_metrics'][0]==need['original_first_basis_metric'],'First existing basis direction only, no norm-based selection')
    materials.append(dict(role='direction',**clean_row(map_row)))
    materials.append(dict(role='prior_CPU_technical_stop',**snapshot('logs/e380_one_direction_preparation_20261018/prepared_review_v1.json')))
    materials.append(dict(role='prior_actual_pre_worker_stop',**snapshot('logs/e380_one_direction_preparation_20261018_v2/actual_outcome_v1.json')))
    materials.append(dict(role='prior_actual_stop_exit_review',**snapshot('logs/e380_one_direction_preparation_20261018_v2/post_stop_physical_inventory_and_exit_review_v1.json')))
    for role,path in [('manifest',manifest_path),('requirements',need_path),
        ('normal_spec',need['adjoint_spec_binding']['path']),
        ('normals','logs/e348_derivative_acquisition_20261018/E346_same_anchor20_output_normals_v1.npz'),
        ('source_audit','logs/e379_directional_response_feasibility_20261018_v2/source_API_and_unexecuted_adapter_review_v1.json'),
        ('native_gate_receipt','logs/e376_saved_anchor_fixed_point_20261018/native_gate_preflight_v1.json')]:
        materials.append(dict(role=role,**snapshot(path)))
    sources=list(prior['sources'])
    added=[SOURCE,ADAPTER,REVIEW,START,COORD,'assets/one_direction_data_e380_v1.py',
        'assets/probe_e376_saved_anchor_fixed_point_v1.py','assets/audit_e379_directional_response_feasibility_v2.py']
    audit=read('logs/e379_directional_response_feasibility_20261018_v2/CPU_audit_plan_v1.json')
    by_path={r['binding']['path']:r for r in sources+audit['sources']+[snapshot(x) for x in added]}
    sources=list(by_path.values())
    for row in sources+prior['protected']:verify(row)
    for row in materials:
        require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'Stable original material identity')
        if row['binding']['bytes']<4<<20:verify(clean_row(row))
    OUT.mkdir()
    protocol=dict(status='PREPARED_E380_ONE_DIRECTION_CPU_ONLY_NO_ACTUAL_EXECUTION',sources=sources,materials=materials,protected=prior['protected'],
        reference_sources=prior['reference_sources'],case=prior['case'],seed=prior['seed'],
        B1_hash=prior['B1_hash'],derived_encoder_hash=prior['derived_encoder_hash'],temporary_anchor_hash=prior['temporary_anchor_hash'],
        actual_parameter_dtype='torch.float64',direction_index=0,direction_metric=need['original_first_basis_metric'],
        direction_raw_squared_norm=manifest['current20_Gram'][0][0],direction_raw_norm=math.sqrt(manifest['current20_Gram'][0][0]),
        direction_named_digest=manifest['current20_maps'][0]['named_digest'],
        owner_seconds=600,whole_case_seconds=600,worker_seconds=480,watchdog_seconds=500,CPU_seconds=80,cleanup_reserve_seconds=20,
        host_rss_bytes=8<<30,cuda_allocated_bytes=10<<30,CPU_RSS_bytes=2<<30,
        export_bytes=32<<20,reserve_bytes=1<<20,map_export_bytes=0,guard_output_scan_period_seconds=.1,
        field_cap=800,expected_actual_field_calls=800,expected_raw_arrays=22,expected_primal_arrays=13,expected_tangent_arrays=9,
        parameter_directions=1,parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,optimizer_updates=0,model_parameter_updates=0,
        # Numerical AD consistency only: no changes to any scientific metric cap.
        adjoint_abs_tolerance=1e-10,adjoint_rel_tolerance=1e-7,dot_abs_tolerance=1e-12,dot_rel_tolerance=1e-10,
        scientific_tolerance=0,exact_primal_raw_byte_parity_required=True,
        adjoint_tolerance_rule='abs(observed-expected)<=1e-10+1e-7*abs(expected); all28, no post-run relaxation. This is numerical AD agreement, never a quality-cap tolerance.',
        authorization_required_before_run=True,all_other_batches_authorized=False,automatic_retries=0,
        physical_preflight='DEFERRED_UNTIL_SEPARATELY_ACCEPTED_ACTUAL_CASE',
        capture_before_post_hash_and_source_probe=True,incomplete_or_failed_capture_never_admitted=True,
        actual_runtime_and_memory_unknown=True,budget_is_hard_stop_not_a_completion_prediction=True,
        no_rerun_anchor_no_separate_primal_forward=True,no_finite_difference_or_solve=True,
        all173_42_1440_upper_preserved=True,training_authorized=False,sealed_holdout_authorized=False,
        prior_actual_attempt_stopped_before_worker=True,prior_actual_attempt_not_retried=True,actual_inventory_saved_before_guard=True,uncreated_resources_not_misreported_as_leaked=True,
        prospective_scope='Future separately accepted maximum600sec total: one original current20 first unit direction, one complete four-window RK4/50 forward-AD trajectory800 fields; no checkpoint/no reverse graph. Includes all source/input hashing, setup, full-state and RNG/options/objects restoration, immediate unadmitted22-array capture, CPU exact13-primal and all28-adjoint review and original resource cleanup. Stop without retry if unsupported, timeout, memory, mismatch or missing derivative. No second direction, candidate, solve or training.')
    b=save('protocol_v1.json',protocol)
    cp=save('CPU_review_plan_v1.json',dict(source_binding=snapshot(REVIEW)['binding'],protocol_binding=b,CPU_seconds=80,
        CPU_RSS_bytes=2<<30,latest_owner_second=580,preflight_seconds=60,preflight_parent_seconds=80,
        preflight_scope='Read and full-SHA stream real existing direction/anchor plus frozen inputs; verify552 names/norm and archived20 normals/560 expectations. AST/safety checks only for actual model/AD branches; no model construction/calls or AD.',training_authorized=False))
    print(json.dumps(dict(status=protocol['status'],binding=b,CPU_plan_binding=cp,GPU_started=False)),flush=True)


def check(protocol, *, verify_sources=True, budget=lambda:None):
    if verify_sources:
        for row in protocol['sources']:verify(row,budget)
    require(protocol['direction_index']==0 and protocol['parameter_directions']==1 and protocol['field_cap']==800
        and protocol['owner_seconds']==600 and protocol['worker_seconds']==480 and protocol['watchdog_seconds']==500
        and protocol['CPU_seconds']==80 and protocol['parameter_VJPs']==0 and protocol['new_parameter_points']==0
        and protocol['expected_raw_arrays']==22 and protocol['optimizer_updates']==0,'One fixed direction, shared600 seconds, zero updates/points')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol,verify_sources=False)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single actual direction, no retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']==SCOPE and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding']
        and authorization['direct_human_reply_confirmed'] is True,'Separate actual human case authorization; CPU preparation does not authorize GPU')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();pipeline=load('pipeline_deadline_v1.json');d=pipeline['descriptor']
    require(pipeline['protocol_binding']==authorization['protocol_binding'] and os.getppid()==d['owner_pid'],'Original coordinator owns total clock before inventory/setup')
    began=time.monotonic();last=qpc.require_domain(d,clock.sample());job=proc=construction=cleanup=None;errors=[];result=None
    def budget():
        nonlocal last
        tick=qpc.require_domain(d,clock.sample());require(last<=tick<d['owner_start_tick']+480*d['frequency_hz'],'GPU parent shared480 phase');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if job is not None:
            members=job.members();require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<protocol['host_rss_bytes'],'Actual child RSS/process cap')
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'],'Output cap')
    try:
        budget();inventory=resource_preflight();budget()
        save('run_consumed_v1.json',dict(parent_pid=os.getpid(),descriptor=d,attempt=1,automatic_retries=0,inventory=inventory))
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
        command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker']
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=4)
            save('request_v1.json',dict(worker_pid=proc.pid,parent_pid=os.getpid(),command=command,descriptor=d,
                case_start_sample=clock.sample(),case_deadline_tick=d['owner_start_tick']+480*d['frequency_hz'],protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        require(proc.returncode==0,'Actual direction worker completion')
        result=load('worker_result_v1.json');require(result['status']=='COMPLETE_ONE_E380_DIRECTION_CAPTURE_NO_ADMISSION','Actual capture and restoration completed')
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
    status='COMPLETE_ONE_E380_DIRECTION_CAPTURE_NO_ADMISSION' if not errors else 'E380_ONE_DIRECTION_STOP_NO_RETRY'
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
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if tick>=next_scan:
            require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'],'Actual22-array/metadata cap')
            next_scan=tick+int(.1*request['descriptor']['frequency_hz'])
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=protocol['cuda_allocated_bytes'],'Actual CUDA hard allocated cap')
    for row in protocol['sources']+protocol['protected']:verify(row,budget)
    # Full SHA for original maps happens during their single named streaming pass below.
    for row in protocol['materials']:
        if row['role'] not in ('anchor_delta','direction'):verify(clean_row(row),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    import torch as real_torch
    torch=real_torch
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
    from assets.one_direction_data_e380_v1 import stream
    from assets.directional_response_forward_ad_e380_v1 import run_one_direction
    material_rows={r['role']:r for r in protocol['materials']}
    state={name:torch.from_numpy(value).to(opt.device) for name,value in B1.items()};direction={}
    params_by_name=dict(params)
    def anchor_tensor(item,value):state[item['name']]=(params_by_name[item['name']].detach()+torch.from_numpy(value)).to(opt.device)
    anchor_input=stream(material_rows['anchor_delta'],layout,np,ROOT,common,budget,consume=anchor_tensor)
    def direction_tensor(item,value):direction[item['name']]=torch.from_numpy(value/protocol['direction_raw_norm']).to(opt.device)
    direction_input=stream(material_rows['direction'],layout,np,ROOT,common,budget,consume=direction_tensor,named_digest=protocol['direction_named_digest'])
    require(math.isclose(direction_input['squared_norm'],protocol['direction_raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12),'Actual complete direction norm, fixed normalization')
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
            authorized_case=dict(explicit_human_case_authorized=True,scope='ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE',parameter_directions_authorized=1),on_capture=on_capture)
    finally:
        for h in handles:h.remove()
    torch.cuda.synchronize();end=clock.sample()
    require(capture_binding is not None and calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'One actual trajectory, all800 network calls and durable raw output')
    require(source_probe()==before_probe and digest(state)==protocol['temporary_anchor_hash'] and all(v.grad is None for n,v in params),'Original source/restoration and temporary E346 unchanged')
    for row in protocol['sources']+protocol['protected']:verify(row,budget)
    for row in protocol['materials']:require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'All consumed original input identities stable')
    receipt=dict(status='COMPLETE_ONE_E380_DIRECTION_CAPTURE_NO_ADMISSION',pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,direction_input=direction_input,named_layout=layout,
        state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,
        temporary_E346_and_B1_restored=True,original_parameter_and_buffer_objects_and_versions_restored=True,
        durable_capture_before_post_hash=True,actual_forward_AD_seconds=(end['tick']-start['tick'])/end['frequency_hz'],
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        parameter_directions=1,parameter_VJPs=0,optimizer_updates=0,new_parameter_points=0,quality='NOT_REEVALUATED',executed_sources=executed,
        real_JVP_not_admitted_until_independent_CPU_and_coordinator_pass=True,training_authorized=False)
    del result,state,direction,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    print(json.dumps(dict(status=receipt['status'],binding=save('worker_result_v1.json',receipt))),flush=True)
    return 0


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_NO_ACTUAL_MODEL_OR_GPU')
