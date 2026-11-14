# -*- coding: utf-8 -*-
"""True full self-history40+20 live weighted reference, nine VJPs, zero updates."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e281_live_self_history_full_weighted_reference_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e281_live_self_history_full_weighted_reference_v1.py'
PLAN='logs/e280_live_self_history_cost_20261014/next_self_history_full_live_reference_design_v1.json'
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER


def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']


def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) if OUT.exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())


def helpers():
    unused,jobs,closer,support=common.helpers()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    return qpc,jobs,closer,support


def prepare():
    import ctypes,subprocess
    common.framework_free();require(not OUT.exists(),'Fresh full self-history reference namespace')
    plan=json.loads((ROOT/PLAN).read_bytes());require(snapshot(plan['parent_binding']['path'])['binding']==plan['parent_binding'],'Reviewed real self-cost binding')
    require(plan['field_cap']==9200 and plan['parameter_VJPs']==9 and plan['original_case']['mode']=='self_history' and plan['coefficient']==.125,'Exact original self-history reference scope')
    prev=json.loads((ROOT/'logs/e280_live_self_history_cost_20261014/protocol_v1.json').read_bytes());materials=prev['materials']
    for row in prev['sources']+prev['protected']+materials:verify(dict(binding=row['binding'],identity=row['identity']))
    components=['gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk']
    files=set(common.HELPERS)|{SOURCE,'assets/development_sampling_owned_clock_e279_v1.py','assets/development_sampling_qpc_contract_e279_v1.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py'}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Bounded byte-bound source closure')
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')];require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Original physical GPU8GiB free')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)),'Actual host physical memory preflight')
    require(memory.available>=plan['required_free_host_bytes'],'At least16GiB host free before8GiB tree budget')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for folder in ['logs/e280_live_self_history_cost_20261014','logs/e279_live_cold_full_weighted_reference_20261014_r2','logs/e279_clock_revision_preflight_20261014'] for x in sorted((ROOT/folder).iterdir()) if x.is_file()]
    OUT.mkdir()
    cost=json.loads((ROOT/'logs/e280_live_self_history_cost_20261014/worker_self_history_result.json').read_bytes())
    save('protocol_v1.json',dict(status='FROZEN_TRUE_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['self_history'],original_case=plan['original_case'],seed=144123,input_shape=[1,34,192],full_commit_shape=[1,40,192],entry_history_shape=[1,20,192],
        coefficient=.125,engineering_only=True,VJP_order=['joint']+components,components=components,parameter_VJPs=9,field_cap=9200,
        gradient_atol=1e-6,gradient_rtol=1e-4,reference_order='Original8 unweighted live scalar VJPs, same-order CPUdouble alpha-add; rawsamples before weighting',
        owner_seconds=plan['proposed_owner_seconds'],worker_seconds=plan['proposed_worker_seconds'],watchdog_seconds=plan['proposed_watchdog_seconds'],
        host_rss_bytes=plan['proposed_host_rss_bytes'],cuda_allocated_bytes=plan['proposed_cuda_allocated_bytes'],export_bytes=plan['proposed_output_bytes'],reserve_bytes=1<<20,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,derived_float64_encoder_sha256=prev['derived_float64_encoder_sha256'],sampler=prev['sampler'],losses=prev['losses'],
        full_live_within_unit_history_gradient=True,archive_cotangents_not_used=True,grad_phase_contract=prev['grad_phase_contract'],history_contract=cost['history_contract'],
        fixed_sample_indices='Unique floor(k*(numel-1)/7), k0..7 per parameter for joint8components/reference',
        previous_full_live_output_binding=cost['raw_binding'],previous_joint_digest=cost['gradient_digest'],
        budget_review=dict(two_CPU_full_maps_bytes=plan['two_full_CPU_double_maps_bytes'],measured_cold9VJP_peak_RSS=plan['measured_cold9VJP_peak_RSS_bytes'],free_host_before=memory.available,self_9VJP_projection_seconds=plan['estimated_full_reference_owner_seconds'],no_automatic_time_extension=True),
        optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,quality='NOT_EVALUATED',independent_review=False,original_float32_gate='0/2 unchanged',
        new_float64_reference_case='self_history only; previous cold reference passed',preflight_GPU=inventory.stdout.decode(),native_clock_revision='Existing byte-bound E2791200 schema, fixed new descriptor only, legacy900 unchanged',
        native_clock_preflight_binding=snapshot('logs/e279_clock_revision_preflight_20261014/result_v1.json')['binding']))
    save('implementation_review_v1.json',dict(status='AUTHOR_READY_BOUNDED_REAL_FULL_SELF_HISTORY_WEIGHTED_REFERENCE',independent_review=False,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],
        actual_fields='1000 normal+1000 initial checkpoint+9*800 active-only replay=9200',history='Actual warm0 detached outsidegraph; all internal3 histories fullgrad; no warm backward',
        storage='Two CPUdouble full maps, streamed unweighted8 VJPs/reference, all10 fixed sample vectors exported',stopping='Native owned Job, fixed QPC1200/worker1080/watchdog1105,STOP,8GiB RSS/6GiB CUDA/32MiB output, physical Popen close',authorization='Direct continuation of proposed local full self-history9VJP zero-update diagnostic; no training'))
    print('PREPARED_E281_TRUE_FULL_SELF_HISTORY_WEIGHTED_REFERENCE')


def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['self_history'] and p['optimizer_updates']==0,'Exact bounded diagnostic')


def run():
    import subprocess
    common.framework_free();p=load('protocol_v1.json');check(p)
    require(not (OUT/'run_consumed_v1.json').exists(),'One execution, no automatic retry')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_sec=common.native_birth()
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
                result=load(f'worker_{case}_result.json');require(result['status']=='COMPLETE_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE' and result['case']==case,'Complete real pair result')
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
    status='COMPLETE_ONE_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE' if not errors and len(results)==1 else 'FAIL_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=0,training_authorized=False,
        complete_RK4_graph_gradient_gates='0/2 unchanged',full_live_self_history_reference_cases=len(results),quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(case):
    p=load('protocol_v1.json');check(p);request=load(f'request_{case}.json')
    require(case in p['order'] and os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'],'Original direct worker identity')
    require(sys.argv==request['command'][6:] and snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Exact worker args/protocol')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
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
    model_module=importlib.import_module('models.transformer')
    flow_module=importlib.import_module('models.flow_matching');prefix_module=importlib.import_module('utils.prefix_conditioning')
    from torch.utils import checkpoint as cp
    from assets import probe_development_sampling_source_cost_v7 as hasher
    material={x['role']:x['binding']['path'] for x in p['materials']}
    import gc
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges,actual_full_unit_objectives
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_stage0 import run_stage0_rollout
    opt=types.SimpleNamespace(**json.loads((ROOT/material['config']).read_bytes()))
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.visualize_unify_x0_step=0
    opt.fm_solver='rk4';opt.fm_sample_steps=50;opt.fm_transition_blend=0;opt.fm_rotation_speed_limit_deg=0.;opt.fm_rotation_smoothing_strength=0.;opt.batch_size=1
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hasher.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Full actual source E9 encoder')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(True);model.to(opt.device).eval()
    original_dtypes={n:v.dtype for n,v in model.state_dict().items()};model.double()
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==p['derived_float64_encoder_sha256'],'Same actual double network')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    case_row=p['original_case'];require(case_row['source_index']==0 and case_row['window_indices']==[1,2,3,4] and case_row['score_relative_frames']==[30,70] and case_row['entry_history_relative_frames']==[10,30] and case_row['warmup_window_indices']==[0],'Full original self-history case')
    field=ActualFloat64Field(model);diffusion=OriginalNoise64Flow(opt);diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    features=case_features(bank,case_row,opt,opt.device);require(len(features)==5,'Full warm0+four active original condition windows')
    cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone();modes={n:m.training for n,m in field.named_modules()}
    flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);parameters=list(model.named_parameters())
    calls=dict(joint=0,audio=0,expression=0,gesture=0);phase='ordinary';traces={s:[] for s in ['ordinary','checkpoint']+p['VJP_order']};time_features={};feature_calls={};hooks=[];records=[];stage_start=dict(calls);grad_traces={s:[] for s in traces};prefix_grad_traces={s:[] for s in traces};prefix_known_traces={s:[] for s in traces}
    def observer(name):
        def hook(module,args):
            budget();index=calls[name]-stage_start[name];expected_grad=(phase in p['VJP_order'] or phase=='checkpoint' and index>=200)
            require(not module.training and torch.is_grad_enabled()==expected_grad,'Exact warm/active eval gradient phase');calls[name]+=1;require(calls[name]<=p['field_cap'],'Actual full field cap')
        return hook
    for n,m in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(m.register_forward_pre_hook(observer(n)))
    def trace(module,args,kwargs):
        budget();require(kwargs['timesteps'].dtype==torch.float32,'Original sampler float32 timestep factory');traces[phase].append(float(kwargs['timesteps'].detach().cpu().item()));grad_traces[phase].append(torch.is_grad_enabled());prefix_grad_traces[phase].append(kwargs['y']['gt'].requires_grad);prefix_known_traces[phase].append(int(kwargs['y']['outpainting_mask'].all(-1).sum()))
    hooks.append(field.register_forward_pre_hook(trace,with_kwargs=True))
    def observe_feature(name,value):
        budget();feature_calls[name]=feature_calls.get(name,0)+1
        digest=hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest();time_features.setdefault(name,{}).setdefault(phase,[]).append(digest)
    hooks+=install_time_linear_bridges(model,observe_feature)
    def timed(label,action):
        nonlocal stage_start
        stage_start=dict(calls)
        budget();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample();prior=dict(calls)
        value=action();torch.cuda.synchronize();end=clock.sample();budget();delta={n:calls[n]-prior[n] for n in calls}
        require(all(v==(800 if phase in p['VJP_order'] else 1000) for v in delta.values()),'Actual200warm+800active forward, active800 replay per stage')
        row=dict(stage=label,seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_counts=delta,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved());records.append(row)
        print(json.dumps(row),flush=True);return value
    with torch.no_grad():ordinary=timed('full_ordinary_RK4_50',lambda:run_stage0_rollout(diffusion,field,features,shape=(1,34,192),branch='self_history',mode='normal',seed=p['seed'],device=opt.device,before_forward=budget))
    ordinary_loss=actual_full_unit_objectives(ordinary,bank,case_row);normal_output=ordinary['committed'].detach().cpu().numpy().copy()
    normal_warm=ordinary['warmup_output'].detach().cpu().numpy().copy();normal_history=ordinary['prefix_history'][0]['gt'][:,:20].detach().cpu().numpy().copy()
    normal_losses={n:float(v) for n,v in ordinary_loss['losses'].items()};del ordinary,ordinary_loss;gc.collect();torch.cuda.empty_cache()
    phase='checkpoint'
    with cp.set_checkpoint_early_stop(False):
        result=timed('full_checkpoint_RK4_50',lambda:run_stage0_rollout(diffusion,field,features,shape=(1,34,192),branch='self_history',mode='checkpoint',seed=p['seed'],device=opt.device,before_forward=budget))
        objective=actual_full_unit_objectives(result,bank,case_row)
    generated=result['committed'].detach().cpu().numpy().copy();require(generated.shape==(1,40,192) and generated.dtype==np.float64 and np.isfinite(generated).all(),'Actual new full40 self-history trajectory')
    require(generated.tobytes()==normal_output.tobytes(),'Complete real full40 ordinary/checkpoint byte parity')
    losses={n:float(v.detach()) for n,v in objective['losses'].items()};require(losses==normal_losses,'All8 new real objective scalar parity')
    require(traces['ordinary']==traces['checkpoint'] and len(traces['ordinary'])==1000,'Full actual RK4 time sequence parity')
    require(len(result['prefix_history'])==4 and not result['prefix_history'][0]['gt'].requires_grad and all(x['gt'].dtype==torch.float64 and x['gt'].requires_grad for x in result['prefix_history'][1:]),'All internal20-frame histories double/full-gradient connected')
    require(result['warmup_output'].dtype==torch.float64 and not result['warmup_output'].requires_grad and result['warmup_output'].grad_fn is None,'Actual34-frame warmup outsidegraph/detached')
    warm=result['warmup_output'].detach().cpu().numpy().copy();history=result['prefix_history'][0]['gt'][:,:20].detach().cpu().numpy().copy()
    require(warm.shape==(1,34,192) and history.shape==(1,20,192) and warm.tobytes()==normal_warm.tobytes() and history.tobytes()==normal_history.tobytes(),'Full actual warm and entry20 paired byte parity')
    require(history.tobytes()==warm[:,10:30].copy().tobytes(),'Original entry history from actual warm10:30, no lookahead reuse')
    require(result['source_window_indices']==[0,1,2,3,4] and result['window_seeds']==list(range(p['seed'],p['seed']+5)) and result['commit_slices']==[(20,30)]*4,'Original physical seeds and active four10-frame commit ownership')
    joint=None
    for loss in objective['losses'].values():joint=loss*p['coefficient'] if joint is None else joint+loss*p['coefficient']
    require(bool(torch.isfinite(joint)) and joint.requires_grad,'Real new full live joint objective')
    joint_value=float(joint.detach());joint_scalar=joint
    order=p['VJP_order'];require(tuple(objective['losses'])==tuple(p['components']),'Original8 actual scalar order')
    joint=[None]*len(parameters);reference=[None]*len(parameters);sample_meta=[];samples={n:[] for n in order+['reference']};digests={};component_presence=[];offset=0
    for i,label in enumerate(order):
        phase=label;scalar=joint_scalar if label=='joint' else objective['losses'][label]
        gradients=timed('live_parameter_VJP_'+label,lambda:torch.autograd.grad(scalar,[v for n,v in parameters],retain_graph=i<len(order)-1,allow_unused=True))
        digest=hashlib.sha256();connected=nonzero=0;cursor=0
        for j,((name,param),g) in enumerate(zip(parameters,gradients)):
            budget();value=None if g is None else g.detach().cpu()
            require(value is None or value.dtype==torch.float64 and bool(torch.isfinite(value).all()),'Actual finite live parameter VJP: '+name)
            digest.update(name.encode());digest.update(str(tuple(param.shape)).encode());digest.update(b'None' if value is None else memoryview(value.numpy()).cast('B'))
            connected+=value is not None;nonzero+=value is not None and bool(torch.count_nonzero(value))
            if value is not None:
                indices=sorted(set(k*(param.numel()-1)//7 for k in range(8)))
                if label=='joint':sample_meta.append(dict(name=name,shape=list(param.shape),start=offset,count=len(indices),indices=indices));offset+=len(indices)
                else:
                    entry=sample_meta[cursor];require(entry['name']==name and entry['shape']==list(param.shape) and entry['indices']==indices,'Fixed raw sample correspondence for every live component')
                samples[label].append(value.numpy().reshape(-1)[indices].copy());cursor+=1
            if label=='joint':joint[j]=value
            else:
                require((value is None)==(joint[j] is None),'All live joint/component gradient topology')
                if value is not None:
                    # Take unweighted sample/hash above, then stream CPU reference.
                    if reference[j] is None:reference[j]=value.mul_(p['coefficient'])
                    else:reference[j].add_(value,alpha=p['coefficient'])
            del value
        digests[label]=digest.hexdigest()
        require(connected==len(parameters)==552 and cursor==len(sample_meta),'Every real live VJP covers all552 parameters')
        if label=='joint':require(digests[label]==p['previous_joint_digest'],'Complete new joint gradient byte digest reproduces E280 live result')
        else:component_presence.append(dict(component=label,connected=connected,nonzero=nonzero,gradient_digest=digests[label]))
        del gradients;require(all(v.grad is None for n,v in parameters),'Functional gradients only');gc.collect();torch.cuda.empty_cache();budget()
    comparisons=[];refdigest=hashlib.sha256()
    for (name,param),a,b in zip(parameters,joint,reference):
        require(a is not None and b is not None,'Full live reference/joint present')
        af=a.numpy().reshape(-1);bf=b.numpy().reshape(-1);over=different=nonzero_a=nonzero_b=0;maximum=al2=bl2=dl2=dot=0.;examples=[]
        for start in range(0,len(af),262144):
            budget();aa=af[start:start+262144];bb=bf[start:start+262144];delta=aa-bb;diff=np.abs(delta);bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(bb)
            over+=int(np.count_nonzero(bad));different+=int(np.count_nonzero(aa!=bb));maximum=max(maximum,float(diff.max()))
            al2+=float(np.dot(aa,aa));bl2+=float(np.dot(bb,bb));dl2+=float(np.dot(delta,delta));dot+=float(np.dot(aa,bb));nonzero_a+=int(np.count_nonzero(aa));nonzero_b+=int(np.count_nonzero(bb))
            if len(examples)<3:
                for idx in np.flatnonzero(bad)[:3-len(examples)]:examples.append(dict(flat_index=start+int(idx),joint=float(aa[idx]),reference=float(bb[idx]),abs_diff=float(diff[idx]),allowed=float(p['gradient_atol']+p['gradient_rtol']*abs(bb[idx]))))
        comparisons.append(dict(name=name,shape=list(param.shape),coordinates=param.numel(),joint_None=False,reference_None=False,over_tolerance=over,different_coordinates=different,
            max_abs_diff=maximum,joint_L2=al2**.5,reference_L2=bl2**.5,diff_L2=dl2**.5,dot_product=dot,joint_nonzero=nonzero_a,reference_nonzero=nonzero_b,first_failures=examples))
        refdigest.update(name.encode());refdigest.update(str(tuple(param.shape)).encode());refdigest.update(memoryview(b.numpy()).cast('B'))
        indices=sorted(set(k*(param.numel()-1)//7 for k in range(8)));samples['reference'].append(b.numpy().reshape(-1)[indices].copy())
    digests['reference']=refdigest.hexdigest()
    jnorm=sum(x['joint_L2']**2 for x in comparisons)**.5;rnorm=sum(x['reference_L2']**2 for x in comparisons)**.5;dnorm=sum(x['diff_L2']**2 for x in comparisons)**.5;dot=sum(x['dot_product'] for x in comparisons)
    summary=dict(parameter_tensors=len(comparisons),parameter_coordinates=sum(v.numel() for n,v in parameters),over_tolerance_coordinates=sum(x['over_tolerance'] for x in comparisons),
        over_tolerance_parameters=sum(x['over_tolerance']>0 for x in comparisons),different_coordinates=sum(x['different_coordinates'] for x in comparisons),topology_failures=0,
        max_abs_diff=max(x['max_abs_diff'] for x in comparisons),joint_L2=jnorm,reference_L2=rnorm,difference_L2=dnorm,dot_product=dot,
        cosine=None if jnorm*rnorm==0 else dot/(jnorm*rnorm),relative_difference_L2=None if rnorm==0 else dnorm/rnorm)
    require(len(comparisons)==552 and summary['parameter_coordinates']==156042224,'All actual full parameter coordinates compared')
    require(calls==dict(joint=9200,audio=9200,expression=9200,gesture=9200) and all(x==9200 for x in feature_calls.values()),'All9200 real full fields/timefeatures')
    require(len(records)==11 and all(traces[label]==traces['checkpoint'][200:][::-1] for label in order),'All9 complete original800 replay timepoints')
    for name,rows in time_features.items():require(rows['ordinary']==rows['checkpoint'] and all(rows[label]==rows['checkpoint'][200:][::-1] for label in order),'Every original timefeature preserved on all9 replays')
    require(grad_traces['ordinary']==[False]*1000 and grad_traces['checkpoint']==[False]*200+[True]*800 and all(grad_traces[label]==[True]*800 for label in order),'Actual warm outsidegraph, all9 replays active-only')
    require(prefix_grad_traces['ordinary']==[False]*1000 and prefix_grad_traces['checkpoint']==[False]*400+[True]*600 and all(prefix_grad_traces[label]==prefix_grad_traces['checkpoint'][200:][::-1] for label in order),'All9 live parameter directions preserve internal full history gradient')
    require(prefix_known_traces['ordinary']==prefix_known_traces['checkpoint']==[0]*200+[20]*800 and all(prefix_known_traces[label]==[20]*800 for label in order),'Every original known20 mask in all9 replays')
    for h in hooks:h.remove()
    require(modes=={n:m.training for n,m in field.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'All original module/mode flags restored')
    require(torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state()),'Original entering CPU/CUDA RNG restored')
    del joint,reference,joint_scalar;gc.collect();torch.cuda.empty_cache()
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(after==before,'Actual full double model/buffer state unchanged')
    roundtrip=hasher.nested_tensor_hash({n:v.to(original_dtypes[n]) for n,v in model.state_dict().items()},torch,check=budget);require(roundtrip==ENCODER,'Actual E9 source-value roundtrip unchanged')
    arrays=dict(ordinary_full_commit=normal_output,checkpoint_full_commit=generated,true_target=bank['gt_normalized'][0,30:70].copy(),true_history=bank['gt_normalized'][0,10:30].copy(),ordinary_warm=normal_warm,checkpoint_warm=warm,ordinary_prediction_history=normal_history,checkpoint_prediction_history=history)
    for stem,rows in [('grad_trace_',grad_traces),('prefix_grad_trace_',prefix_grad_traces),('known_trace_',prefix_known_traces)]:arrays.update({stem+label:np.asarray(values,dtype=np.int64 if stem=='known_trace_' else np.bool_) for label,values in rows.items()})
    arrays.update({'trace_'+label:np.asarray(values,dtype=np.float32) for label,values in traces.items()})
    arrays.update({'sample_'+label:np.concatenate(values) for label,values in samples.items()})
    path=OUT/'raw_self_history_live_weighted_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**arrays)
    require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Raw export cap')
    with np.load(ROOT/p['previous_full_live_output_binding']['path'],allow_pickle=False) as old:
        require(normal_output.tobytes()==old['ordinary_full_commit'].tobytes() and generated.tobytes()==old['checkpoint_full_commit'].tobytes(),'All40 new outputs reproduce reviewed E280 full live trajectory')
    with np.load(ROOT/p['previous_full_live_output_binding']['path'],allow_pickle=False) as old:
        for key in ('ordinary_warm','checkpoint_warm','ordinary_prediction_history','checkpoint_prediction_history','true_target','true_history'):require(arrays[key].tobytes()==old[key].tobytes(),'Actual complete E280 history/raw identity: '+key)
    report=dict(status='COMPLETE_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE',case=case,original_case=case_row,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        state_hash_before=before,state_hash_after=after,roundtrip_encoder_hash=roundtrip,records=records,losses=losses,joint_loss=joint_value,objective_support=objective['support'],history_contract=p['history_contract'],
        actual_counts=calls,timefeature_counts=feature_calls,per_parameter_comparisons=comparisons,comparison_summary=summary,equivalence_matches=summary['over_tolerance_coordinates']==0,
        gradient_digests=digests,component_presence=component_presence,sample_metadata=sample_meta,sample_coordinate_count=offset,
        raw_binding=snapshot(NS+'/'+path.name)['binding'],parameter_tensor_count=552,parameter_coordinates=156042224,parameter_VJPs=9,
        previous_full_live_output_and_joint_digest_exact=True,generated_new_true_full_unit=True,all8_live_losses_evaluated=True,all_original_state_and_RNG_modes_restored=True,
        full_live_history_gradients_required_and_present=True,archive_cotangents_not_used=True,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',
        original_float32_full_four_window_gate='0/2 unchanged',new_float64_live_reference_case='self_history only',self_history_not_executed=False,independent_review=False,source_modules_executed=executed)
    del result,objective,model,field,features;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    save('worker_self_history_result.json',report);print(json.dumps(dict(status=report['status'],comparison=summary)),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_FULL_SELF_HISTORY_WEIGHTED_REFERENCE')
