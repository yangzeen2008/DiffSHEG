# -*- coding: utf-8 -*-
"""Real two fresh originalCFM/fullself-history paths and3stage full coordinate reference, zero updates."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e283_original_two_fresh_branch_self_reference_20261014_r2';OUT=ROOT/NS
SOURCE='assets/probe_e283_original_two_fresh_branch_self_reference_r2.py'
PLAN='logs/e283_two_fresh_storage_revision_preflight_20261014/plan_r2.json'
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER


def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']


ARCHIVE_NAME='weighted_combined_gradient_full.bin'
def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file() and x.name!=ARCHIVE_NAME) if OUT.exists() else 0
def archive_bytes():return (OUT/ARCHIVE_NAME).stat().st_size if (OUT/ARCHIVE_NAME).exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())


def helpers():
    unused,jobs,closer,support=common.helpers()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    return qpc,jobs,closer,support


def prepare():
    import ctypes,subprocess,shutil
    common.framework_free();require(not OUT.exists(),'Fresh original two-branch cost namespace')
    plan=json.loads((ROOT/PLAN).read_bytes())
    for b in [plan['parent_binding'],plan['measured_cost_binding']]+plan['core_bindings']:require(snapshot(b['path'])['binding']==b,'Reviewed original two-branch cost/core binding')
    require(plan['coefficient']==.125 and plan['parameter_VJPs']==11 and plan['actual_full_model_fields']==10202,'Exact fresh reference scope')
    prev=json.loads((ROOT/'logs/e282_original_two_branch_self_history_cost_20261014/protocol_v1.json').read_bytes());materials=prev['materials']
    for row in prev['sources']+prev['protected']+materials:verify(dict(binding=row['binding'],identity=row['identity']))
    files=set(common.HELPERS)|{SOURCE,'assets/development_sampling_owned_clock_e279_v1.py','assets/development_sampling_qpc_contract_e279_v1.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py'}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Bounded original source closure')
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')];require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Original GPU8GiB free')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory.available>=plan['required_free_host_bytes'],'Actual16GiB free host before8GiB RSS budget')
    require(shutil.disk_usage(ROOT).free>=plan['min_free_disk_bytes'],'Actual8GiB disk free for bounded1.5GiB full gradient archive')
    protected=[snapshot(old_path) for old_path in [plan['storage_revision_source_binding']['path'],plan['storage_revision_parent_plan_binding']['path'],'logs/e283_two_fresh_storage_revision_preflight_20261014/preflight_rejection_v1.json']]
    protected += [snapshot(PLAN),snapshot('article/thesis_draft.md')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for folder in ['logs/e282_original_two_branch_self_history_cost_20261014','logs/e281_live_self_history_full_weighted_reference_20261014','logs/e277_original_double_cfm_preflight_20261014','logs/e279_clock_revision_preflight_20261014'] for x in sorted((ROOT/folder).iterdir()) if x.is_file()]
    cost=json.loads((ROOT/plan['measured_cost_binding']['path']).read_bytes());OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_FULL_REFERENCE',sources=sources,materials=materials,protected=protected,plan_binding=snapshot(PLAN)['binding'],order=['self_history'],original_case=plan['original_case'],seed=144123,original_CFM_seed=1144123,original_CFM_epoch=9,input_shape=[1,34,192],full_commit_shape=[1,40,192],entry_history_shape=[1,20,192],components=['gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk'],coefficient=.125,engineering_only=True,parameter_VJPs=11,field_cap=10202,gradient_archive_bytes=plan['gradient_archive_bytes'],expected_gradient_archive_bytes=plan['expected_gradient_archive_bytes'],gradient_atol=plan['gradient_atol'],gradient_rtol=plan['gradient_rtol'],compare_stages=plan['compare_stages'],owner_seconds=plan['proposed_owner_seconds'],worker_seconds=plan['proposed_worker_seconds'],watchdog_seconds=plan['proposed_watchdog_seconds'],host_rss_bytes=plan['proposed_host_rss_bytes'],cuda_allocated_bytes=plan['proposed_cuda_allocated_bytes'],export_bytes=plan['proposed_output_bytes'],reserve_bytes=1<<20,gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,derived_float64_encoder_sha256=prev['derived_float64_encoder_sha256'],sampler=prev['sampler'],losses=prev['losses'],original_CFM=prev['original_CFM'],original_two_branch_lifecycle=plan['required_lifecycle'],original_CFM_previous_raw_binding=prev['original_CFM_previous_raw_binding'],original_CFM_previous_terms=prev['original_CFM_previous_terms'],original_CFM_previous_BN_changes=prev['original_CFM_previous_BN_changes'],previous_cost_raw_binding=cost['raw_binding'],previous_full_live_output_binding=prev['previous_full_live_output_binding'],previous_joint_digest=plan['prior_weighted_gradient_digest'],previous_original_digest=plan['prior_original_gradient_digest'],previous_total_digest=plan['prior_total_gradient_digest'],free_host_before=memory.available,grad_phase_contract=prev['grad_phase_contract'],fixed_samples=prev['fixed_samples'],budget_review=dict(full_combined_archive_bytes=plan['expected_gradient_archive_bytes'],retained_CPU_maps=2,retained_CPU_maps_bytes=plan['retained_CPU_gradient_map_bytes'],conservative_host_projection_bytes=plan['conservative_host_projection_bytes'],projected_owner_seconds=plan['projected_owner_seconds'],no_automatic_deadline_extension=True),optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,quality='NOT_EVALUATED',independent_review=False,original_float32_gate='0/2 unchanged',new_full_two_branch_reference_case='self_history only; cold not evaluated',preflight_GPU=inventory.stdout.decode(),native_clock_preflight_binding=snapshot('logs/e279_clock_revision_preflight_20261014/result_v1.json')['binding']))
    save('implementation_review_v1.json',dict(status='AUTHOR_READY_BOUNDED_REAL_ORIGINAL_TWO_FRESH_SELF_REFERENCE',independent_review=False,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],actual_fields='1000 ordinary +combined(1CFM+1000forward+800back) +freshreference(1CFM+1000forward+8*800back)=10202',lifecycle='Each fresh original train graph released before B0/new eval graph; second original full identity proved before one-map reuse',storage='Two CPUdouble maps only plus complete joint archive perparameter/fullSHA; total perparameter; full3coordinate metrics +raw samples',stopping='Existing1200 clock/1080worker/1105watchdog, Job/STOP/8GiB RSS/6GiB CUDA/32MiB rawoutput+1.5GiB gradientarchive/physical Popen close'))
    print('PREPARED_E283_ORIGINAL_TWO_FRESH_BRANCH_SELF_REFERENCE')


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
        require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Export reserve');require(archive_bytes()<=p['gradient_archive_bytes'],'Full gradient archive cap')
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
                result=load(f'worker_{case}_result.json');require(result['status']=='COMPLETE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE' and result['case']==case,'Complete real pair result')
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
    status='COMPLETE_ONE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE' if not errors and len(results)==1 else 'FAIL_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=0,training_authorized=False,
        complete_RK4_graph_gradient_gates='0/2 unchanged',full_live_self_history_cost_cases=len(results),quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False)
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
        require(archive_bytes()<=p['gradient_archive_bytes'],'Full gradient archive cap')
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
    import gc
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges,actual_full_unit_objectives
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state,execution_state_hash
    opt=types.SimpleNamespace(**json.loads((ROOT/material['config']).read_bytes()))
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.visualize_unify_x0_step=0
    opt.fm_solver='rk4';opt.fm_sample_steps=50;opt.fm_transition_blend=0;opt.fm_rotation_speed_limit_deg=0.;opt.fm_rotation_smoothing_strength=0.;opt.batch_size=1;opt.gradient_diagnostics_every=0
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hasher.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Full actual source E9 encoder')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(True);model.to(opt.device).eval()
    original_dtypes={n:v.dtype for n,v in model.state_dict().items()};model.double()
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==p['derived_float64_encoder_sha256'],'Same actual double network')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    case_row=p['original_case'];require(case_row['source_index']==0 and case_row['window_indices']==[1,2,3,4] and case_row['score_relative_frames']==[30,70] and case_row['entry_history_relative_frames']==[10,30] and case_row['warmup_window_indices']==[0],'Full original self-history case')
    class OriginalCFMField(ActualFloat64Field):
        def generate_src_mask(self,*args):return self.real.generate_src_mask(*args)
        def forward(self,state,**conditions):
            require(state.dtype==torch.float32 and conditions['timesteps'].dtype==torch.float32,'Actual original Float32 CFM noisy state/time factories');return super().forward(state,**conditions)
    cfm_field=OriginalCFMField(model)
    field=ActualFloat64Field(model);diffusion=OriginalNoise64Flow(opt);diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    features=case_features(bank,case_row,opt,opt.device);require(len(features)==5,'Full warm0+four active original condition windows')
    cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone();modes={n:m.training for n,m in field.named_modules()}
    flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);parameters=list(model.named_parameters());entry_execution=execution_state_hash(model,opt.device);b0_buffers={n:v.detach().clone() for n,v in model.named_buffers()};b0_hash=hasher.nested_tensor_hash(b0_buffers,torch,check=budget);buffer_layout=[dict(name=n,shape=list(v.shape),dtype=str(v.dtype)) for n,v in b0_buffers.items()]
    components=p['components'];back_labels=['combined_joint']+['reference_'+n for n in components];forward_labels=['ordinary','combined_forward','reference_forward'];roll_labels=forward_labels+back_labels
    calls=dict(joint=0,audio=0,expression=0,gesture=0);phase='ordinary';traces={n:[] for n in roll_labels};grad_traces={n:[] for n in roll_labels};prefix_grad_traces={n:[] for n in roll_labels};known_traces={n:[] for n in roll_labels};time_features={};feature_calls={};hooks=[];records=[];stage_start=dict(calls);cfm_raw={};path_receipts={};cfm_feature_arrays={}
    def observer(name):
        def hook(module,args):
            budget();index=calls[name]-stage_start[name];is_cfm=phase in ('CFM_combined','CFM_reference');expected_grad=is_cfm or phase in back_labels or phase in ('combined_forward','reference_forward') and index>=200
            require(module.training==is_cfm and torch.is_grad_enabled()==expected_grad,'Exact actual CFM/warm/active phase');calls[name]+=1;require(calls[name]<=p['field_cap'],'Actual full physical field cap')
        return hook
    for n,m in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(m.register_forward_pre_hook(observer(n)))
    def trace(module,args,kwargs):
        budget();require(phase in roll_labels and kwargs['timesteps'].dtype==torch.float32,'Actual original Float32 rollout time');traces[phase].append(float(kwargs['timesteps'].detach().cpu().item()));grad_traces[phase].append(torch.is_grad_enabled());prefix_grad_traces[phase].append(kwargs['y']['gt'].requires_grad);known_traces[phase].append(int(kwargs['y']['outpainting_mask'].all(-1).sum()))
    hooks.append(field.register_forward_pre_hook(trace,with_kwargs=True))
    def observe_feature(name,value):
        budget();feature_calls[name]=feature_calls.get(name,0)+1;time_features.setdefault(name,{}).setdefault(phase,[]).append(hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest())
        if phase.startswith('CFM_'):cfm_feature_arrays['timefeature_'+phase+'_'+name]=value.detach().cpu().numpy().copy()
    hooks+=install_time_linear_bridges(model,observe_feature)
    def timed(label,action,expected):
        nonlocal stage_start,phase
        phase=label;stage_start=dict(calls);budget();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample();prior=dict(calls)
        value=action();torch.cuda.synchronize();end=clock.sample();budget();delta={n:calls[n]-prior[n] for n in calls};require(all(v==expected for v in delta.values()),'Complete actual stage count')
        row=dict(stage=label,seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_counts=delta,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved());records.append(row);print(json.dumps(row),flush=True);return value
    def hash_array(digest,name,param,value):
        digest.update(name.encode());digest.update(str(tuple(param.shape)).encode());digest.update(memoryview(value).cast('B'))
    def metric(name,param,value):
        flat=value.reshape(-1);n2=0.;nz=0;maximum=0.
        for start in range(0,len(flat),262144):
            budget();part=flat[start:start+262144];require(np.isfinite(part).all(),'Full finite actual parameter gradient');n2+=float(np.dot(part,part));nz+=int(np.count_nonzero(part));maximum=max(maximum,float(np.abs(part).max()))
        return dict(name=name,shape=list(param.shape),coordinates=param.numel(),gradient_None=False,nonzero=nz,L2=n2**.5,max_abs=maximum)
    sample_layout=[];offset=0
    for name,param in parameters:
        inds=sorted(set(k*(param.numel()-1)//7 for k in range(8)));sample_layout.append(dict(name=name,shape=list(param.shape),start=offset,count=len(inds),indices=inds));offset+=len(inds)
    require(len(parameters)==552 and offset==4416,'All original parameter fixed samples')
    samples={};digests={};presence=[];original=[None]*552;reference_aux=[None]*552;original_metrics=[];original_comparisons=[];arrays={};cfm_terms={};cfm_known={};BN_changes={};B1_hashes={}
    with torch.no_grad():normal=timed('ordinary',lambda:run_stage0_rollout(diffusion,field,features,shape=(1,34,192),branch='self_history',mode='normal',seed=p['seed'],device=opt.device,before_forward=budget),1000)
    normal_objective=actual_full_unit_objectives(normal,bank,case_row);normal_losses={n:float(v) for n,v in normal_objective['losses'].items()}
    for key,value in [('commit',normal['committed']),('warm',normal['warmup_output']),('history',normal['prefix_history'][0]['gt'][:,:20])]:arrays['ordinary_'+key]=value.detach().cpu().numpy().copy()
    del normal,normal_objective;gc.collect();torch.cuda.empty_cache()
    def compare_row(name,param,a,b):
        af=a.reshape(-1);bf=b.reshape(-1);over=different=0;maximum=al2=bl2=dl2=dot=0.;nza=nzb=0;examples=[]
        for start in range(0,len(af),262144):
            budget();aa=af[start:start+262144];bb=bf[start:start+262144];delta=aa-bb;diff=np.abs(delta);require(np.isfinite(aa).all() and np.isfinite(bb).all() and np.isfinite(delta).all(),'Complete finite comparison')
            bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(bb);over+=int(np.count_nonzero(bad));different+=int(np.count_nonzero(aa!=bb));maximum=max(maximum,float(diff.max()));al2+=float(np.dot(aa,aa));bl2+=float(np.dot(bb,bb));dl2+=float(np.dot(delta,delta));dot+=float(np.dot(aa,bb));nza+=int(np.count_nonzero(aa));nzb+=int(np.count_nonzero(bb))
            if len(examples)<3:
                for idx in np.flatnonzero(bad)[:3-len(examples)]:examples.append(dict(flat_index=start+int(idx),combined=float(aa[idx]),reference=float(bb[idx]),abs_diff=float(diff[idx]),allowed=float(p['gradient_atol']+p['gradient_rtol']*abs(bb[idx]))))
        return dict(name=name,shape=list(param.shape),coordinates=param.numel(),combined_None=False,reference_None=False,over_tolerance=over,different_coordinates=different,max_abs_diff=maximum,combined_L2=al2**.5,reference_L2=bl2**.5,diff_L2=dl2**.5,dot_product=dot,combined_nonzero=nza,reference_nonzero=nzb,first_failures=examples)
    def original_action(path):
        label='original_'+path;samples[label]=[];digest=hashlib.sha256();changes=[]
        old_batch=opt.batch_size;opt.batch_size=4
        try:
            with isolated_model_state(model,seed=p['original_CFM_seed'],training=True,device=opt.device):
                require(model.training and int(opt.fm_prefix_frames)==20 and opt.fm_prefix_unconditional_prob==.2 and opt.fm_prefix_context_noise_std==.02,'Actual original train prefix policy')
                indices=case_row['window_indices'];source=case_row['source_index']
                target=torch.from_numpy(bank['target'][source,indices].copy()).to(opt.device);mel=torch.from_numpy(bank['mel'][source,indices].copy()).to(opt.device);hubert=torch.from_numpy(bank['hubert'][source,indices].copy()).to(opt.device)
                sem=torch.from_numpy(bank['sem'][source,indices].copy()).to(opt.device);speaker=torch.from_numpy(bank['speaker'][source,indices,0].copy()).to(opt.device).long();pid=torch.nn.functional.one_hot(speaker,num_classes=30).float()
                require(target.shape==(4,34,192) and sem.shape==(4,34) and bool((sem>0).all()),'Original full train windows and actual sem')
                trainer=trainer_module.DDPMTrainer_beat.__new__(trainer_module.DDPMTrainer_beat);trainer.opt,trainer.device,trainer.epoch=opt,opt.device,p['original_CFM_epoch'];trainer.encoder=cfm_field;trainer.diffusion=diffusion
                trainer.mse_criterion=torch.nn.MSELoss(reduction='none');trainer.axis_angle_mean=torch.from_numpy(bank['aa_mean']);trainer.axis_angle_std=torch.from_numpy(bank['aa_std']);trainer.face_std=bank['face_std'];trainer.in_sem=sem
                require(not hasattr(trainer,'opt_encoder'),'Actual trainer no optimizer construction')
                gradients=None
                try:
                    trainer.forward((mel,target,pid),add_cond=dict(pretrain_aud_feat=hubert));cfm_terms[path]=trainer.backward_G()
                    require(cfm_terms[path]==p['original_CFM_previous_terms'] and len(trainer.loss_terms)==9,'All9 actual originalCFM terms exactly reproduce E277')
                    cfm_known[path]=trainer.fm_prefix_condition['outpainting_mask'].all(-1).sum(1).tolist();require(cfm_known[path]==[20,0,0,20],'Original activebatch prefix mask seed identity')
                    for key,value in [('prediction',trainer.fake_noise),('target',trainer.real_noise),('flow_time',trainer.fm_training_times),('prefix_gt',trainer.fm_prefix_condition['gt']),('prefix_mask',trainer.fm_prefix_condition['outpainting_mask'])]:cfm_raw['CFM_'+path+'_'+key]=value.detach().cpu().numpy().copy()
                    gradients=torch.autograd.grad(trainer.final_loss,[v for n,v in parameters],allow_unused=True)
                    B1_hashes[path]=hasher.nested_tensor_hash(dict(model.named_buffers()),torch,check=budget)
                    for n,v in model.named_buffers():
                        arrays['buffer_B0_'+n]=b0_buffers[n].detach().cpu().numpy().copy();arrays['buffer_'+path+'_B1_'+n]=v.detach().cpu().numpy().copy()
                        if not torch.equal(v,b0_buffers[n]):changes.append(dict(name=n,max_abs_change=float((v-b0_buffers[n]).abs().max()),counter_increment=int((v-b0_buffers[n]).item()) if n.endswith('num_batches_tracked') else None))
                    BN_changes[path]=changes
                    require(changes==p['original_CFM_previous_BN_changes'] and B1_hashes[path]!=b0_hash,'Actual complete BN B1 changes reproduce original eager CFM')
                    for j,((name,param),g) in enumerate(zip(parameters,gradients)):
                        budget();require(g is not None and g.dtype==torch.float64 and bool(torch.isfinite(g).all()),'Full actual originalCFM parameter gradient');value=g.detach().cpu().numpy().copy();hash_array(digest,name,param,value);samples[label].append(value.reshape(-1)[sample_layout[j]['indices']].copy())
                        if path=='combined':original[j]=value;original_metrics.append(metric(name,param,value))
                        else:
                            row=compare_row(name,param,original[j],value);original_comparisons.append(row);require(row['different_coordinates']==0 and value.tobytes()==original[j].tobytes(),'All fresh originalCFM bytes proved before one-map reuse')
                        del value
                finally:
                    del gradients,trainer
                    gc.collect();torch.cuda.empty_cache()
                require(all(v.grad is None for n,v in parameters),'Original graph consumed, no parameter.grad writes')
        finally:opt.batch_size=old_batch
        digests[label]=digest.hexdigest();require(digests[label]==p['previous_original_digest'],'Complete originalCFM digest reproduces E282')
    def run_original(path):
        require(hasher.nested_tensor_hash(dict(model.named_buffers()),torch,check=budget)==b0_hash and execution_state_hash(model,opt.device)==entry_execution,'Exact initialB0/modes/RNG for each fresh original branch')
        timed('CFM_'+path,lambda:original_action(path),1)
        require(hasher.nested_tensor_hash(dict(model.named_buffers()),torch,check=budget)==b0_hash and hasher.nested_tensor_hash(model.state_dict(),torch,check=budget)==before and execution_state_hash(model,opt.device)==entry_execution and opt.batch_size==1,'Original train graph released then completeB0/parameters/modes/allRNG restored')
        path_receipts[path]=dict(B0_restored_before_rollout=True,original_train_graph_released_before_B0_restore=True,B1_hash=B1_hashes[path],B0_hash=b0_hash,entry_execution_hash=entry_execution,parameters_full_hash_before_rollout=before)
        with np.load(ROOT/p['original_CFM_previous_raw_binding']['path'],allow_pickle=False) as old:
            for key in ('prediction','target','flow_time','prefix_gt','prefix_mask'):require(cfm_raw['CFM_'+path+'_'+key].tobytes()==old['eager_'+key].tobytes(),'Actual full originalCFM raw reproduction')
            require(np.concatenate(samples['original_'+path]).tobytes()==old['sample_eager'].tobytes(),'Original fixed actualCFM samples reproduce E277')
    def build_rollout(path):
        with cp.set_checkpoint_early_stop(False):
            result=timed(path+'_forward',lambda:run_stage0_rollout(diffusion,field,features,shape=(1,34,192),branch='self_history',mode='checkpoint',seed=p['seed'],device=opt.device,before_forward=budget),1000);objective=actual_full_unit_objectives(result,bank,case_row)
        require(tuple(objective['losses'])==tuple(components) and {n:float(v.detach()) for n,v in objective['losses'].items()}==normal_losses,'Original8 live scalar order/parity')
        require(result['committed'].shape==(1,40,192) and len(result['prefix_history'])==4 and not result['prefix_history'][0]['gt'].requires_grad and all(x['gt'].dtype==torch.float64 and x['gt'].requires_grad for x in result['prefix_history'][1:]),'Full live40 and original internal fullgrad history')
        require(not result['warmup_output'].requires_grad and result['warmup_output'].grad_fn is None and result['source_window_indices']==[0,1,2,3,4] and result['window_seeds']==list(range(p['seed'],p['seed']+5)) and result['commit_slices']==[(20,30)]*4,'Original warm outsidegraph/seeds/commit ownership')
        for key,value in [('commit',result['committed']),('warm',result['warmup_output']),('history',result['prefix_history'][0]['gt'][:,:20])]:
            arrays[path+'_'+key]=value.detach().cpu().numpy().copy();require(arrays[path+'_'+key].tobytes()==arrays['ordinary_'+key].tobytes(),'Complete paired trajectory/warm/history bytes')
        require(arrays[path+'_history'].tobytes()==arrays[path+'_warm'][:,10:30].copy().tobytes(),'Entry20 exactly warm10:30')
        return result,objective
    run_original('combined');result,objective=build_rollout('combined');objective_support=objective['support'];losses=normal_losses;joint_scalar=None
    for value in objective['losses'].values():joint_scalar=value*p['coefficient'] if joint_scalar is None else joint_scalar+value*p['coefficient']
    joint_value=float(joint_scalar.detach());samples['weighted_combined']=[];digest=hashlib.sha256()
    gradients=timed('combined_joint',lambda:torch.autograd.grad(joint_scalar,[v for n,v in parameters],allow_unused=True),800)
    archive_layout=[];written=0;archive_path=OUT/ARCHIVE_NAME
    with archive_path.open('xb') as storage:
        for j,((name,param),g) in enumerate(zip(parameters,gradients)):
            budget();require(g is not None and g.dtype==torch.float64 and bool(torch.isfinite(g).all()),'Complete finite actual weighted VJP');value=g.detach().cpu().numpy().copy();hash_array(digest,name,param,value);samples['weighted_combined'].append(value.reshape(-1)[sample_layout[j]['indices']].copy());nbytes=value.nbytes
            require(written+nbytes<=p['gradient_archive_bytes'],'Bounded full weighted archive before write');raw=memoryview(value).cast('B');require(storage.write(raw)==nbytes,'Complete parameter raw archive write');archive_layout.append(dict(name=name,shape=list(param.shape),start_bytes=written,bytes=nbytes,sha256=hashlib.sha256(raw).hexdigest()));written+=nbytes;del raw,value
        storage.flush();os.fsync(storage.fileno())
    require(written==p['expected_gradient_archive_bytes']==archive_bytes(),'Exactly all156M Double coordinates archived');archive_snapshot=snapshot(NS+'/'+ARCHIVE_NAME);verify(archive_snapshot,budget)
    digests['weighted_combined']=digest.hexdigest();require(digests['weighted_combined']==p['previous_joint_digest'],'Full restored weighted content reproduces E282/E281')
    del gradients,joint_scalar,result,objective;gc.collect();torch.cuda.empty_cache();require(all(v.grad is None for n,v in parameters),'Combined full eval graph consumed/released')
    run_original('reference');result,objective=build_rollout('reference');require(objective['support']==objective_support,'Fresh complete objective supports equal')
    for i,name_component in enumerate(components):
        label='reference_'+name_component;samples[label]=[];digest=hashlib.sha256();connected=nonzero=0
        gradients=timed(label,lambda:torch.autograd.grad(objective['losses'][name_component],[v for n,v in parameters],retain_graph=i<7,allow_unused=True),800)
        for j,((name,param),g) in enumerate(zip(parameters,gradients)):
            budget();require(g is not None and g.dtype==torch.float64 and bool(torch.isfinite(g).all()),'Complete actual fresh unweighted VJP');value=g.detach().cpu().numpy().copy();hash_array(digest,name,param,value);samples[label].append(value.reshape(-1)[sample_layout[j]['indices']].copy());connected+=1;nonzero+=bool(np.count_nonzero(value))
            if reference_aux[j] is None:reference_aux[j]=value*p['coefficient']
            else:reference_aux[j]+=value*p['coefficient']
            require(np.isfinite(reference_aux[j]).all(),'Complete finite original-order reference accumulation');del value
        digests[label]=digest.hexdigest();presence.append(dict(component=name_component,connected=connected,nonzero=nonzero,gradient_digest=digests[label]));require(connected==552 and all(v.grad is None for n,v in parameters),'All actual component topology, functional gradients');del gradients;gc.collect();torch.cuda.empty_cache();budget()
    del result,objective;gc.collect();torch.cuda.empty_cache()
    comparison_rows={'original_total':original_comparisons,'rollout_weighted':[],'total':[]};samples['weighted_reference']=[];samples['total_combined']=[];samples['total_reference']=[];ref_digest=hashlib.sha256();ct_digest=hashlib.sha256();rt_digest=hashlib.sha256()
    with archive_path.open('rb') as storage:
        for j,(name,param) in enumerate(parameters):
            row=archive_layout[j];require(row['name']==name and row['shape']==list(param.shape) and row['bytes']==param.numel()*8,'Original complete archive parameter correspondence');storage.seek(row['start_bytes']);a=np.fromfile(storage,dtype=np.float64,count=param.numel()).reshape(tuple(param.shape));require(hashlib.sha256(memoryview(a).cast('B')).hexdigest()==row['sha256'],'Complete actual stored joint parameter rawSHA');b=reference_aux[j];require(a is not None and b is not None and original[j] is not None,'All3 complete actual maps present');comparison_rows['rollout_weighted'].append(compare_row(name,param,a,b));hash_array(ref_digest,name,param,b);samples['weighted_reference'].append(b.reshape(-1)[sample_layout[j]['indices']].copy())
            ca=original[j]+a;rb=original[j]+b;comparison_rows['total'].append(compare_row(name,param,ca,rb));hash_array(ct_digest,name,param,ca);hash_array(rt_digest,name,param,rb);samples['total_combined'].append(ca.reshape(-1)[sample_layout[j]['indices']].copy());samples['total_reference'].append(rb.reshape(-1)[sample_layout[j]['indices']].copy());original[j]=reference_aux[j]=None;del ca,rb,a
    verify(archive_snapshot,budget)
    digests['weighted_reference']=ref_digest.hexdigest();digests['total_combined']=ct_digest.hexdigest();digests['total_reference']=rt_digest.hexdigest();require(digests['total_combined']==p['previous_total_digest'],'Actual complete combinedtotal content reproduces E282')
    summaries={}
    for stage,rows in comparison_rows.items():
        an=sum(x['combined_L2']**2 for x in rows)**.5;bn=sum(x['reference_L2']**2 for x in rows)**.5;dn=sum(x['diff_L2']**2 for x in rows)**.5;dot=sum(x['dot_product'] for x in rows)
        summaries[stage]=dict(parameter_tensors=len(rows),parameter_coordinates=sum(x['coordinates'] for x in rows),over_tolerance_coordinates=sum(x['over_tolerance'] for x in rows),over_tolerance_parameters=sum(x['over_tolerance']>0 for x in rows),different_coordinates=sum(x['different_coordinates'] for x in rows),topology_failures=0,max_abs_diff=max(x['max_abs_diff'] for x in rows),combined_L2=an,reference_L2=bn,difference_L2=dn,dot_product=dot,cosine=None if an*bn==0 else dot/(an*bn),relative_difference_L2=None if bn==0 else dn/bn)
        require(len(rows)==552 and summaries[stage]['parameter_coordinates']==156042224,'Each of3 original gates complete156M coordinates')
    require(calls==dict(joint=10202,audio=10202,expression=10202,gesture=10202) and len(records)==14 and all(v==10202 for v in feature_calls.values()),'All actual complete10202 field/module/timefeature calls')
    require(B1_hashes['combined']==B1_hashes['reference'] and BN_changes['combined']==BN_changes['reference'] and cfm_terms['combined']==cfm_terms['reference'],'Fresh originalCFM scalar/B1 exact parity')
    for label in forward_labels:
        require(len(traces[label])==1000 and traces[label]==traces['ordinary'],'All ordinary/two fresh forward schedules')
        require(grad_traces[label]==([False]*1000 if label=='ordinary' else [False]*200+[True]*800) and prefix_grad_traces[label]==([False]*1000 if label=='ordinary' else [False]*400+[True]*600) and known_traces[label]==[0]*200+[20]*800,'All actual forward warm/internalfullgrad/known20 traces')
    for label in back_labels:require(traces[label]==traces['ordinary'][200:][::-1] and grad_traces[label]==[True]*800 and prefix_grad_traces[label]==[True]*600+[False]*200 and known_traces[label]==[20]*800,'All9 complete active-only replays, warm never backward')
    for name,rows in time_features.items():require(rows['CFM_combined']==rows['CFM_reference'] and rows['ordinary']==rows['combined_forward']==rows['reference_forward'] and all(rows[label]==rows['ordinary'][200:][::-1] for label in back_labels),'All original timefeatures preserved for bothfreshCFM and trajectories')
    for h in hooks:h.remove()
    require(execution_state_hash(model,opt.device)==entry_execution and modes=={n:m.training for n,m in field.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only) and opt.batch_size==1 and torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state()),'Original modes/options/Python/NumPy/CPU/CUDA RNG restored')
    require(all(v.grad is None for n,v in parameters),'No .grad or optimizer mutations')
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(after==before,'Actual full double state restored');roundtrip=hasher.nested_tensor_hash({n:v.to(original_dtypes[n]) for n,v in model.state_dict().items()},torch,check=budget);require(roundtrip==ENCODER,'Actual full E9 source state unchanged')
    arrays.update(true_target=bank['gt_normalized'][0,30:70].copy(),true_history=bank['gt_normalized'][0,10:30].copy());arrays.update(cfm_raw);arrays.update(cfm_feature_arrays)
    for stem,rows,dtype in [('trace_',traces,np.float32),('grad_trace_',grad_traces,np.bool_),('prefix_grad_trace_',prefix_grad_traces,np.bool_),('known_trace_',known_traces,np.int64)]:arrays.update({stem+label:np.asarray(values,dtype=dtype) for label,values in rows.items()})
    arrays.update({'sample_'+label:np.concatenate(values) for label,values in samples.items()});require(len(samples)==14 and all(len(v)==552 for v in samples.values()),'All14 actual raw sample streams complete')
    with np.load(ROOT/p['previous_cost_raw_binding']['path'],allow_pickle=False) as old:
        for key,oldkey in [('ordinary_commit','ordinary_full_commit'),('combined_commit','checkpoint_full_commit'),('ordinary_warm','ordinary_warm'),('combined_warm','checkpoint_warm'),('ordinary_history','ordinary_prediction_history'),('combined_history','checkpoint_prediction_history')]:require(arrays[key].tobytes()==old[oldkey].tobytes(),'Complete original two-branch forward bytes reproduce E282')
        for key,oldkey in [('sample_original_combined','original_gradient_samples'),('sample_weighted_combined','joint_gradient_samples'),('sample_total_combined','total_gradient_samples')]:require(arrays[key].tobytes()==old[oldkey].tobytes(),'All actual combined3 gradient samples reproduce E282')
    path=OUT/'raw_two_fresh_branch_self_reference_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**arrays)
    require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Actual raw exports within32MiB cap')
    report=dict(status='COMPLETE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE',case=case,original_case=case_row,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],state_hash_before=before,state_hash_after=after,roundtrip_encoder_hash=roundtrip,records=records,losses=losses,joint_loss=joint_value,objective_support=objective_support,comparison_rows=comparison_rows,comparison_summaries=summaries,equivalence_matches=all(v['over_tolerance_coordinates']==0 for v in summaries.values()),original_CFM_terms=cfm_terms,original_CFM_known_frames=cfm_known,BN_changes=BN_changes,buffer_layout=buffer_layout,B0_hash=b0_hash,B1_hashes=B1_hashes,path_lifecycle_receipts=path_receipts,full_fresh_original_gradient_byte_identity_proved=True,entry_execution_hash=entry_execution,complete_execution_hash_restored=True,archive_binding=archive_snapshot['binding'],archive_layout=archive_layout,archive_full_parameter_coordinates=156042224,retained_CPU_gradient_maps=2,sample_layout=sample_layout,sample_coordinate_count=4416,gradient_digests=digests,component_presence=presence,raw_binding=snapshot(NS+'/'+path.name)['binding'],raw_array_count=len(arrays),raw_gradient_values=14*4416,actual_counts=calls,timefeature_counts=feature_calls,parameter_tensor_count=552,parameter_coordinates=156042224,parameter_VJPs=11,previous_combined3_full_gradient_digests_exact=True,generated_new_true_full_units=True,all8_live_losses_evaluated=True,full_live_history_gradients_required_and_present=True,all_original_state_and_RNG_modes_restored=True,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',original_float32_full_gate='0/2 unchanged',new_float64_original_two_branch_case='self_history only; cold not evaluated',independent_review=False,source_modules_executed=executed)
    del model,field,cfm_field,features;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    save('worker_self_history_result.json',report);print(json.dumps(dict(status=report['status'],equivalence_matches=report['equivalence_matches'],comparison_summaries=summaries)),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_REFERENCE')
