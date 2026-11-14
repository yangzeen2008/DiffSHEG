# -*- coding: utf-8 -*-
"""Original real RK4/50 single cold window, float64 network and original eight-direction weighted pullbacks; zero updates."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e275_real_rk4_float64_combination_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e275_real_rk4_float64_combination_v1.py'
PREV='logs/e274_real_rk4_float64_delta_20261014'
PLAN=PREV+'/next_float64_weighted_combination_design_v1.json'
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER


def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']


def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) if OUT.exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())


def prepare():
    import subprocess
    common.framework_free();require(not OUT.exists(),'Fresh namespace')
    plan=json.loads((ROOT/PLAN).read_bytes())
    require(snapshot(plan['parent_binding']['path'])['binding']==plan['parent_binding'],'Reviewed previous diagnosis')
    old=json.loads((ROOT/PREV/'protocol_v1.json').read_bytes())
    previous=json.loads((ROOT/PREV/'worker_float64_result.json').read_bytes())
    materials=[]
    for role,b in zip(('config','checkpoint','bank','cotangents'),plan['material_bindings']):
        row=snapshot(b['path']);require(row['binding']==b,'Full material identity');materials.append(dict(role=role,**row))
    for row in old['sources']:verify(row)
    for b in [plan['source_binding'],plan['implementation_reference_binding']]:require(snapshot(b['path'])['binding']==b,'Bound prior implementation/seed design')
    materials.append(dict(role='seed_package',**snapshot(plan['float64_seed_package_binding']['path'])))
    require(materials[-1]['binding']==plan['float64_seed_package_binding'],'Exact full seed package')
    point=snapshot(plan['first_point_reference_binding']['path']);require(point['binding']==plan['first_point_reference_binding'],'Exact original firstpoint reference')
    materials.append(dict(role='point_reference',**point))
    for role,b in [('original_component_package',plan['original_float32_component_package_binding'])]:
        row=snapshot(b['path']);require(row['binding']==b,'Original full component direction values');materials.append(dict(role=role,**row))
    for role,path in [('previous_float64_output',PREV+'/outputs_float64_v1.npz'),('float32_combination_result','logs/e270_real_rk4_cotangent_20261014_r2/worker_cold_result.json')]:materials.append(dict(role=role,**snapshot(path)))
    N=previous['total_parameter_coordinates'];persistent=N*16
    largest=max(__import__('math').prod(x['shape']) for x in previous['per_parameter_comparisons'])*8
    budget_review=dict(parameter_coordinates=N,max_persistent_CPU_gradient_bytes=persistent,max_one_parameter_bytes=largest,
        storage='CPUjoint/referencefloat64 maps; stream each rawcomponent VJP before alpha-add; fixed8 raw samplepoints for every joint/component/reference',host_rss_cap_bytes=6<<30,
        dtype_bridge='Only actual three time_embed constant inputfeatures cast to actual Linear weightdtype, assert no-grad and exact original values; other float32 mask/constants retain production formulas')
    require(persistent+(2<<30)+(256<<20)<6<<30,'Reviewed float64 storage headroom')
    files=set(common.HELPERS)|{SOURCE}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Source closure cap')
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Bound physical GPU with 8GiB free')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md'),snapshot('assets/probe_e274_real_rk4_float64_delta_v1.py')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/PREV).iterdir()) if x.is_file()]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_ORIGINAL_RK4_50_FLOAT64_WEIGHTED_COMBINATION',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['float64'],seed=144123,source_index=0,window_index=0,speaker=1,external_speaker_id=2,
        input_shape=[1,34,192],commit_frames=30,components=['gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk'],
        coefficient=.125,gradient_atol=1e-6,gradient_rtol=1e-4,field_call_cap=2200,parameter_VJPs=9,
        sampler='Original sample_with_inpaint RK4/50; no formula edits, original defaultfloat32 noises/timegrid; actual float64 velocity entrycasts',
        checkpoint_early_stop=False,preserve_rng_state=True,model_mode='eval',precision='float64 network, originalfloat32 random draws/timegrid/timefeatures',
        seed_recipe='Original8 componentfloat32 values promoted64; joint CPUfloat64 fixed-order sum, parameter reference same float64 alpha-add; no live loss.',
        VJP_order=plan['VJP_order'],storage_budget_review=budget_review,
        fixed_cotangent_not_fresh_loss=True,partial_graph=True,owner_seconds=600,worker_seconds=360,watchdog_seconds=385,
        host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,reserve_bytes=1<<20,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,
        quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,original_full_RK4_gradient_gates='0/2 unchanged',preflight_GPU=inventory.stdout.decode()))
    save('implementation_review_v1.json',dict(status='AUTHOR_REVIEW_READY_BOUNDED_EXECUTION',independent_review=False,
        protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],counts='200 normal +200 checkpoint initial +9*200 complete real replays=2200',
        gradient_storage='CPUjoint/referencefloat64 maps; streamcomponent VJP and store fixed8 samples before weighting; no full parameter map export',
        stopping='Original QPC deadlines, STOP.json, owned Job RSS, CUDA allocator cap and owned process cleanup',
        scope='Real model fixed-seed pullback isolation; computation completion separate from numerical pass',user_authorization='Latest direct continuation for bounded local diagnosis'))
    print('PREPARED_E275_REAL_RK4_FLOAT64_COMBINATION')


def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['float64'] and p['parameter_VJPs']==9 and p['field_call_cap']==2200 and p['optimizer_updates']==0,'Frozen bounded real plan')
def run():
    import subprocess
    common.framework_free();p=load('protocol_v1.json');check(p)
    require(not (OUT/'run_consumed_v1.json').exists(),'One execution, no automatic retry')
    qpc,jobs,closer,support=common.helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_sec=common.native_birth()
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
                result=load(f'worker_{case}_result.json');require(result['status']=='COMPLETE_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION' and result['case']==case,'Complete real pair result')
                require(result['state_hash_before']==result['state_hash_after'] and result['state_roundtrip_before']==result['state_roundtrip_after']==ENCODER and result['optimizer_updates']==0,'Restored full original encoder')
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
    status='COMPLETE_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION' if not errors and len(results)==1 else 'FAIL_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=0,training_authorized=False,
        complete_RK4_graph_gradient_gates='0/2 unchanged',fixed_cotangent_cases=len(results),quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(case):
    p=load('protocol_v1.json');check(p);request=load(f'request_{case}.json')
    require(case in p['order'] and os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'],'Original direct worker identity')
    require(sys.argv==request['command'][6:] and snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Exact worker args/protocol')
    qpc,unused,unused,unused=common.helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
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
    model_module=importlib.import_module('models.transformer');flow_module=importlib.import_module('models.flow_matching')
    from torch.utils import checkpoint as cp
    from assets import probe_development_sampling_source_cost_v7 as hasher
    material={x['role']:x['binding']['path'] for x in p['materials']}
    opt=types.SimpleNamespace(**json.loads((ROOT/material['config']).read_bytes()))
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.new_cache=False;opt.rebuild_motion_cache=False
    opt.fm_solver='rk4';opt.fm_sample_steps=50;opt.fm_transition_blend=0;opt.fm_rotation_speed_limit_deg=0.;opt.fm_rotation_smoothing_strength=0.
    opt.visualize_unify_x0_step=0;opt.mean_pose_path=None;opt.batch_size=1
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hasher.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Complete actual encoder content')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(True);model.to(opt.device).eval()
    require(hasher.nested_tensor_hash(model.state_dict(),torch,check=budget)==ENCODER,'Original loaded float32 state')
    original_dtypes={n:v.dtype for n,v in model.state_dict().items()};dtype=getattr(torch,case)
    model.to(dtype=dtype)
    def roundtrip_hash():return hasher.nested_tensor_hash({n:v.to(dtype=original_dtypes[n]) for n,v in model.state_dict().items()},torch,check=budget)
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);before_roundtrip=roundtrip_hash();require(before_roundtrip==ENCODER,'Lossless source-value state roundtrip')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in ('mel','hubert','speaker')}
    require(bank['mel'].shape==(2,5,34,128) and bank['hubert'].shape==(2,5,34,1024) and int(bank['speaker'][0,0,0])==1,'Original Scott bank')
    require(torch.get_default_dtype()==torch.float32 and dtype==torch.float64,'Original defaultfloat32 random/time factory, float64 actual model')
    with np.load(ROOT/material['point_reference'],allow_pickle=False) as z:first_reference={n:z[n].copy() for n in ('input_noise32','input_known_noise32','timefeature_time_embed','timefeature_encoder_exp.time_embed','timefeature_encoder_ges.time_embed')}
    with np.load(ROOT/material['seed_package'],allow_pickle=False) as z:seeds={n:z[n].copy() for n in z.files}
    order=p['VJP_order'];require(order==['joint']+p['components'] and set(seeds)==set(order) and all(v.dtype==np.float64 and v.shape==(1,30,192) and np.isfinite(v).all() for v in seeds.values()),'Exact complete float64 seed package')
    with np.load(ROOT/material['original_component_package'],allow_pickle=False) as z:original={n:z[n].copy() for n in p['components']}
    require(all(np.array_equal(seeds[n],original[n].astype(np.float64)) for n in p['components']),'Lossless original component direction promotion')
    combined=seeds[p['components'][0]].copy()*p['coefficient']
    for name in p['components'][1:]:combined+=seeds[name]*p['coefficient']
    require(np.array_equal(combined,seeds['joint']),'Frozen fixed-order fulljoint seed')
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
    mel32=torch.from_numpy(bank['mel'][0:1,0].copy()).to(opt.device);hubert32=torch.from_numpy(bank['hubert'][0:1,0].copy()).to(opt.device)
    pid32=torch.nn.functional.one_hot(torch.tensor([1],device=opt.device),num_classes=30).float();length=torch.tensor([34],dtype=torch.long,device=opt.device)
    gt32=torch.zeros((1,34,192),dtype=torch.float32,device=opt.device);mask=torch.zeros_like(gt32,dtype=torch.bool);condition=dict(gt=gt32,outpainting_mask=mask)
    kwargs=dict(audio_emb=mel32.double(),length=length,person_id=pid32.double(),add_cond=dict(pretrain_aud_feat=hubert32.double()),y=condition,pe_type=opt.PE)
    diffusion=flow_module.FlowMatching(opt)
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:diffusion.set_axis_angle_stats(z['aa_mean'],z['aa_std'],141)
    require(diffusion.use_rk4 and diffusion.sample_steps==50,'Actual unchanged RK4/50 sampler')
    grid=torch.linspace(1.,0.,51,device=opt.device).cpu().numpy().copy();expected_times=[]
    for tc,tn in zip(grid[:-1],grid[1:]):
        tc=float(tc);tn=float(tn);dt=tn-tc
        expected_times.extend(float(np.float32(t)*np.float32(1000.)) for t in (tc,tc+.5*dt,tc+.5*dt,tn))
    parameters=list(model.named_parameters());require(len(parameters)==552 and all(v.dtype==dtype and v.grad is None for n,v in parameters),'Complete actual float64 parameter topology')
    modes={n:m.training for n,m in model.named_modules()};flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
    calls=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[];phase='normal';feature_values={};feature_calls={};current_time=None
    traces={n:[] for n in ['normal','checkpoint']+order};input_dtype_traces={n:[] for n in traces};initial_noises={}
    def observer(name):
        def observed(module,args):
            budget();require(not module.training and torch.is_grad_enabled()==(phase!='normal'),'Actual eval-mode phase');calls[name]+=1;require(calls[name]<=2200,'Original field cap')
        return observed
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(module.register_forward_pre_hook(observer(name)))
    def cast_inputs(value):
        if isinstance(value,torch.Tensor):return value.to(dtype=dtype) if value.is_floating_point() else value
        if isinstance(value,dict):return {n:cast_inputs(v) for n,v in value.items()}
        if isinstance(value,tuple):return tuple(cast_inputs(v) for v in value)
        return value
    class ActualFloat64Field(torch.nn.Module):
        def __init__(self,real):super().__init__();self.real=real
        def forward(self,x,**conditions):
            nonlocal current_time
            budget();require(conditions['timesteps'].dtype==torch.float32,'Original sampler timestep factory')
            current_time=float(conditions['timesteps'].detach().cpu().item());traces[phase].append(current_time);input_dtype_traces[phase].append(str(x.dtype))
            if phase in ('normal','checkpoint') and len(traces[phase])==1:
                require(x.dtype==torch.float32 and np.array_equal(x.detach().cpu().numpy(),first_reference['input_noise32']),'Exact original initial noise at sampler first velocity')
                initial_noises[phase]=x.detach().cpu().numpy().copy()
            return self.real(cast_inputs(x),**cast_inputs(conditions))
    field=ActualFloat64Field(model)
    def constant_bridge(name):
        def bridge(module,args):
            budget();require(len(args)==1 and args[0].dtype==torch.float32 and not args[0].requires_grad and current_time is not None,'Only original no-grad timefeatures')
            raw=args[0].detach().cpu().numpy().copy();key=(name,current_time)
            if key in feature_values:require(np.array_equal(raw,feature_values[key]),'Same actual timestep feature on forward/replay')
            else:feature_values[key]=raw
            feature_calls[name]=feature_calls.get(name,0)+1;require(feature_calls[name]<=2200,'Bounded actual timefeature calls')
            converted=args[0].double();require(torch.equal(converted.float(),args[0]),'Lossless original timefeature cast');return (converted,)
        return bridge
    time_modules={n:m for n,m in model.named_modules() if n=='time_embed' or n.endswith('.time_embed')}
    require(set(time_modules)=={'time_embed','encoder_exp.time_embed','encoder_ges.time_embed'},'Only actual time_embed modules')
    for name,module in time_modules.items():hooks.append(module.register_forward_pre_hook(constant_bridge(name)))
    records=[]
    def timed(stage,action):
        budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls);value=action();torch.cuda.synchronize();end=clock.sample();budget()
        delta={n:calls[n]-prior[n] for n in calls};require(all(v==200 for v in delta.values()),'Every stage200 complete real fields/submodules')
        records.append(dict(stage=stage,seconds=(end['tick']-start['tick'])/end['frequency_hz'],start=start,end=end,actual_counts=delta));print(json.dumps(dict(stage=stage,seconds=records[-1]['seconds'])),flush=True);return value
    def seed():torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    seed()
    with torch.no_grad():normal=timed('ordinary_RK4_50',lambda:diffusion.sample_with_inpaint(field,(1,34,192),kwargs,condition,progress=False,device=opt.device)).cpu().numpy().copy()
    phase='checkpoint';seed()
    class Recompute(torch.nn.Module):
        def __init__(self,real):super().__init__();self.real=real
        def forward(self,*args,**conditions):return cp.checkpoint(self.real,*args,use_reentrant=False,preserve_rng_state=True,**conditions)
    with cp.set_checkpoint_early_stop(False):output=timed('checkpoint_RK4_50',lambda:flow_module.FlowMatching.sample_with_inpaint.__wrapped__(diffusion,Recompute(field),(1,34,192),kwargs,condition,progress=False,device=opt.device))
    generated=output.detach().cpu().numpy().copy();require(normal.dtype==np.float64 and normal.shape==(1,34,192) and np.isfinite(normal).all() and np.array_equal(normal,generated),'Actual float64 full normal/checkpoint parity')
    require(traces['normal']==traces['checkpoint']==expected_times,'Original complete50-step RK4 timesteps preserved')
    with np.load(ROOT/material['previous_float64_output'],allow_pickle=False) as z:require(normal.tobytes()==z['normal_output'].tobytes() and generated.tobytes()==z['checkpoint_output'].tobytes(),'Complete original float64 output byte reproduction')
    committed=output[:,:30,:];joint=[None]*len(parameters);reference=[None]*len(parameters);digests={};rows=[];sample_meta=[];samples={n:[] for n in order+['reference']};offset=0;component_presence=[]
    def compare(name,param,a,b):
        row=dict(name=name,shape=list(param.shape),joint_None=a is None,reference_None=b is None)
        if a is None or b is None:return row
        af=a.numpy().reshape(-1);bf=b.numpy().reshape(-1);count=different=nonzero_a=nonzero_b=0;maximum=al2=bl2=dl2=dot=0.;examples=[]
        for start in range(0,len(af),262144):
            budget();aa=af[start:start+262144].astype(np.float64);bb=bf[start:start+262144].astype(np.float64);diff=np.abs(aa-bb);bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(bb)
            count+=int(np.count_nonzero(bad));different+=int(np.count_nonzero(aa!=bb));maximum=max(maximum,float(diff.max()));al2+=float(np.dot(aa,aa));bl2+=float(np.dot(bb,bb));dl2+=float(np.dot(aa-bb,aa-bb));dot+=float(np.dot(aa,bb));nonzero_a+=int(np.count_nonzero(aa));nonzero_b+=int(np.count_nonzero(bb))
            if len(examples)<3:
                for idx in np.flatnonzero(bad)[:3-len(examples)]:examples.append(dict(flat_index=start+int(idx),joint=float(aa[idx]),reference=float(bb[idx]),abs_diff=float(diff[idx]),allowed=float(p['gradient_atol']+p['gradient_rtol']*abs(bb[idx]))))
        row.update(coordinates=len(af),over_tolerance=count,different_coordinates=different,max_abs_diff=maximum,joint_L2=al2**.5,reference_L2=bl2**.5,diff_L2=dl2**.5,dot_product=dot,joint_nonzero=nonzero_a,reference_nonzero=nonzero_b,first_failures=examples);return row
    for i,label in enumerate(order):
        phase=label;cotangent=torch.from_numpy(seeds[label]).to(opt.device,dtype=dtype)
        gradients=timed('parameter_VJP_'+label,lambda:torch.autograd.grad(committed,[v for n,v in parameters],grad_outputs=cotangent,retain_graph=i<8,allow_unused=True))
        h=hashlib.sha256();connected=nonzero=0;sample_cursor=0
        for j,((name,param),g) in enumerate(zip(parameters,gradients)):
            budget();value=None if g is None else g.detach().cpu();require(value is None or value.dtype==torch.float64 and bool(torch.isfinite(value).all()),'Finite true float64 parameter VJP')
            h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(b'None' if value is None else memoryview(value.numpy()).cast('B'))
            connected+=value is not None;nonzero+=value is not None and bool(torch.count_nonzero(value))
            if value is not None:
                indices=sorted(set(k*(param.numel()-1)//7 for k in range(8)))
                if label=='joint':sample_meta.append(dict(name=name,shape=list(param.shape),start=offset,count=len(indices),flat_indices=indices));offset+=len(indices)
                else:
                    entry=sample_meta[sample_cursor];require(entry['name']==name and entry['shape']==list(param.shape) and entry['flat_indices']==indices,'All raw component samples share fixed parameter layout')
                samples[label].append(value.numpy().reshape(-1)[indices].copy());sample_cursor+=1
            require((value is None)==(joint[j] is None) if label!='joint' else True,'Every component/joint gradient topology identical')
            if label=='joint':joint[j]=value
            elif value is not None:
                # Digest and raw samples are taken before first-term scaling.
                if reference[j] is None:reference[j]=value.mul_(p['coefficient'])
                else:reference[j].add_(value,alpha=p['coefficient'])
            del value
        digests[label]=h.hexdigest()
        if label!='joint':
            require(sample_cursor==len(sample_meta),'Every component has full fixed sample coverage')
            component_presence.append(dict(component=label,connected=connected,nonzero=nonzero,gradient_digest=h.hexdigest()))
        del gradients,cotangent;require(all(v.grad is None for n,v in parameters),'Functional .grad remains None');budget()
    h=hashlib.sha256()
    for j,((name,param),a,b) in enumerate(zip(parameters,joint,reference)):
        rows.append(compare(name,param,a,b));h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(b'None' if b is None else memoryview(b.numpy()).cast('B'))
        if b is not None:
            indices=sorted(set(k*(param.numel()-1)//7 for k in range(8)));samples['reference'].append(b.numpy().reshape(-1)[indices].copy())
    digests['reference']=h.hexdigest();require(len(rows)==552,'Every actual parameter compared')
    jnorm=sum(r.get('joint_L2',0.)**2 for r in rows)**.5;rnorm=sum(r.get('reference_L2',0.)**2 for r in rows)**.5;dnorm=sum(r.get('diff_L2',0.)**2 for r in rows)**.5;dot=sum(r.get('dot_product',0.) for r in rows)
    summary=dict(parameter_tensor_count=552,total_parameter_coordinates=sum(v.numel() for n,v in parameters),over_tolerance_coordinates=sum(r.get('over_tolerance',0) for r in rows),over_tolerance_parameters=sum(r.get('over_tolerance',0)>0 for r in rows),different_coordinates=sum(r.get('different_coordinates',0) for r in rows),topology_failures=sum(r['joint_None']!=r['reference_None'] for r in rows),max_abs_diff=max(r.get('max_abs_diff',0.) for r in rows),joint_gradient_L2=jnorm,reference_gradient_L2=rnorm,difference_L2=dnorm,dot_product=dot,cosine=None if jnorm*rnorm==0 else dot/(jnorm*rnorm),relative_difference_L2=None if rnorm==0 else dnorm/rnorm)
    for hook in hooks:hook.remove()
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng);require(torch.equal(torch.get_rng_state(),cpu_rng) and torch.equal(torch.cuda.get_rng_state(),cuda_rng),'Original RNG restored')
    require(modes=={n:m.training for n,m in model.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'All mode flags unchanged')
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);after_roundtrip=roundtrip_hash();require(before==after and before_roundtrip==after_roundtrip==ENCODER,'Unchanged actualdtype state and original encoder value roundtrip')
    require(all(v==2200 for v in calls.values()) and all(v==2200 for v in feature_calls.values()) and len(records)==11,'Exactly2200 complete fields/timefeatures')
    for label in order:require(traces[label]==expected_times[::-1],'Every200 original replay timestamps in reverse order')
    require(input_dtype_traces['normal']==input_dtype_traces['checkpoint']==['torch.float32']+['torch.float64']*199,'Originalnoise then promoted64 RK4 states')
    for label in order:require(input_dtype_traces[label]==input_dtype_traces['checkpoint'][::-1],'Every original replay dtype identity')
    feature_times=sorted(set(expected_times));require(len(feature_values)==len(feature_times)*3,'Every timestep/module feature accounted')
    for name in time_modules:require(np.array_equal(feature_values[(name,1000.)],first_reference['timefeature_'+name]),'Original firstpoint features')
    exported=dict(normal_output=normal,checkpoint_output=generated,initial_noise_normal32=initial_noises['normal'],initial_noise_checkpoint32=initial_noises['checkpoint'],rk4_grid32=grid,expected_model_times32=np.asarray(expected_times,dtype=np.float32),timefeature_times32=np.asarray(feature_times,dtype=np.float32))
    exported.update({'seed_'+n:v for n,v in seeds.items()});exported.update({'trace_'+n:np.asarray(v,dtype=np.float32) for n,v in traces.items()});exported.update({'sample_'+n:np.concatenate(v) for n,v in samples.items()})
    exported.update({'timefeature_'+n:np.concatenate([feature_values[(n,t)] for t in feature_times],axis=0) for n in time_modules})
    with (OUT/'outputs_float64_v1.npz').open('xb') as f:np.savez_compressed(f,**exported)
    result=dict(status='COMPLETE_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION',case=case,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],state_hash_before=before,state_hash_after=after,state_roundtrip_before=before_roundtrip,state_roundtrip_after=after_roundtrip,
        output_parity_bitwise=True,previous_float64_output_byte_reproduction=True,records=records,actual_counts=calls,timefeature_calls=feature_calls,unique_timefeature_points=len(feature_times),original_noise_and_timegrid_preserved=True,
        timefeature_bridge='Original no-grad32 timefeatures losslessly cast into real64 Linear, actual timestep cache verifies all replays',input_dtype_traces=input_dtype_traces,
        parameter_VJPs=9,parameter_tensor_count=552,total_parameter_coordinates=summary['total_parameter_coordinates'],per_parameter_comparisons=rows,comparison_summary=summary,gradient_digests=digests,component_presence=component_presence,
        equivalence_matches=summary['over_tolerance_coordinates']==0 and summary['topology_failures']==0,sample_metadata=sample_meta,sample_coordinate_count=offset,
        sample_recipe='Unique floor(k*(numel-1)/7), k0..7, every connected parameter; rawjoint/each unweighted component/reference exported before mutation',
        artifact_binding=snapshot(NS+'/outputs_float64_v1.npz')['binding'],source_modules_executed=executed,all_modes_unchanged=True,RNG_restored=True,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,fixed_cotangent_not_live_loss=True,full_RK4_executed=True,original_four_window_gate='0/2 unchanged',
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del joint,reference,model,output,committed;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    save(f'worker_{case}_result.json',result);print(json.dumps(dict(status=result['status'],comparison=result['comparison_summary'])),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_RK4_COTANGENT')
