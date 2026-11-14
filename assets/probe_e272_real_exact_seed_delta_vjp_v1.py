# -*- coding: utf-8 -*-
"""Real one-window RK4 fixed-cotangent parameter VJPs, zero updates, native owned GPU worker."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e272_real_exact_seed_delta_vjp_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e272_real_exact_seed_delta_vjp_v1.py'
PREV='logs/e271_real_rk4_precision_control_20261014'
PLAN=PREV+'/next_exact_seed_delta_vjp_design_v1.json'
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
    previous=json.loads((ROOT/PREV/'worker_cold_result.json').read_bytes())
    materials=[]
    for role,b in zip(('config','checkpoint','bank','cotangents'),plan['material_bindings']):
        row=snapshot(b['path']);require(row['binding']==b,'Full material identity');materials.append(dict(role=role,**row))
    for role,path in [('baseline_result',PREV+'/worker_cold_result.json'),('baseline_arrays',PREV+'/outputs_and_seeds_v1.npz')]:materials.append(dict(role=role,**snapshot(path)))
    for row in old['sources']:verify(row)
    materials.append(dict(role='seed_package',**snapshot(plan['seed_package_binding']['path'])))
    require(materials[-1]['binding']==plan['seed_package_binding'],'Exact full seed package')
    N=previous['total_parameter_coordinates'];persistent=N*8
    largest=max(__import__('math').prod(x['shape']) for x in previous['per_parameter_comparisons']['control_vs_baseline'])*4
    budget_review=dict(parameter_coordinates=N,persistent_CPU_gradient_bytes=persistent,temporary_CPU_gradient_bytes=largest,
        storage='Two CPUfloat32 maps baseline/control; delta streamed one parameter at a time; comparison blocksfloat64; fixed8 evenly spaced samples per parameter',host_rss_cap_bytes=6<<30,cap_unchanged=True)
    require(persistent+(2<<30)+(256<<20)<6<<30,'Reviewed storage headroom')
    files=set(common.HELPERS)|{SOURCE}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Source closure cap')
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Bound physical GPU with 8GiB free')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md'),snapshot('assets/probe_e271_real_rk4_precision_control_v1.py')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/PREV).iterdir()) if x.is_file()]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_REAL_EXACT_SEED_DELTA_VJP',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['cold'],seed=144123,source_index=0,window_index=0,speaker=1,external_speaker_id=2,
        input_shape=[1,34,192],commit_frames=30,components=['gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk'],
        coefficient=.125,gradient_atol=1e-6,gradient_rtol=1e-4,field_call_cap=1000,parameter_VJPs=3,
        sampler='Original unwrapped sample_with_inpaint for differentiable graph; real RK4/50 and per-field nonreentrant checkpoint',
        checkpoint_early_stop=False,preserve_rng_state=True,model_mode='eval',precision='float32',
        seed_recipe='Frozen baseline/control and exactfloat32 delta from full30x192 seed package; loss not recomputed.',
        VJP_order=['baseline','control','delta'],storage_budget_review=budget_review,
        fixed_cotangent_not_fresh_loss=True,partial_graph=True,owner_seconds=360,worker_seconds=180,watchdog_seconds=200,
        host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,reserve_bytes=1<<20,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,
        quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,original_full_RK4_gradient_gates='0/2 unchanged',preflight_GPU=inventory.stdout.decode()))
    save('implementation_review_v1.json',dict(status='AUTHOR_REVIEW_READY_BOUNDED_EXECUTION',independent_review=False,
        protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],counts='200 normal +200 checkpoint initial +3*200 full replay =1000',
        gradient_storage='Persist baseline/controlfloat32 CPU maps; stream delta; allparameter blocked comparison and fixed8 raw samplecoordinates; no fullgradient export',
        stopping='Original QPC deadlines, STOP.json, owned Job RSS, CUDA allocator cap and owned process cleanup',
        scope='Real model fixed-seed pullback isolation; computation completion separate from numerical pass',user_authorization='Latest direct continuation for bounded local diagnosis'))
    print('PREPARED_E272_REAL_EXACT_SEED_DELTA_VJP')


def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['cold'] and p['parameter_VJPs']==3 and p['field_call_cap']==1000 and p['optimizer_updates']==0,'Frozen bounded real plan')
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
                result=load(f'worker_{case}_result.json');require(result['status']=='COMPLETE_REAL_EXACT_SEED_DELTA_VJP' and result['case']==case,'Complete real pair result')
                require(result['state_hash_before']==result['state_hash_after']==ENCODER and result['optimizer_updates']==0,'Restored full original encoder')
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
    status='COMPLETE_REAL_EXACT_SEED_DELTA_VJP' if not errors and len(results)==1 else 'FAIL_REAL_EXACT_SEED_DELTA_VJP'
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
    before=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==ENCODER,'Full loaded state')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in ('mel','hubert','speaker','aa_mean','aa_std')}
    require(arrays['mel'].shape==(2,5,34,128) and arrays['hubert'].shape==(2,5,34,1024) and arrays['speaker'].shape==(2,5,1),'Original Scott bank shapes')
    require(int(arrays['speaker'][0,0,0])==p['speaker'],'Original Scott speaker')
    mel=torch.from_numpy(arrays['mel'][0:1,0].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][0:1,0].copy()).to(opt.device)
    speaker=torch.tensor([p['speaker']],device=opt.device,dtype=torch.long)
    condition=dict(gt=torch.zeros((1,34,192),device=opt.device),outpainting_mask=torch.zeros((1,34,192),dtype=torch.bool,device=opt.device))
    kwargs=dict(audio_emb=mel,length=torch.full((1,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=30).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
    diffusion=flow_module.FlowMatching(opt);diffusion.set_axis_angle_stats(arrays['aa_mean'],arrays['aa_std'],141)
    require(diffusion.use_rk4 and diffusion.sample_steps==50,'Actual RK4/50')
    with np.load(ROOT/material['cotangents'],allow_pickle=False) as z:high={k:z[k].copy() for k in p['components']+['joint','reference']}
    require(all(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all() for v in high.values()),'Complete archived float64 cotangents')
    seeds={n:torch.from_numpy(high[n][:,:30,:].astype(np.float32).copy()) for n in p['components']}
    def weighted(values):
        result=values[0].clone().mul_(p['coefficient'])
        for value in values[1:]:result.add_(value,alpha=p['coefficient'])
        return result
    joint_seed=weighted([seeds[n] for n in p['components']])
    seed_reference64=high[p['components'][0]][:,:30,:].copy()*.125
    for name in p['components'][1:]:seed_reference64+=high[name][:,:30,:]*.125
    seed_quantization={n:dict(max_abs_cast_error=float(np.abs(seeds[n].numpy().astype(np.float64)-high[n][:,:30,:]).max()),nonzero_coordinates=int(np.count_nonzero(seeds[n].numpy()))) for n in p['components']}
    seed_quantization['joint_sum']=dict(max_abs_total_error=float(np.abs(joint_seed.numpy().astype(np.float64)-seed_reference64).max()),
        max_abs_sum_error_after_cast=float(np.abs(joint_seed.numpy().astype(np.float64)-sum(seeds[n].numpy().astype(np.float64)*.125 for n in p['components'])).max()))
    parameters=list(model.named_parameters());require(len(parameters)==552 and all(v.grad is None for n,v in parameters),'Complete actual parameter list without accumulated gradients')
    modes={n:m.training for n,m in model.named_modules()};flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
    calls=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[];phase='normal'
    def observer(name):
        def observed(module,args):
            budget();require(not module.training and torch.is_grad_enabled()==(phase!='normal'),'Actual eval-mode field and phase')
            calls[name]+=1;require(calls[name]<=p['field_call_cap'],'Real field cap')
        return observed
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:hooks.append(module.register_forward_pre_hook(observer(name)))
    class Recompute(torch.nn.Module):
        def __init__(self,real):super().__init__();self.real=real
        def forward(self,*args,**conditions):return cp.checkpoint(self.real,*args,use_reentrant=False,preserve_rng_state=True,**conditions)
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();records=[]
    def seed():torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    def timed(stage,action):
        budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls);value=action();torch.cuda.synchronize();end=clock.sample();budget()
        counts={n:calls[n]-prior[n] for n in calls};require(all(x==200 for x in counts.values()),'Exactly 200 real field and submodule calls per stage')
        records.append(dict(stage=stage,seconds=(end['tick']-start['tick'])/end['frequency_hz'],start=start,end=end,actual_counts=counts,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        print(json.dumps(dict(stage=stage,seconds=records[-1]['seconds'],actual_counts=counts)),flush=True);return value
    seed();normal=timed('normal_RK4_50',lambda:diffusion.sample_with_inpaint(model,(1,34,192),kwargs,condition,progress=False,device=opt.device)).detach().cpu().numpy().copy()
    require(normal.shape==(1,34,192) and np.isfinite(normal).all(),'Finite complete normal output')
    phase='checkpoint';seed()
    with cp.set_checkpoint_early_stop(False):
        output=timed('checkpoint_RK4_50',lambda:flow_module.FlowMatching.sample_with_inpaint.__wrapped__(diffusion,Recompute(model),(1,34,192),kwargs,condition,progress=False,device=opt.device))
    generated=output.detach().cpu().numpy().copy();require(np.array_equal(normal,generated),'Bitwise real normal/checkpoint output parity')
    prior=json.loads((ROOT/material['baseline_result']).read_bytes())
    with np.load(ROOT/material['baseline_arrays'],allow_pickle=False) as z:
        require(np.array_equal(normal,z['normal_output']) and np.array_equal(generated,z['checkpoint_output']) and np.array_equal(joint_seed.numpy(),z['joint_seed']),'Original local output and baseline seed bitwise reproduced')
    with np.load(ROOT/material['seed_package'],allow_pickle=False) as z:seed_arrays={k:z[k].copy() for k in z.files}
    require(set(seed_arrays)=={'baseline','control','delta'} and all(x.shape==(1,30,192) and x.dtype==np.float32 and np.isfinite(x).all() for x in seed_arrays.values()),'Complete frozen seeds')
    require(np.array_equal(seed_arrays['baseline'],joint_seed.numpy()),'Original baseline seed')
    exact=seed_arrays['control'].astype(np.float64)-seed_arrays['baseline'].astype(np.float64)
    require(np.array_equal(exact,seed_arrays['delta'].astype(np.float64)) and np.count_nonzero(exact)==6,'Every seed delta exactfloat32, allcoordinates retained')
    with np.load(ROOT/material['baseline_arrays'],allow_pickle=False) as z:require(np.array_equal(seed_arrays['control'],z['control_seed']),'Original control seed')
    plan=json.loads((ROOT/PLAN).read_bytes());committed=output[:,:30,:];maps={};digests={};rows=[];baseline_rows=[];sample_meta=[];samples={k:[] for k in ('baseline','control','delta','observed_difference')};sample_offset=0
    def update_digest(h,name,param,value):
        h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(b'None' if value is None else memoryview(value.numpy()).cast('B'))
    def compare(name,param,a,b):
        row=dict(name=name,shape=list(param.shape),joint_None=a is None,reference_None=b is None)
        if a is None or b is None:return row
        af=a.numpy().reshape(-1);bf=b.numpy().reshape(-1);count=different=nonzero_a=nonzero_b=0;maximum=al2=bl2=dl2=dot=0.;examples=[]
        for start in range(0,len(af),262144):
            budget();aa=af[start:start+262144].astype(np.float64);bb=bf[start:start+262144].astype(np.float64);signed=aa-bb;diff=np.abs(signed);bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(bb)
            count+=int(np.count_nonzero(bad));different+=int(np.count_nonzero(aa!=bb));maximum=max(maximum,float(diff.max()))
            al2+=float(np.dot(aa,aa));bl2+=float(np.dot(bb,bb));dl2+=float(np.dot(signed,signed));dot+=float(np.dot(aa,bb));nonzero_a+=int(np.count_nonzero(aa));nonzero_b+=int(np.count_nonzero(bb))
            if len(examples)<3:
                for idx in np.flatnonzero(bad)[:3-len(examples)]:examples.append(dict(flat_index=start+int(idx),joint=float(aa[idx]),reference=float(bb[idx]),abs_diff=float(diff[idx]),allowed=float(p['gradient_atol']+p['gradient_rtol']*abs(bb[idx]))))
        row.update(coordinates=len(af),over_tolerance=count,different_coordinates=different,max_abs_diff=maximum,joint_L2=al2**.5,reference_L2=bl2**.5,diff_L2=dl2**.5,dot_product=dot,joint_nonzero=nonzero_a,reference_nonzero=nonzero_b,first_failures=examples)
        return row
    for i,label in enumerate(['baseline','control','delta']):
        phase='vjp';cotangent=torch.from_numpy(seed_arrays[label]).to(opt.device)
        gradients=timed('parameter_VJP_'+label,lambda:torch.autograd.grad(committed,[v for n,v in parameters],grad_outputs=cotangent,retain_graph=i<2,allow_unused=True))
        h=hashlib.sha256();values=[]
        for j,((name,param),g) in enumerate(zip(parameters,gradients)):
            budget();value=None if g is None else g.detach().cpu()
            require(value is None or value.dtype==torch.float32 and bool(torch.isfinite(value).all()),'Every actual parameter gradient finite')
            update_digest(h,name,param,value)
            if label!='delta':
                values.append(value)
                if label=='control':baseline_rows.append(compare(name,param,value,maps['baseline'][j]))
            else:
                a,b=maps['baseline'][j],maps['control'][j]
                require((value is None)==(a is None)==(b is None),'All actual gradient connection identities')
                observed=None if a is None else b.double()-a.double()
                rows.append(compare(name,param,value,observed))
                if value is not None:
                    indices=sorted(set(k*(param.numel()-1)//7 for k in range(8)))
                    sample_meta.append(dict(name=name,shape=list(param.shape),start=sample_offset,count=len(indices),flat_indices=indices));sample_offset+=len(indices)
                    for key,tensor in [('baseline',a),('control',b),('delta',value),('observed_difference',observed)]:samples[key].append(tensor.numpy().reshape(-1)[indices].copy())
                del observed
            del value
        digests[label]=h.hexdigest()
        if label!='delta':maps[label]=values
        del values,gradients,cotangent;require(all(v.grad is None for n,v in parameters),'Functional zero-update .grad identity');budget()
    require(digests['baseline']==plan['expected_gradient_digests']['baseline'] and digests['control']==plan['expected_gradient_digests']['control'],'Complete original two large VJPs bitwise content reproduced')
    for current,old in zip(baseline_rows,prior['per_parameter_comparisons']['control_vs_baseline']):require({k:current[k] for k in old}==old,'Every previous control-versus-baseline parameter metric reproduced')
    require(len(rows)==len(baseline_rows)==552,'Every actual named parameter covered')
    delta_l2=sum(x.get('joint_L2',0.)**2 for x in rows)**.5;observed_l2=sum(x.get('reference_L2',0.)**2 for x in rows)**.5;residual_l2=sum(x.get('diff_L2',0.)**2 for x in rows)**.5;dot=sum(x.get('dot_product',0.) for x in rows)
    summary=dict(parameter_tensor_count=552,total_parameter_coordinates=sum(v.numel() for n,v in parameters),over_tolerance_coordinates=sum(x.get('over_tolerance',0) for x in rows),
        over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),different_coordinates=sum(x.get('different_coordinates',0) for x in rows),topology_failures=sum(x['joint_None']!=x['reference_None'] for x in rows),
        max_abs_diff=max(x.get('max_abs_diff',0.) for x in rows),actual_delta_VJP_L2=delta_l2,observed_large_VJP_difference_L2=observed_l2,residual_L2=residual_l2,dot_product=dot,
        cosine=None if delta_l2==0 or observed_l2==0 else dot/(delta_l2*observed_l2),actual_delta_to_observed_L2_ratio=None if observed_l2==0 else delta_l2/observed_l2,
        residual_to_observed_L2_ratio=None if observed_l2==0 else residual_l2/observed_l2)
    for hook in hooks:hook.remove()
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
    require(torch.equal(torch.get_rng_state(),cpu_rng) and torch.equal(torch.cuda.get_rng_state(),cuda_rng),'Original RNG state restored')
    require(modes=={n:m.training for n,m in model.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'All mode flags unchanged')
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER,'Complete model/buffer unchanged')
    require(all(x==1000 for x in calls.values()) and len(records)==5,'Exact complete field count')
    arrays_out=dict(normal_output=normal,checkpoint_output=generated,baseline_seed=seed_arrays['baseline'],control_seed=seed_arrays['control'],delta_seed=seed_arrays['delta'])
    arrays_out.update({'sample_'+k:np.concatenate(v) for k,v in samples.items()})
    require(all(np.isfinite(v).all() for v in arrays_out.values()),'Every exported array finite')
    with (OUT/'outputs_seeds_and_fixed_samples_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays_out)
    result=dict(status='COMPLETE_REAL_EXACT_SEED_DELTA_VJP',case=case,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],state_hash_before=before,state_hash_after=after,
        output_parity_bitwise=True,baseline_output_and_seed_reproduced=True,baseline_control_gradient_content_and_metrics_reproduced=True,
        records=records,actual_counts=calls,parameter_VJPs=3,parameter_tensor_count=552,total_parameter_coordinates=summary['total_parameter_coordinates'],
        per_parameter_comparisons=rows,baseline_control_comparisons=baseline_rows,comparison_summary=summary,gradient_digests=digests,
        seed_delta_exact_float32=True,seed_delta_nonzero_coordinates=6,sample_metadata=sample_meta,sample_coordinate_count=sample_offset,
        sample_recipe='All connected named parameters, sorted unique floor(k*(numel-1)/7) for k0..7; fixed before metrics, no failing-coordinate selection',
        artifact_binding=snapshot(NS+'/outputs_seeds_and_fixed_samples_v1.npz')['binding'],source_modules_executed=executed,all_modes_unchanged=True,RNG_restored=True,
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,fixed_cotangent_not_live_loss=True,network_precision='float32 unchanged',original_four_window_gate='0/2 unchanged',
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del maps,model,output,committed;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    save(f'worker_{case}_result.json',result);print(json.dumps(dict(status=result['status'],comparison=result['comparison_summary'])),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_RK4_COTANGENT')
