# -*- coding: utf-8 -*-
"""Real one-window RK4 fixed-cotangent parameter VJPs, zero updates, native owned GPU worker."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e270_real_rk4_cotangent_20261014_r2';OUT=ROOT/NS
SOURCE='assets/probe_e270_real_rk4_cotangent_r2.py'
PLAN='logs/e269_endpoint_float64_contrast_20261013/next_real_single_window_cotangent_design_v1.json'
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
    for b in plan['sources']+[plan['prerequisite_binding']]:require(snapshot(b['path'])['binding']==b,'Prior source/review identity')
    config='bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json'
    expected=dict(path=config,bytes=7033,sha256='6e908f185973bf23be2fb21c8ed90970ef1c53be44fab7bcb2c9bdf8ce0e8011')
    materials=[]
    for role,b in zip(('config','checkpoint','bank','cotangents'),[expected,plan['checkpoint_expected_historical_binding']]+plan['material_bindings']):
        row=snapshot(b['path']);require(row['binding']==b,'Full material identity');materials.append(dict(role=role,**row))
    files=set(common.HELPERS)|{SOURCE}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Source closure cap')
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Bound physical GPU with 8GiB free')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e270_real_rk4_cotangent_20261014').iterdir()) if x.is_file()]
    protected += [snapshot('assets/probe_e270_real_rk4_cotangent_v1.py')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e269_endpoint_float64_contrast_20261013').iterdir()) if x.is_file()]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_REAL_FIRST_COMMIT_FIXED_COTANGENT',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['cold'],seed=144123,source_index=0,window_index=0,speaker=1,external_speaker_id=2,
        input_shape=[1,34,192],commit_frames=30,components=['gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk'],
        coefficient=.125,gradient_atol=1e-6,gradient_rtol=1e-4,field_call_cap=2200,parameter_VJPs=9,
        sampler='Original unwrapped sample_with_inpaint for differentiable graph; real RK4/50 and per-field nonreentrant checkpoint',
        checkpoint_early_stop=False,preserve_rng_state=True,model_mode='eval',precision='float32',
        seed_recipe='Saved full60 float64 endpoint components cropped to first30 all192, each cast float32, joint/reference fixed-order CPU float32 mul/add alpha=.125',
        fixed_cotangent_not_fresh_loss=True,partial_graph=True,owner_seconds=600,worker_seconds=240,watchdog_seconds=270,
        host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,reserve_bytes=1<<20,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,
        quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,original_full_RK4_gradient_gates='0/2 unchanged',preflight_GPU=inventory.stdout.decode()))
    save('implementation_review_v1.json',dict(status='AUTHOR_REVIEW_READY_BOUNDED_EXECUTION',independent_review=False,
        protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],counts='200 normal +200 checkpoint initial +9*200 full replay =2200',
        gradient_storage='Joint CPU float32 and online reference CPU float32, one current returned VJP; no full gradient export',
        stopping='Original QPC deadlines, STOP.json, owned Job RSS, CUDA allocator cap and owned process cleanup',
        scope='Real model fixed-seed pullback isolation; computation completion separate from numerical pass',user_authorization='Latest direct continuation for bounded local diagnosis'))
    print('PREPARED_E270_REAL_RK4_PARAMETER_VJP')


def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['cold'] and p['parameter_VJPs']==9 and p['field_call_cap']==2200 and p['optimizer_updates']==0,'Frozen bounded real plan')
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
                result=load(f'worker_{case}_result.json');require(result['status']=='COMPLETE_REAL_RK4_PARAMETER_VJP_DIAGNOSIS' and result['case']==case,'Complete real pair result')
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
    status='COMPLETE_REAL_RK4_PARAMETER_VJP_DIAGNOSIS' if not errors and len(results)==1 else 'FAIL_REAL_RK4_PARAMETER_VJP_DIAGNOSIS'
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
    committed=output[:,:30,:];reference=[None]*len(parameters);joint=None;component_presence=[]
    def digest(values):
        h=hashlib.sha256()
        for (name,param),value in zip(parameters,values):
            h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(b'None' if value is None else memoryview(value.numpy()).cast('B'))
        return h.hexdigest()
    for i,name in enumerate(['joint']+p['components']):
        phase='vjp';cotangent=(joint_seed if name=='joint' else seeds[name]).to(opt.device)
        gradients=timed('parameter_VJP_'+name,lambda:torch.autograd.grad(committed,[v for n,v in parameters],grad_outputs=cotangent,retain_graph=i<8,allow_unused=True))
        values=[None if g is None else g.detach().cpu() for g in gradients];del gradients,cotangent
        require(all(v is None or bool(torch.isfinite(v).all()) for v in values),'Every actual parameter gradient finite')
        if name=='joint':joint=values;records[-1]['gradient_digest']=digest(joint)
        else:
            component_presence.append(dict(component=name,connected=sum(v is not None for v in values),nonzero=sum(v is not None and bool(torch.count_nonzero(v)) for v in values),gradient_digest=digest(values)))
            for j,value in enumerate(values):
                if value is not None:
                    if reference[j] is None:reference[j]=value.mul_(p['coefficient'])
                    else:reference[j].add_(value,alpha=p['coefficient'])
            del values
        require(all(v.grad is None for n,v in parameters),'Functional zero-update VJPs');budget()
    reference_digest=digest(reference);joint_digest=digest(joint);comparisons=[]
    for (name,param),a,b in zip(parameters,joint,reference):
        row=dict(name=name,shape=list(param.shape),joint_None=a is None,reference_None=b is None)
        if a is not None and b is not None:
            af=a.numpy().reshape(-1);bf=b.numpy().reshape(-1);count=0;different=0;maximum=0.;al2=0.;bl2=0.;nonzero_a=0;nonzero_b=0;examples=[]
            for start in range(0,len(af),262144):
                budget();aa=af[start:start+262144].astype(np.float64);bb=bf[start:start+262144].astype(np.float64)
                diff=np.abs(aa-bb);bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(bb)
                count+=int(np.count_nonzero(bad));different+=int(np.count_nonzero(aa!=bb));maximum=max(maximum,float(diff.max()))
                al2+=float(np.dot(aa,aa));bl2+=float(np.dot(bb,bb));nonzero_a+=int(np.count_nonzero(aa));nonzero_b+=int(np.count_nonzero(bb))
                if len(examples)<3:
                    for idx in np.flatnonzero(bad)[:3-len(examples)]:examples.append(dict(flat_index=start+int(idx),joint=float(aa[idx]),reference=float(bb[idx]),abs_diff=float(diff[idx]),allowed=float(p['gradient_atol']+p['gradient_rtol']*abs(bb[idx]))))
            row.update(coordinates=len(af),over_tolerance=count,different_coordinates=different,max_abs_diff=maximum,joint_L2=al2**.5,reference_L2=bl2**.5,joint_nonzero=nonzero_a,reference_nonzero=nonzero_b,first_failures=examples)
        comparisons.append(row)
    for hook in hooks:hook.remove()
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
    require(torch.equal(torch.get_rng_state(),cpu_rng) and torch.equal(torch.cuda.get_rng_state(),cuda_rng),'Original RNG state restored')
    require(modes=={n:m.training for n,m in model.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'All mode flags unchanged')
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER,'Complete model/buffer unchanged')
    require(all(x==2200 for x in calls.values()) and len(records)==11,'Complete bounded field count')
    arrays_out=dict(normal_output=normal,checkpoint_output=generated,joint_seed=joint_seed.numpy(),reference64_seed=seed_reference64)
    arrays_out.update({n:seeds[n].numpy() for n in p['components']})
    with (OUT/'outputs_and_seeds_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays_out)
    topology_failures=sum(x['joint_None']!=x['reference_None'] for x in comparisons)
    total_bad=sum(x.get('over_tolerance',0) for x in comparisons)
    result=dict(status='COMPLETE_REAL_RK4_PARAMETER_VJP_DIAGNOSIS',case=case,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],state_hash_before=before,state_hash_after=after,
        output_parity_bitwise=True,records=records,actual_counts=calls,parameter_VJPs=9,parameter_tensor_count=len(parameters),per_parameter_comparisons=comparisons,component_presence=component_presence,
        total_parameter_coordinates=sum(v.numel() for n,v in parameters),over_tolerance_coordinates=total_bad,over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in comparisons),
        different_coordinates=sum(x.get('different_coordinates',0) for x in comparisons),max_abs_diff=max(x.get('max_abs_diff',0.) for x in comparisons),topology_failures=topology_failures,
        equivalence_matches=not topology_failures and total_bad==0,joint_gradient_digest=joint_digest,reference_gradient_digest=reference_digest,seed_quantization=seed_quantization,
        artifact_binding=snapshot(NS+'/outputs_and_seeds_v1.npz')['binding'],source_modules_executed=executed,all_modes_unchanged=True,RNG_restored=True,
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False,fixed_cotangent_not_live_loss=True,original_four_window_gate='0/2 unchanged',
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del joint,reference,model,output,committed;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    save(f'worker_{case}_result.json',result);print(json.dumps(dict(status=result['status'],over_tolerance=total_bad,parameters=result['over_tolerance_parameters'])),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_RK4_COTANGENT')
