# -*- coding: utf-8 -*-
"""Real self-history40+20 live objective cost; exact outsidegraph warmup; zero updates."""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
NS='logs/e280_live_self_history_cost_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e280_live_self_history_cost_v1.py'
PLAN='logs/e279_live_cold_full_weighted_reference_20261014_r2/next_self_history_full_live_cost_design_v1.json'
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
    common.framework_free();require(not OUT.exists(),'Fresh self-history cost namespace')
    plan=json.loads((ROOT/PLAN).read_bytes())
    for b in [plan['parent_binding']]+plan['core_bindings']:require(snapshot(b['path'])['binding']==b,'Actual reviewed cold/reference and self core binding')
    require(plan['field_cap']==2800 and plan['parameter_VJPs']==1 and plan['original_case']['mode']=='self_history','Exact original self cost scope')
    prev=json.loads((ROOT/'logs/e279_live_cold_full_weighted_reference_20261014_r2/protocol_v1.json').read_bytes());materials=prev['materials']
    for row in materials:verify(dict(binding=row['binding'],identity=row['identity']))
    files=set(common.HELPERS)|{SOURCE,'assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py'}
    for folder in ('models','datasets','utils','trainers'):files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(x) for x in sorted(files)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Bounded actual source closure')
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')];require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Original physical GPU8GiB free')
    protected=[snapshot(PLAN),snapshot('article/thesis_draft.md')]
    protected += [snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e279_live_cold_full_weighted_reference_20261014_r2').iterdir()) if x.is_file()]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_REAL_SELF_HISTORY_FULL40_PLUS20_COST',sources=sources,materials=materials,protected=protected,
        plan_binding=snapshot(PLAN)['binding'],order=['self_history'],original_case=plan['original_case'],seed=144123,input_shape=[1,34,192],full_commit_shape=[1,40,192],entry_history_shape=[1,20,192],
        coefficient=.125,engineering_only=True,parameter_VJPs=1,field_cap=2800,stage_calls=[1000,1000,800],
        owner_seconds=600,worker_seconds=480,watchdog_seconds=505,host_rss_bytes=6<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,reserve_bytes=1<<20,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,derived_float64_encoder_sha256=prev['derived_float64_encoder_sha256'],
        sampler=prev['sampler'],losses='Original self_history compute_rollout_objectives on new40 commits +20 detachedsame-model warm history, trueGT30:70/history10:30, dt1/15 block10 all8',
        grad_phase_contract='Ordinary1000 no-grad; checkpoint200 no-grad warm+800 grad active; jointbackward800 active-only; internal3 prefixes double/full grad',
        optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,quality='NOT_EVALUATED',independent_review=False,
        original_float32_gate='0/2 unchanged',new_float64_weighted_reference_cases='cold PASS; self8-component reference not tested',preflight_GPU=inventory.stdout.decode()))
    save('implementation_review_v1.json',dict(status='AUTHOR_READY_BOUNDED_ORIGINAL_SELF_FULL_LIVE_COST',independent_review=False,
        protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],real_fields='Two initial paths each warm200+active800, one active800 replay=2800',
        history='Actual original warmup outsidegraph, no warm replay; 40 actual new commits with separate20 history; no padded/shortened unit',
        storage='Stream full one joint gradient metrics/digest +fixed8 samples per parameter, no two resident full CPU maps',
        stopping='Existing valid600 QPC cap, fixed480 worker, owned Job/STOP/RSS/CUDA/export and original Popen close'))
    print('PREPARED_E280_ORIGINAL_SELF_HISTORY_FULL40_PLUS20_COST')

def check(p):
    for row in p['sources']:verify(row)
    require(p['order']==['self_history'] and p['optimizer_updates']==0,'Exact bounded diagnostic')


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
                result=load(f'worker_{case}_result.json');require(result['status']=='PASS_REAL_LIVE_SELF_HISTORY_FULL_COST' and result['case']==case,'Complete real pair result')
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
    status='PASS_ONE_REAL_FULL_SELF_HISTORY_LIVE_COST' if not errors and len(results)==1 else 'FAIL_REAL_FULL_SELF_HISTORY_LIVE_COST'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak,optimizer_updates=0,training_authorized=False,
        complete_RK4_graph_gradient_gates='0/2 unchanged',full_live_self_history_cost_cases=len(results),quality='NOT_EVALUATED',training_admission='NO_GO',independent_review=False)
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
    calls=dict(joint=0,audio=0,expression=0,gesture=0);phase='ordinary';traces={s:[] for s in ('ordinary','checkpoint','joint_backward')};time_features={};feature_calls={};hooks=[];records=[];stage_start=dict(calls);grad_traces={s:[] for s in traces};prefix_grad_traces={s:[] for s in traces};prefix_known_traces={s:[] for s in traces}
    def observer(name):
        def hook(module,args):
            budget();index=calls[name]-stage_start[name];expected_grad=(phase=='joint_backward' or phase=='checkpoint' and index>=200)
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
        require(all(v==(800 if phase=='joint_backward' else 1000) for v in delta.values()),'Actual200warm+800active forward, active800 replay per stage')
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
    joint_value=float(joint.detach());phase='joint_backward'
    gradients=timed('one_real_full_joint_parameter_VJP',lambda:torch.autograd.grad(joint,[v for n,v in parameters],allow_unused=True))
    digest=hashlib.sha256();metrics=[];layout=[];samples=[];offset=0
    for (name,param),g in zip(parameters,gradients):
        budget();require(g is not None and g.dtype==torch.float64 and bool(torch.isfinite(g).all()),'Actual finite full connected parameter VJP: '+name)
        value=g.detach().cpu().numpy();flat=value.reshape(-1);digest.update(name.encode());digest.update(str(tuple(param.shape)).encode());digest.update(memoryview(value).cast('B'))
        n2=0.;nz=0;maximum=0.
        for start in range(0,len(flat),262144):
            budget();part=flat[start:start+262144];n2+=float(np.dot(part,part));nz+=int(np.count_nonzero(part));maximum=max(maximum,float(np.abs(part).max()))
        metrics.append(dict(name=name,shape=list(param.shape),coordinates=param.numel(),gradient_None=False,nonzero=nz,L2=n2**.5,max_abs=maximum))
        inds=sorted(set(k*(param.numel()-1)//7 for k in range(8)));layout.append(dict(name=name,start=offset,count=len(inds),indices=inds));samples.append(flat[inds].copy());offset+=len(inds);del value
    require(len(metrics)==552 and sum(x['coordinates'] for x in metrics)==156042224 and all(v.grad is None for n,v in parameters),'All complete parameters, functional gradients only')
    require(calls==dict(joint=2800,audio=2800,expression=2800,gesture=2800) and all(x==2800 for x in feature_calls.values()),'All full real field/module/timefeature counts')
    require(traces['joint_backward']==traces['checkpoint'][200:][::-1],'Every full original timepoint replayed in reverse order')
    for name,rows in time_features.items():require(rows['ordinary']==rows['checkpoint'] and rows['joint_backward']==rows['checkpoint'][200:][::-1],'Exact full actual timefeatures on all replays')
    require(grad_traces['ordinary']==[False]*1000 and grad_traces['checkpoint']==[False]*200+[True]*800 and grad_traces['joint_backward']==[True]*800,'Exactly no-grad warm/grad active, no warm replay')
    require(prefix_grad_traces['checkpoint']==[False]*400+[True]*600 and prefix_grad_traces['joint_backward']==prefix_grad_traces['checkpoint'][200:][::-1],'Actual entry history constant and all later generated histories full grad')
    require(prefix_known_traces['ordinary']==prefix_known_traces['checkpoint']==[0]*200+[20]*800 and prefix_known_traces['joint_backward']==[20]*800,'All actual original warm/active known20 masks')
    for h in hooks:h.remove()
    require(modes=={n:m.training for n,m in field.named_modules()} and flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'All original module/mode flags restored')
    require(torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state()),'Original entering CPU/CUDA RNG restored')
    del gradients,joint;gc.collect();torch.cuda.empty_cache()
    after=hasher.nested_tensor_hash(model.state_dict(),torch,check=budget);require(after==before,'Actual full double model/buffer state unchanged')
    roundtrip=hasher.nested_tensor_hash({n:v.to(original_dtypes[n]) for n,v in model.state_dict().items()},torch,check=budget);require(roundtrip==ENCODER,'Actual E9 source-value roundtrip unchanged')
    arrays=dict(ordinary_full_commit=normal_output,checkpoint_full_commit=generated,joint_gradient_samples=np.concatenate(samples),
        true_target=bank['gt_normalized'][0,30:70].copy(),true_history=bank['gt_normalized'][0,10:30].copy(),ordinary_warm=normal_warm,checkpoint_warm=warm,ordinary_prediction_history=normal_history,checkpoint_prediction_history=history,
        grad_trace_ordinary=np.asarray(grad_traces['ordinary'],dtype=np.bool_),grad_trace_checkpoint=np.asarray(grad_traces['checkpoint'],dtype=np.bool_),grad_trace_joint_backward=np.asarray(grad_traces['joint_backward'],dtype=np.bool_),
        prefix_grad_trace_checkpoint=np.asarray(prefix_grad_traces['checkpoint'],dtype=np.bool_),prefix_grad_trace_joint_backward=np.asarray(prefix_grad_traces['joint_backward'],dtype=np.bool_),known_trace_checkpoint=np.asarray(prefix_known_traces['checkpoint'],dtype=np.int64),known_trace_joint_backward=np.asarray(prefix_known_traces['joint_backward'],dtype=np.int64),trace_ordinary=np.asarray(traces['ordinary'],dtype=np.float32),trace_checkpoint=np.asarray(traces['checkpoint'],dtype=np.float32),trace_joint_backward=np.asarray(traces['joint_backward'],dtype=np.float32))
    path=OUT/'raw_self_history_live_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**arrays)
    require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Raw exports bounded')
    report=dict(status='PASS_REAL_LIVE_SELF_HISTORY_FULL_COST',case=case,original_case=case_row,pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        state_hash_before=before,state_hash_after=after,roundtrip_encoder_hash=roundtrip,records=records,losses=losses,joint_loss=joint_value,
        objective_support=objective['support'],history_contract=dict(warm34_detached=True,entry20_equals_warm10_30=True,internal_history_grad_full=True,backward_warm_calls=0,initial_warm_calls_each=200),per_parameter_metrics=metrics,sample_layout=layout,gradient_digest=digest.hexdigest(),
        raw_binding=snapshot(NS+'/'+path.name)['binding'],actual_counts=calls,timefeature_counts=feature_calls,
        parameter_tensor_count=552,parameter_coordinates=156042224,nonzero_parameter_tensors=sum(x['nonzero']>0 for x in metrics),
        total_gradient_L2=sum(x['L2']**2 for x in metrics)**.5,full_live_history_gradients_required_and_present=True,
        generated_new_true_full_unit=True,all8_live_losses_evaluated=True,weighted_vs8_parameter_reference_NOT_EVALUATED=True,
        ordinary_checkpoint_output_and_scalar_parity=True,all_original_state_and_RNG_modes_restored=True,
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',original_full_four_window_gate='0/2 unchanged',independent_review=False,source_modules_executed=executed)
    del result,objective,model,field,features;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save('worker_self_history_result.json',report);print(json.dumps(dict(status=report['status'],joint_loss=joint_value,fields=2800)),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_FULL_SELF_HISTORY_COST')
