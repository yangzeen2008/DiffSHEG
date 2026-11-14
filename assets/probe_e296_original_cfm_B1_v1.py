"""Owned, one-shot actual E9 cold/full activity pullback; zero updates.

Describe by default; --prepare freezes inputs; --run starts the bounded GPU
diagnostic. Original CFM/B1 and two B1 objective VJPs; no optimizer step.
"""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e296_original_cfm_B1_v1.py'
NS='logs/e296_original_cfm_B1_20261014';OUT=ROOT/NS
PREV='logs/e293_activity_projection_audit_20261014'


def export_bytes():
    return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file() and
               not x.name.endswith('_gradients.bin')) if OUT.exists() else 0
def map_bytes():return sum(x.stat().st_size for x in OUT.glob('*_gradients.bin')) if OUT.exists() else 0
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def load(name):return json.loads((OUT/name).read_bytes())
def helpers():
    unused,jobs,closer,support=common.helpers()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    return qpc,jobs,closer,support


def resource_preflight():
    import ctypes,shutil,subprocess
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free',
        '--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Fresh bound GPU8GiB')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) and m.available>=16<<30,
            'Fresh free host16GiB')
    require(shutil.disk_usage(ROOT).free>=8<<30,'Fresh free disk8GiB')
    return dict(gpu_inventory=inventory.stdout.decode(),free_host_bytes=m.available,
                free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh CFM/B1 diagnostic namespace')
    old=json.loads((ROOT/'logs/e289_reconstruction_local_trial_20261014/protocol_v1.json').read_bytes())
    previous=json.loads((ROOT/'logs/e295_parameter_adam_projection_20261014/offline_plan_v1.json').read_bytes())
    historical=json.loads((ROOT/'logs/e284_original_two_fresh_branch_cold_reference_20261014/worker_cold_result.json').read_bytes())
    files=set(common.HELPERS)|{SOURCE,'assets/development_sampling_qpc_contract_e279_v1.py',
        'assets/development_sampling_owned_clock_e279_v1.py','assets/diagnostic_live_rollout64_v1.py',
        'assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py',
        'assets/experimental_centered_motion_objective_e292_v1.py'}
    for folder in ('models','datasets','utils','trainers'):
        files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(path) for path in sorted(files)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    materials=[]
    for row in old['materials']:
        item=snapshot(row['binding']['path']);require(item['binding']==row['binding'],'Original config/checkpoint/bank')
        materials.append(dict(role=row['role'],**item))
    prior=json.loads((ROOT/'logs/e294_real_activity_pullback_20261014_r2/worker_result_v1.json').read_bytes())
    for role,b in [('raw_B0',prior['raw_binding']),('historical_CFM_raw',historical['raw_binding'])]:
        item=snapshot(b['path']);require(item['binding']==b,'Exact real historical raw data')
        materials.append(dict(role=role,**item))
    protected=[snapshot(b['path']) for b in previous['protected_bindings']]
    for path in ('assets/probe_e294_real_activity_pullback_r2.py',
        'logs/e284_original_two_fresh_branch_cold_reference_20261014/worker_cold_result.json',
        'logs/e295_stream_proposal_review_20261014/proposal_review_v1.json',
        'paper-workbench/records/2026-10-14-parameter-projection-adam-and-final-displacement.md'):
        protected.append(snapshot(path))
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=1200)
    require(descriptor['wall_seconds']==1200,'Actual native clock cap accepted')
    preflight=resource_preflight();OUT.mkdir()
    protocol=dict(status='PREPARED_ORIGINAL_CFM_AND_B1_GRADIENT_DIAGNOSTIC',sources=sources,
        materials=materials,protected=protected,
        case=old['plan']['arms'][0]['shared']['steps'][0]['case'],
        derived_encoder_hash=old['derived_encoder_hash'],source_encoder_hash=ENCODER,
        owner_seconds=1200,worker_seconds=1080,watchdog_seconds=1105,
        host_rss_bytes=8<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,
        map_export_bytes=4<<30,reserve_bytes=1<<20,field_cap=6400,
        expected_actual_field_calls=4001,parameter_VJPs=3,
        VJP_order=['original_CFM','B1_centered_auxiliary','B1_right_fingers_energy'],
        seed=144123,original_CFM_seed=1144123,original_CFM_epoch=9,
        historical_CFM_terms=historical['original_CFM_terms']['combined'],
        historical_CFM_digest=historical['gradient_digests']['original_combined'],
        historical_B1_hash=historical['B1_hashes']['combined'],
        constraint_group='right_fingers',scope='full',auxiliary_coefficient=.125,
        coefficient_reason='Existing engineering reference fixed before results; no norm/cosine fitting',
        objective='original_CFM +0.125 centered_motion_B1; only a diagnostic proposed joint gradient',
        original_CFM_included=True,optimizer_updates=0,optimizer_created=False,Adam_measured=False,
        live_loss_output_gradients=True,
        buffer_contract='CFM train B0 creates exact original B1, graph released/B0 restored; '
            'temporarily install B1 for actual full rollout losses/pullbacks; restore entire B0 on exit',
        no_default_precision_change=True,training_authorized=False,
        graph_storage='One retained full B1 checkpoint graph, two parameter VJPs streamed to maps',
        physical_preflight=preflight,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=protocol['status'],binding=save('protocol_v1.json',protocol))))


def check(protocol):
    for s in protocol['sources']:verify(s)
    require(protocol['field_cap']==6400 and protocol['parameter_VJPs']==3 and
            protocol['optimizer_updates']==0 and protocol['owner_seconds']==1200 and
            protocol['VJP_order']==['original_CFM','B1_centered_auxiliary','B1_right_fingers_energy'],'Fixed finite diagnostic')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    resource_preflight()
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=protocol['owner_seconds'])
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,
        descriptor=descriptor,attempt=1,automatic_retries=0,optimizer_updates_authorized=0,
        scope='User continuation: the already specified one-case bounded zero-update diagnostic'))
    started=time.monotonic();last=first['tick'];job=None;active=None;construction=None
    peak=0;errors=[];result=None;cleanup=None
    def budget():
        nonlocal last,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now)
        require(last<=tick<descriptor['owner_deadline_tick'],'Owner deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if job is not None:
            members=job.members();require(len(members)<=3,'Owned process count')
            rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            require(rss<=protocol['host_rss_bytes'],'Owned host RSS')
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'] and
                map_bytes()<=protocol['map_export_bytes'],'Output/map caps')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:construction=e;raise
        budget();start=clock.sample()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',
            CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
        command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker']
        with (OUT/'stdout.txt').open('xb') as stdout,(OUT/'stderr.txt').open('xb') as stderr:
            active=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
            save('request_v1.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),
                descriptor=descriptor,case_start_sample=start,
                case_deadline_tick=min(descriptor['owner_deadline_tick'],start['tick']+protocol['worker_seconds']*start['frequency_hz']),
                command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(active)
            while active.poll() is None:
                budget();now=clock.sample()
                require(now['tick']<start['tick']+protocol['watchdog_seconds']*now['frequency_hz'],'Worker watchdog')
                time.sleep(.1)
            require(active.returncode==0,'Actual worker completion')
            signal=support.wait_original_process_signal(active,time.monotonic()+2)
            closed=closer.close_original_popen_handle(active);active=None
            require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original handle close')
            result=load('worker_result_v1.json')
            require(result['status']=='COMPLETE_REAL_CFM_B1_GRADIENT_ZERO_UPDATE' and
                    result['optimizer_updates']==0,'Actual finite completion')
            result.update(parent_popen_close=closed,parent_process_signal_wait=signal)
        budget()
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,
            lambda stage,e:errors.append(dict(stage=stage,type=type(e).__name__,message=str(e))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:
        errors.append(dict(type='CleanupIncomplete',message='Job empty/closed required'))
    for s in protocol['sources']+protocol['protected']:
        try:verify(s)
        except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    status='COMPLETE_REAL_CFM_B1_GRADIENT_ZERO_UPDATE' if not errors else 'FAIL_REAL_CFM_B1_GRADIENT_ZERO_UPDATE'
    report=dict(status=status,result=result,errors=errors,owned_cleanup=cleanup,
        owner_descriptor=descriptor,outer_elapsed_seconds=time.monotonic()-started,
        peak_tree_RSS_bytes=peak,optimizer_updates=0,quality='NOT_EVALUATED',training_authorized=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',report),errors=errors)))
    return 0 if not errors else 1


def worker():
    protocol=load('protocol_v1.json');check(protocol);request=load('request_v1.json')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and
            sys.argv==request['command'][6:],'Original direct worker identity/args')
    require(snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Bound worker protocol')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now)
        require(last<=tick<request['case_deadline_tick'],'Worker deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'] and
                map_bytes()<=protocol['map_export_bytes'],'Output caps')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=protocol['cuda_allocated_bytes'],'CUDA cap')
    for s in protocol['materials']:verify({k:s[k] for k in ('binding','identity')},budget)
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
    from models.transformer import UniDiffuser
    from assets import probe_development_sampling_source_cost_v7 as hasher
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges
    from assets.run_v5_rollout_stage0 import case_features,cfm_diagnostic_losses
    from assets.experimental_centered_motion_objective_e292_v1 import centered_motion_objective
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state,execution_state_hash
    from torch.utils.checkpoint import set_checkpoint_early_stop
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_B0'],allow_pickle=False) as z:archived=z['ordinary'].copy()
    with np.load(ROOT/material['historical_CFM_raw'],allow_pickle=False) as z:
        historical_B1={name:z['buffer_combined_B1_'+name].copy() for name in
            ('encoder_exp.PE.pe','encoder_exp.hubert_encoder.1.running_mean','encoder_exp.hubert_encoder.1.running_var',
             'encoder_exp.hubert_encoder.1.num_batches_tracked','encoder_ges.PE.pe',
             'encoder_ges.hubert_encoder.1.running_mean','encoder_ges.hubert_encoder.1.running_var',
             'encoder_ges.hubert_encoder.1.num_batches_tracked')}
    config=json.loads((ROOT/material['config']).read_bytes())
    source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Actual exact E9')
    opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
    opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1
    opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(144123)
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True);del source;gc.collect()
    model.requires_grad_(True);model.to(opt.device).eval().double()
    before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Exact Double E9')
    entry=execution_state_hash(model,opt.device)
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    params=list(model.named_parameters());N=sum(v.numel() for n,v in params)
    require(len(params)==552 and N==156042224 and all(v.grad is None and v.dtype==torch.float64 for n,v in params),'Full real topology')
    buffers=dict(model.named_buffers());b0={n:v.detach().clone() for n,v in buffers.items()}
    b0_hash=digest(b0);b1=None;phase='B0';calls=dict(joint=0,audio=0,expression=0,gesture=0)
    handles=[];records=[];maps=[];layout=[];raw={};cfm_log=None;cfm_digest=None
    def observer(name):
        def hook(module,args):
            budget();require(module.training==(phase=='CFM'),'Actual CFM train versus rollout eval modes')
            calls[name]+=1;require(calls[name]<=protocol['field_cap'],'Actual field cap')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:
        handles.append(module.register_forward_pre_hook(observer(name)))
    handles+=install_time_linear_bridges(model)
    def timed(stage,action,expected_calls):
        budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls)
        value=action();torch.cuda.synchronize();end=clock.sample();budget()
        delta={k:calls[k]-prior[k] for k in calls};require(all(x==expected_calls for x in delta.values()),'Exact actual stage counts')
        row=dict(stage=stage,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=delta)
        records.append(row);save('progress_'+str(len(records))+'.json',row);print(json.dumps(row),flush=True)
        return value
    def export_gradient(label,gradients):
        import hashlib
        connection=[];offset=0;h=hashlib.sha256();path=OUT/(label+'_gradients.bin')
        with path.open('xb') as f:
            for (name,param),g in zip(params,gradients):
                budget();connection.append(g is not None)
                value=torch.zeros(param.shape,dtype=torch.float64) if g is None else g.detach().cpu().contiguous()
                require(value.dtype==torch.float64 and torch.isfinite(value).all(),'Finite complete parameter gradient')
                data=memoryview(value.numpy()).cast('B');require(f.write(data)==len(data),'Full map write')
                h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(data)
                if label=='original_CFM':layout.append(dict(name=name,shape=list(param.shape),offset=offset,count=param.numel()))
                offset+=param.numel()
            f.flush();os.fsync(f.fileno())
        require(offset==N and path.stat().st_size==N*8,'Every gradient coordinate')
        maps.append(dict(label=label,binding=snapshot(NS+'/'+path.name,budget)['binding'],
            connected=connection,connected_parameter_count=sum(connection),named_digest=h.hexdigest()))
        return h.hexdigest()
    case=protocol['case'];features=case_features(bank,case,opt,opt.device)
    class OriginalCFMField(ActualFloat64Field):
        def generate_src_mask(self,*args):return self.real.generate_src_mask(*args)
        def forward(self,state,**conditions):
            require(state.dtype==torch.float32 and conditions['timesteps'].dtype==torch.float32,'Original CFM factories')
            return super().forward(state,**conditions)
    try:
        with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
            with torch.no_grad():
                normal=timed('ordinary_B0_full_cold',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),
                    features,shape=(1,34,192),branch='cold_start',mode='normal',seed=case['seed'],
                    device=opt.device,before_forward=budget),800)
            raw['ordinary_B0']=normal['committed'].cpu().numpy().copy();del normal
            require(np.array_equal(raw['ordinary_B0'],archived),'Complete archived B0 parity')
        phase='CFM';opt.batch_size=4
        try:
            with isolated_model_state(model,seed=protocol['original_CFM_seed'],training=True,device=opt.device):
                def original_action():
                    nonlocal b1,cfm_log,cfm_digest
                    losses,cfm_log=cfm_diagnostic_losses(OriginalCFMField(model),sampler,opt,bank,case,
                        epoch=protocol['original_CFM_epoch'],device=opt.device)
                    require(cfm_log==protocol['historical_CFM_terms'],'Exact original nine CFM terms/final scalar')
                    gradients=torch.autograd.grad(losses['original_total'],[v for n,v in params],allow_unused=True)
                    b1={n:v.detach().cpu().clone() for n,v in model.named_buffers()}
                    require(all(np.array_equal(v.numpy(),historical_B1[n]) for n,v in b1.items()),'All8 exact historical B1 buffers')
                    require(digest(b1)==protocol['historical_B1_hash'],'Exact original B1 hash')
                    cfm_digest=export_gradient('original_CFM',gradients)
                    require(cfm_digest==protocol['historical_CFM_digest'],'Full original CFM gradient historical digest')
                    del gradients,losses;gc.collect();torch.cuda.empty_cache()
                timed('original_CFM_full_gradient_B1',original_action,1)
        finally:opt.batch_size=1
        require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry,'CFM graph released/B0 and RNG restored')
        for n,v in buffers.items():
            raw['buffer_B0_'+n]=b0[n].cpu().numpy().copy();raw['buffer_B1_'+n]=b1[n].numpy().copy()
            if n.endswith('num_batches_tracked'):require(int(b1[n])-int(b0[n])==1,'BN counter exactly once')
        with torch.no_grad():
            for n,v in buffers.items():v.copy_(b1[n].to(v.device))
        phase='B1';b1_installed_hash=digest(dict(model.named_buffers()))
        require(b1_installed_hash==protocol['historical_B1_hash'],'Actual B1 installed before losses')
        with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
            with torch.no_grad():
                normal=timed('ordinary_B1_full_cold',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),
                    features,shape=(1,34,192),branch='cold_start',mode='normal',seed=case['seed'],
                    device=opt.device,before_forward=budget),800)
            raw['ordinary_B1']=normal['committed'].cpu().numpy().copy();del normal
            with set_checkpoint_early_stop(False):
                result=timed('checkpoint_B1_full_cold',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),
                    features,shape=(1,34,192),branch='cold_start',mode='checkpoint',seed=case['seed'],
                    device=opt.device,before_forward=budget),800)
                committed=result['committed'];raw['checkpoint_B1']=committed.detach().cpu().numpy().copy()
                require(np.array_equal(raw['ordinary_B1'],raw['checkpoint_B1']),'Complete B1 normal/checkpoint parity')
                target=torch.as_tensor(bank['gt_normalized'][0,0:60],device=opt.device,dtype=torch.float64).unsqueeze(0)
                stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
                centered=centered_motion_objective(committed,target,scope='full',**stats)
                g=torch.autograd.grad(centered['loss'],committed,retain_graph=True)[0]
                rotations,_=_physical(committed,**stats);gtrotations,_=_physical(target,**stats)
                groups,_=_groups(CANONICAL_SPINE_NECK_141_JOINTS);ids=groups['right_fingers']
                def activity(r):
                    part=r[:,:,ids]
                    return _rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
                P=activity(rotations);G=activity(gtrotations)
                q=torch.autograd.grad(P,committed,retain_graph=True)[0]
                raw['B1_auxiliary_cotangent']=g.detach().cpu().numpy().copy()
                raw['B1_energy_cotangent']=q.detach().cpu().numpy().copy()
                objective=dict(centered_loss=float(centered['loss'].detach()),prediction_energy=float(P.detach()),
                    target_energy=float(G.detach()),low_activity_constraint_active=bool(P.detach()<G.detach()),
                    output_gradient_energy_pairing=float((g*q).sum().detach()),
                    group_rows=[{k:v for k,v in row.items() if k!='loss'}|{'loss':float(row['loss'].detach())} for row in centered['rows']])
                for index,(label,seed) in enumerate((('B1_centered_auxiliary',g),('B1_right_fingers_energy',q))):
                    gradients=timed('parameter_VJP_'+label,lambda:torch.autograd.grad(committed,[v for n,v in params],
                        grad_outputs=seed,retain_graph=index==0,allow_unused=True),800)
                    export_gradient(label,gradients);del gradients;gc.collect();torch.cuda.empty_cache()
                del result,committed,centered,P,G,rotations,gtrotations,g,q,seed;gc.collect();torch.cuda.empty_cache()
        require(digest(dict(model.named_buffers()))==b1_installed_hash,'Actual B1 unchanged during replay')
    finally:
        with torch.no_grad():
            for n,v in buffers.items():
                if not torch.equal(v,b0[n]):v.copy_(b0[n])
        for h in handles:h.remove()
    require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry
            and all(v.grad is None for n,v in params),'Full B0/parameters/modes/RNG restored, empty grad')
    require(all(x==4001 for x in calls.values()),'Complete actual4001 fields')
    with (OUT/'raw_B0_B1_and_live_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,**raw)
    result=dict(status='COMPLETE_REAL_CFM_B1_GRADIENT_ZERO_UPDATE',pid=os.getpid(),
        native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,
        parameter_tensors=552,parameter_coordinates=N,parameter_VJPs=3,named_layout=layout,
        gradient_maps=maps,original_CFM_terms=cfm_log,original_CFM_named_digest=cfm_digest,
        B0_buffer_hash=b0_hash,B1_buffer_hash=b1_installed_hash,all8_B1_historical_parity=True,
        full_B0_archive_parity=True,full_B1_normal_checkpoint_parity=True,B1_objective=objective,
        state_hash_before=before,state_hash_after=digest(model.state_dict()),
        execution_hash_before=entry,execution_hash_after=execution_state_hash(model,opt.device),
        raw_binding=snapshot(NS+'/raw_B0_B1_and_live_cotangents_v1.npz',budget)['binding'],
        auxiliary_coefficient=protocol['auxiliary_coefficient'],original_CFM_included=True,
        optimizer_updates=0,optimizer_created=False,Adam_measured=False,
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed,independent_review=False)
    del model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],objective=objective,binding=save('worker_result_v1.json',result))),flush=True)
    return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:sys.exit(run())
    elif args==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_REAL_CFM_B1_ZERO_UPDATE')
