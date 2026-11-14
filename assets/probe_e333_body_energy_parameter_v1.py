# -*- coding: utf-8 -*-
"""Owned actual source-reference parity and complete physical VJPs, zero updates."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e333_body_energy_parameter_v1.py'
NS='logs/e333_body_energy_parameter_20261018';OUT=ROOT/NS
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
    from assets import development_sampling_qpc_contract_e305_v1 as qpc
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
    require(shutil.disk_usage(ROOT).free>=16<<30,'Fresh free disk16GiB')
    return dict(gpu_inventory=inventory.stdout.decode(),free_host_bytes=m.available,
                free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh one body-energy parameter VJP')
    previous=json.loads((ROOT/'logs/e323_sixth_basis_batch_20261018/protocol_v1.json').read_bytes())
    review=json.loads((ROOT/'logs/e329_real_output_cotangents_20261018/author_review_v1.json').read_bytes())
    reuse=json.loads((ROOT/'logs/e329_real_output_cotangents_20261018/prospective_parameter_pullback_reuse_v1.json').read_bytes())
    metric='amplitude_absolute_error/block/10:20/gesture_pairwise_rms_radians/all';index=reuse['primitive_metric_order'].index(metric)
    require(review['passed_derivative_checks']==316 and metric in reuse['selected_new_primitive_metrics'] and review['old42_max_coordinate_error']==0,'Real selected output cotangent already reviewed')
    proposal=json.loads((ROOT/'logs/e332_remaining_constraint_priority_20261018/recommended_next_single_case_v1.json').read_bytes())
    require(proposal['metric']==metric and proposal['proposed_total_seconds']==600 and proposal['proposed_field_cap']==2400 and proposal['representation']=='physical_energy_interval','Exact approved first-priority single energy case')
    roles=('checkpoint','config','bank','raw_B1','anchor_raw','anchor_delta','anchor_stop','normal_manifest')
    materials=[x for x in previous['materials'] if x['role'] in roles]
    extra=[('quality_bank',review['cotangent_bank_binding']['path']),('quality_reuse','logs/e329_real_output_cotangents_20261018/prospective_parameter_pullback_reuse_v1.json'),('quality_review','logs/e329_real_output_cotangents_20261018/author_review_v1.json'),('priority_proposal','logs/e332_remaining_constraint_priority_20261018/recommended_next_single_case_v1.json')]
    for role,path in extra:materials.append(dict(role=role,**snapshot(path)))
    require(next(x['binding'] for x in materials if x['role']=='quality_bank')==review['cotangent_bank_binding'],'Frozen full real output-cotangent bank')
    sources=[x for x in previous['sources'] if x['binding']['path']!='assets/probe_e323_sixth_basis_batch_v1.py']
    for path in (SOURCE,'assets/audit_e333_body_energy_parameter_v1.py','logs/run_e333_body_energy_pipeline_20261018_v1.py','assets/body_energy_saved_output_e333_v1.py'):sources.append(snapshot(path))
    protected=json.loads((ROOT/'logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json').read_bytes())['protected']
    for row in sources+materials+protected:verify(dict(binding=row['binding'],identity=row['identity']))
    preflight=resource_preflight();OUT.mkdir()
    protocol=dict(previous,status='PREPARED_ONE_REAL_BODY_ENERGY_PARAMETER_VJP_ZERO_UPDATE',sources=sources,materials=materials,protected=protected,
        selected_metric=metric,quality_cotangent_index=index,region_order=[metric],VJP_order=['whole_body_energy_10_20'],
        owner_seconds=600,whole_case_seconds=600,worker_seconds=420,watchdog_seconds=440,CPU_seconds=150,
        field_cap=2400,expected_actual_field_calls=2400,parameter_VJPs=1,unique_parameter_metrics=1,
        model_phase_order=['complete_condition'],map_export_bytes=2<<30,expected_raw_arrays=28,expected_complete_parameter_files=1,
        prospective_scope='One ordinary/checkpoint exact parity plus one complete-reference parameter VJP of the saved whole-body10:20 energy cotangent, CPU all-coordinate derivative/cost and old43-span check. No new parameter point or solver.',
        new_parameter_perturbations=0,new_parameter_solutions=0,optimizer_updates=0,model_parameter_updates=0,all_other_batches_authorized=False,quality='NOT_EVALUATED',physical_preflight=preflight)
    for stale in ('unique_parameter_regions','CPU_derived_region','batch_index','follows_successful_case','remediation'):protocol.pop(stale,None)
    protocol['selection_rule']='Single selected whole-body10:20 energy metric from the reviewed E329 cotangent bank'
    print(json.dumps(dict(status=protocol['status'],binding=save('protocol_v1.json',protocol))),flush=True)


def check(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['selected_metric']=='amplitude_absolute_error/block/10:20/gesture_pairwise_rms_radians/all' and protocol['region_order']==[protocol['selected_metric']] and protocol['VJP_order']==['whole_body_energy_10_20'] and protocol['parameter_VJPs']==1 and protocol['field_cap']==2400 and protocol['owner_seconds']==600 and protocol['worker_seconds']==420 and protocol['map_export_bytes']==2<<30 and protocol['optimizer_updates']==0,'Frozen one actual body-energy parameter VJP')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']=='ONE_BODY_ENERGY_PARAMETER_VJP_AND_CPU_TOTAL_600_SECONDS' and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and authorization['direct_human_reply_confirmed'] is True,'Current human continuation bound to one body-energy parameter VJP and total10min')
    resource_preflight()
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=protocol['owner_seconds'])
    save('pipeline_deadline_v1.json',dict(descriptor=descriptor,total_case_seconds=600,collector_field_calls=2400,maximum_finite_field_calls=0,optimizer_updates=0,authorization_binding=snapshot(NS+'/user_authorization_v1.json')['binding']))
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
            require(result['status']=='COMPLETE_ONE_BODY_ENERGY_PARAMETER_VJP_ZERO_UPDATE' and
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
    status='COMPLETE_ONE_BODY_ENERGY_PARAMETER_VJP_ZERO_UPDATE' if not errors else 'FAIL_ONE_BODY_ENERGY_PARAMETER_VJP_ZERO_UPDATE'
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
    from assets.individual_activity_pullback_bank_e310_v1 import individual_parameter_pullback
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_B1'],allow_pickle=False) as z:
        archived=z['ordinary_B1'].copy();B1={name[10:]:z[name].copy() for name in z.files if name.startswith('buffer_B1_')}
    config=json.loads((ROOT/material['config']).read_bytes());source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Exact same actual E9')
    require(config['fm_expression_condition']=='x0' and config['fm_prefix_condition'],'Actual FM x0 and live known-prefix path')
    require(digest({n:torch.from_numpy(v) for n,v in B1.items()})==protocol['B1_hash'],'Every actual B1 buffer')
    with np.load(ROOT/material['anchor_raw'],allow_pickle=False) as z:archived=z['six_full_group_proposed_point'].copy()
    raw={};normal_manifest=json.loads((ROOT/material['normal_manifest']).read_bytes())
    calls=dict(joint=0,audio=0,expression=0,gesture=0);records=[];maps=[];layout=[];phase_receipts=[]
    def capture(result,prefix):
        out={prefix+'_committed':result['committed'].detach().cpu().numpy().copy()}
        for i,value in enumerate(result['outputs']):out[prefix+'_window_'+str(i)]=value.detach().cpu().numpy().copy()
        for i,value in enumerate(result['prefix_history']):
            out[prefix+'_prefix_'+str(i)]=value['gt'].detach().cpu().numpy().copy()
            out[prefix+'_mask_'+str(i)]=value['outpainting_mask'].detach().cpu().numpy().copy()
        return out
    def export_gradient(label,params,gradients):
        import hashlib
        offset=0;connection=[];h=hashlib.sha256();branch_terms={}
        with (OUT/(label+'_gradients.bin')).open('xb') as f:
            for (name,param),g in zip(params,gradients):
                budget();connection.append(g is not None)
                value=torch.zeros(param.shape,dtype=torch.float64) if g is None else g.detach().cpu().contiguous()
                require(value.dtype==torch.float64 and torch.isfinite(value).all(),'Finite complete physical reference VJP')
                data=memoryview(value.numpy()).cast('B');require(f.write(data)==len(data),'Full parameter map write')
                h.update(name.encode());h.update(str(tuple(param.shape)).encode());h.update(data)
                branch_terms.setdefault(name.split('.')[0],[]).append(float(value.square().sum()))
                offset+=param.numel()
            f.flush();os.fsync(f.fileno())
        require(offset==156042224 and f.closed,'All complete real parameter coordinates')
        import math
        maps.append(dict(label=label,binding=snapshot(NS+'/'+label+'_gradients.bin',budget)['binding'],
            connected=connection,connected_parameter_count=sum(connection),named_digest=h.hexdigest(),
            branch_squared_norm={k:math.fsum(v) for k,v in branch_terms.items()}))
        save(label+'_map_receipt_v1.json',dict(status='EXPORTED_MAP_PENDING_WHOLE_CASE_REVIEW',
            gradient_map=maps[-1],named_layout=layout,temporary_anchor_hash=protocol['temporary_anchor_hash'],
            B1_hash=protocol['B1_hash'],admitted=False))
    def run_phase(label,model_class):
        opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
        opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1
        opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(144123)
            model=model_class(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
                aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
                num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        model.load_state_dict(source['encoder'],strict=True);model.requires_grad_(True);model.eval().double().cpu()
        before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Same full Double E9 source')
        entry=execution_state_hash(model,opt.device);params=list(model.named_parameters());buffers=dict(model.named_buffers())
        require(len(params)==552 and sum(v.numel() for n,v in params)==156042224 and len(buffers)==8,'Same full model topology')
        local_layout=[];offset=0
        for name,v in params:local_layout.append(dict(name=name,shape=list(v.shape),offset=offset,count=v.numel()));offset+=v.numel()
        if not layout:layout.extend(local_layout)
        else:require(local_layout==layout,'Every original552 name, shape and coordinate offset')
        b0={n:v.detach().clone() for n,v in buffers.items()};handles=[]
        original_objects={n:id(v) for n,v in model.named_parameters()};buffer_objects={n:id(v) for n,v in buffers.items()}
        state={n:torch.from_numpy(B1[n]).to(opt.device) for n,v in buffers.items()}
        with (ROOT/material['anchor_delta']).open('rb') as f:
            for n,v in params:
                budget();delta=np.fromfile(f,dtype=np.float64,count=v.numel())
                require(delta.size==v.numel() and np.isfinite(delta).all(),'Every full anchor displacement coordinate')
                state[n]=(v.detach()+torch.from_numpy(delta.reshape(tuple(v.shape)))).to(opt.device).requires_grad_(True)
            require(f.read(1)==b'','All156M anchor coordinates EOF')
        def observer(name):
            def hook(module,args):
                budget();require(not module.training,'Original and physical-reference eval mode')
                calls[name]+=1;require(calls[name]<=protocol['field_cap'],'Prospective complete field cap')
            return hook
        for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
        handles+=install_time_linear_bridges(model)
        def timed(stage,action):
            budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls)
            value=action();torch.cuda.synchronize();end=clock.sample();budget()
            delta={k:calls[k]-prior[k] for k in calls};require(all(x==800 for x in delta.values()),'Every full actual stage800')
            row=dict(model=label,stage=stage,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=delta)
            records.append(row);save('progress_'+str(len(records))+'.json',row);print(json.dumps(row),flush=True)
            return value
        sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
        features=case_features(bank,protocol['case'],opt,opt.device)
        try:
            with torch.no_grad():
                for n,v in buffers.items():v.copy_(torch.from_numpy(B1[n]).to(v.device))
            require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Same frozen actual B1 installed')
            with _reparametrize_module(model,state,tie_weights=True,strict=True):
                anchor_hash=digest(model.state_dict());params=list(model.named_parameters())
                with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                    with torch.no_grad():
                        normal=timed('ordinary_B1',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),features,
                            shape=(1,34,192),branch='cold_start',mode='normal',seed=protocol['case']['seed'],device=opt.device,before_forward=budget))
                    saved=capture(normal,label+'_ordinary');del normal
                    require(np.array_equal(saved[label+'_ordinary_committed'],archived),'Every source/reference full60 committed value exact')
                    raw.update(saved);del saved
                    if label!='original':
                        with set_checkpoint_early_stop(False):
                            result=timed('checkpoint_B1',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),features,
                                shape=(1,34,192),branch='cold_start',mode='checkpoint',seed=protocol['case']['seed'],device=opt.device,before_forward=budget))
                            checkpoint=capture(result,label+'_checkpoint')
                            for key,value in checkpoint.items():require(np.array_equal(value,raw[key.replace(label+'_checkpoint',label+'_ordinary',1)]),'Every reference normal/checkpoint window/prefix/mask exact')
                            raw.update(checkpoint);del checkpoint
                            flags=[x['gt'].requires_grad for x in result['prefix_history']]
                            require(flags==protocol['expected_internal_prefix_grad_flags'],'Cold internal generated prefix tensors are live')
                            committed=result['committed'];stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
                            with np.load(ROOT/material['quality_bank'],allow_pickle=False) as qfile:
                                q_cpu=qfile['primitive79'][protocol['quality_cotangent_index']].reshape(1,60,192).copy()
                            q_reuse=json.loads((ROOT/material['quality_reuse']).read_bytes())
                            require(q_reuse['primitive_metric_order'][protocol['quality_cotangent_index']]==protocol['selected_metric'] and q_reuse['anchor_hash']==anchor_hash==normal_manifest['temporary_parameter_anchor_hash']==protocol['temporary_anchor_hash'] and q_reuse['B1_hash']==protocol['B1_hash'],'Same metric, theta1, B1 and output-cotangent source')
                            require(__import__('hashlib').sha256(committed.detach().cpu().numpy().tobytes(order='C')).hexdigest()==q_reuse['committed_output_sha256'],'Same real committed output as CPU cotangent bank')
                            q_bank=torch.from_numpy(q_cpu).to(committed.device)
                            truth=torch.from_numpy(bank['gt_normalized'][0,:60][None].astype(np.float64)).to(committed.device)
                            objective=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
                            rotation,unused_face=_physical(committed,**stats);r=rotation[:,10:20]
                            P=_rotation_log(r[:,:,None].transpose(-1,-2)@r[:,None,:]).square().sum(-1).mean()
                            native_energy=objective['metrics']['amplitude']['prediction'][1]['gesture_pairwise_rms_radians']['all']**2
                            require(abs(float(P.detach())-native_energy)<=1e-10,'Actual physical energy equals original native amplitude squared')
                            q_direct=torch.autograd.grad(P,committed,retain_graph=True)[0]
                            q_error=float((q_bank-q_direct).abs().max());q_tolerance=1e-10+1e-8*float(q_direct.abs().max())
                            require(q_error<=q_tolerance and torch.isfinite(q_direct).all() and float(q_direct.square().sum())>0,'Actual GPU energy output derivative equals fixed real CPU cotangent')
                            method=protocol['VJP_order'][0];raw[method+'_bank_output_cotangent']=q_bank.detach().cpu().numpy().copy();raw[method+'_direct_output_cotangent']=q_direct.detach().cpu().numpy().copy()
                            metric_value=float(P.detach())
                            def backward():
                                pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=False)
                                require([n for n,g in pairs]==[n for n,v in params],'Every original552 parameter name/order')
                                return [g for n,g in pairs]
                            gradients=timed('physical_parameter_VJP_'+method,backward)
                            export_gradient(method,params,gradients)
                            phase_receipts.append(dict(model=label,method=method,metric=protocol['selected_metric'],metric_value=metric_value,output_normal_error=q_error,output_normal_tolerance=q_tolerance,internal_prefix_grad_flags=flags,complete_output_parity=True))
                            with (OUT/'raw_forward_and_physical_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
                            del gradients,q_bank,q_direct,P,objective,truth,result,committed,rotation,r,unused_face;gc.collect();torch.cuda.empty_cache()
                require(digest(model.state_dict())==anchor_hash,'Actual temporary anchor unchanged by physical replay')
                require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual temporary B1 unchanged')
            require({n:id(v) for n,v in model.named_parameters()}==original_objects and {n:id(v) for n,v in model.named_buffers()}==buffer_objects,'Original parameter/buffer objects restored')
            params=list(model.named_parameters());del state;gc.collect();torch.cuda.empty_cache()
            require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'B1 unchanged by reference replay')
        finally:
            with torch.no_grad():
                for n,v in buffers.items():
                    if not torch.equal(v,b0[n]):v.copy_(b0[n])
            for h in handles:h.remove()
        restored_source_hash=digest(model.state_dict())
        restored_execution_hash=execution_state_hash(model,opt.device)
        require(restored_source_hash==before and restored_execution_hash==entry
            and all(v.grad is None for n,v in params),'Complete source bytes/options/RNG restored, empty grad')
        budget()
        phase_receipts.append(dict(model=label,source_state_before=before,source_state_after=restored_source_hash,
            execution_before=entry,execution_after=restored_execution_hash,source_restored=True,
            temporary_anchor_hash=anchor_hash,anchor_state_unchanged=True,original_objects_restored=True))
        save('restoration_receipt_v1.json',phase_receipts[-1])
    for label,cls in [('complete_condition',CompleteReference)]:
        run_phase(label,cls);gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    require(all(x==2400 for x in calls.values()) and len(maps)==1 and len(raw)==28,'Every exact2400 fields, one complete map and28 raw arrays')
    result=dict(status='COMPLETE_ONE_BODY_ENERGY_PARAMETER_VJP_ZERO_UPDATE',pid=os.getpid(),
        native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,phase_receipts=phase_receipts,
        named_layout=layout,gradient_maps=maps,parameter_coordinates=156042224,parameter_tensors=552,parameter_VJPs=1,unique_parameter_metrics=1,
        full_archived_original_and_checkpoint_forward_parity=True,all_source_states_restored=True,
        raw_binding=snapshot(NS+'/raw_forward_and_physical_cotangents_v1.npz',budget)['binding'],
        B1_hash=protocol['B1_hash'],original_training_source_changed=False,
        optimizer_updates=0,optimizer_created=False,model_parameter_updates=0,
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed,independent_review=False)
    del source;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],binding=save('worker_result_v1.json',result))),flush=True)
    return 0

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:sys.exit(run())
    elif args==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_SINGLE_BODY_ENERGY_PARAMETER_VJP')
