# -*- coding: utf-8 -*-
"""Owned actual source-reference parity and complete physical VJPs, zero updates."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e349_three_scalar_pilot_v1.py'
NS='logs/e349_three_scalar_pilot_20261018';OUT=ROOT/NS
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


def read(path):return json.loads((ROOT/path).read_bytes())


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh current-anchor three-scalar pilot preparation')
    previous=read('logs/e340_three_face_floors_parameter_20261018/protocol_v1.json');pre='logs/e348_derivative_acquisition_20261018/';requirements=read(pre+'next_three_scalar_executor_CPU_requirements_v1.json');normal=read(requirements['normal_review_binding']['path']);pilot=read(requirements['pilot_requirements_binding']['path']);result=read('logs/e346_joint55_fixed_point_20261018/execution_result_20261018_v1.json')
    require(pilot['proposed_parameter_VJPs']==3 and pilot['proposed_shared_seconds']==900 and result['original_resources_closed'] and normal['common_parameter_anchor_hash']==pilot['common_anchor_hash']==requirements['common_anchor_hash'],'Completed real E346 point and fixed three-scalar CPU inputs')
    labels=['right_finger0_10_energy','mouth_reconstruction_interior','left_finger_pose_interior'];specs=[]
    for label,key in zip(labels,pilot['pilot_order']):
        index=normal['normal_order'].index(key);row=normal['rows'][index];specs.append(dict(label=label,metric=key,normal_index=index,scalar_value=row['scalar_value'],representation=row['representation'],normal_sha256=row['output_normal_sha256']))
    roles={x['role']:x for x in previous['materials']};materials=[roles[k] for k in ('checkpoint','config','bank','raw_B1')]
    paths=dict(anchor_raw='logs/e346_joint55_fixed_point_20261018/finite_point_outputs_v1.npz',anchor_delta=pilot['full_displacement_binding']['path'],normal_manifest=requirements['normal_review_binding']['path'],output_normals=requirements['CPU_normal_bank_binding']['path'],pilot_requirements=requirements['pilot_requirements_binding']['path'],known48='logs/e340_three_face_floors_parameter_20261018/augmented48_parameter_information_manifest_v1.json',full_floors='logs/e338_face_min_preflight_20261018/exact_face_min_floor_obligations_v1.json',quality_requirements='logs/e327_finite_failure_attribution_20261018/dual_reference_quality_requirements_v1.json',guard_coverage=requirements['guard_coverage_binding']['path'])
    for role,path in paths.items():materials.append(dict(role=role,**snapshot(path)))
    require(next(x['binding'] for x in materials if x['role']=='anchor_delta')==pilot['full_displacement_binding'] and next(x['binding'] for x in materials if x['role']=='output_normals')==requirements['CPU_normal_bank_binding'],'Exact existing displacement and CPU output-normal bank')
    excluded={'assets/probe_e340_three_face_floors_parameter_v1.py','assets/audit_e340_three_face_floors_parameter_v1.py','logs/run_e340_three_face_floors_pipeline_20261018_v1.py','assets/three_face_floors_review_e340_v1.py'}
    sources=[x for x in previous['sources'] if x['binding']['path'] not in excluded]
    for path in (SOURCE,'assets/audit_e349_three_scalar_pilot_v1.py','logs/run_e349_three_scalar_pilot_pipeline_20261018_v1.py','assets/pilot_scalar_e349_v1.py','assets/scalar_parameter_review_e349_v1.py','assets/start_e349_three_scalar_pilot_v1.py','assets/individual_region_basis_e313_v1.py','assets/individual_activity_intervals_e310_v1.py','assets/audit_e277_original_double_cfm_preflight_r3.py'):sources.append(snapshot(path))
    sources=list({x['binding']['path']:x for x in sources}.values())
    for row in sources+materials+previous['protected']:verify(dict(binding=row['binding'],identity=row['identity']))
    OUT.mkdir();protocol=dict(previous,status='PREPARED_THREE_E346_SCALAR_VJPS_CPU_ONLY',sources=sources,materials=materials,metric_specs=specs,metric_order=labels,VJP_order=labels,VJP_retain_graph=[True,True,False],temporary_anchor_hash=pilot['common_anchor_hash'],fixed_output_sha256=normal['committed_output_sha256'],normal_order=normal['normal_order'],owner_seconds=900,whole_case_seconds=900,worker_seconds=660,watchdog_seconds=680,CPU_seconds=180,cleanup_reserve_seconds=40,field_cap=4000,expected_actual_field_calls=4000,parameter_VJPs=3,unique_parameter_metrics=3,model_phase_order=['complete_condition'],map_export_bytes=4<<30,expected_raw_arrays=32,expected_complete_parameter_files=3,expected_map_bytes=3745013376,physical_preflight='DEFERRED_TO_SEPARATELY_AUTHORIZED_RUNTIME',new_parameter_perturbations=0,new_parameter_solutions=0,optimizer_updates=0,model_parameter_updates=0,all_other_batches_authorized=False,quality='LOCAL_REGRESSION_STOP',selection_rule='Exactly the E348 predefined three physical scalars at E346; no later batch or corrected point',prospective_scope='Shared900sec includes current-anchor ordinary/checkpoint parity, three real parameter VJPs and full51-map CPU review. Old48 maps are fixed reference directions, not E346 gradients. No new point, solve, checkpoint commit or training.')
    for stale in ('selected_metric','quality_cotangent_index','proposal_binding','cell_order','cells','region_order'):protocol.pop(stale,None)
    print(json.dumps(dict(status=protocol['status'],binding=save('protocol_v1.json',protocol),GPU_started=False)),flush=True)


def check(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['metric_order']==protocol['VJP_order']==['right_finger0_10_energy','mouth_reconstruction_interior','left_finger_pose_interior'] and protocol['VJP_retain_graph']==[True,True,False],'Exact three ordered E346 scalars and release order')
    require(protocol['parameter_VJPs']==3 and protocol['field_cap']==4000 and protocol['owner_seconds']==900 and protocol['worker_seconds']==660 and protocol['watchdog_seconds']==680 and protocol['CPU_seconds']==180 and protocol['expected_raw_arrays']==32 and protocol['map_export_bytes']==4<<30 and protocol['expected_map_bytes']==3745013376 and protocol['optimizer_updates']==0,'Three-map shared15min diagnostic, no corrected point or training')
    normal=read(next(x['binding']['path'] for x in protocol['materials'] if x['role']=='normal_manifest'))
    require(normal['common_parameter_anchor_hash']==protocol['temporary_anchor_hash'] and normal['committed_output_sha256']==protocol['fixed_output_sha256'],'E346 parameter/output anchor, never the old theta1 anchor')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']=='THREE_E346_SCALAR_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS' and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and authorization['direct_human_reply_confirmed'] is True,'Current human acceptance bound to the three E346 scalar VJPs and total15min')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    pipeline=load('pipeline_deadline_v1.json');descriptor=pipeline['descriptor']
    require(pipeline['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and os.getppid()==descriptor['owner_pid'],'Original coordinator owns shared clock before all runtime preflight')
    first=clock.sample();qpc.require_domain(descriptor,first);birth,birth_seconds=common.native_birth()
    require(first['tick']<descriptor['owner_start_tick']+660*first['frequency_hz'],'GPU phase still within owner660')
    resource_preflight()
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,
        descriptor=descriptor,attempt=1,automatic_retries=0,optimizer_updates_authorized=0,
        scope='User continuation: the already specified one-case bounded zero-update diagnostic'))
    started=time.monotonic();last=first['tick'];job=None;active=None;construction=None
    peak=0;errors=[];result=None;cleanup=None
    def budget():
        nonlocal last,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now)
        require(last<=tick<descriptor['owner_start_tick']+660*descriptor['frequency_hz'],'GPU supervisor owner660 phase deadline');last=tick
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
                case_deadline_tick=min(descriptor['owner_start_tick']+660*start['frequency_hz'],start['tick']+protocol['worker_seconds']*start['frequency_hz']),
                command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(active)
            while active.poll() is None:
                budget();now=clock.sample()
                require(now['tick']<descriptor['owner_start_tick']+660*now['frequency_hz'],'GPU supervisor stop before independent owner680 watchdog')
                time.sleep(.1)
            require(active.returncode==0,'Actual worker completion')
            signal=support.wait_original_process_signal(active,time.monotonic()+2)
            closed=closer.close_original_popen_handle(active);active=None
            require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original handle close')
            result=load('worker_result_v1.json')
            require(result['status']=='COMPLETE_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE' and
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
    status='COMPLETE_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE' if not errors else 'FAIL_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE'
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
    with np.load(ROOT/material['anchor_raw'],allow_pickle=False) as z:archived=z['fixed_candidate_committed'].copy();archived_full={k.replace('fixed_candidate','complete_condition_ordinary',1):z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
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
                anchor_hash=digest(model.state_dict());params=list(model.named_parameters());require(anchor_hash==protocol['temporary_anchor_hash']==normal_manifest['common_parameter_anchor_hash'],'Exact current E346 temporary parameter anchor')
                with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                    with torch.no_grad():
                        normal=timed('ordinary_B1',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),features,
                            shape=(1,34,192),branch='cold_start',mode='normal',seed=protocol['case']['seed'],device=opt.device,before_forward=budget))
                    saved=capture(normal,label+'_ordinary');del normal
                    require(len(saved)==len(archived_full)==13 and all(np.array_equal(value,archived_full[key]) for key,value in saved.items()),'Every archived E346 committed/window/prefix/mask exact')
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
                            from assets.pilot_scalar_e349_v1 import scalar as physical_scalar
                            with np.load(ROOT/material['output_normals'],allow_pickle=False) as qfile:q_all=qfile['normals'].copy()
                            require(q_all.shape==(20,1,60,192) and q_all.dtype==np.float64,'Exact original20 CPU output normals')
                            require(__import__('hashlib').sha256(committed.detach().cpu().numpy().tobytes(order='C')).hexdigest()==protocol['fixed_output_sha256'],'Exact E346 committed bytes before backward')
                            for metric_index,(method,spec,retain) in enumerate(zip(protocol['metric_order'],protocol['metric_specs'],protocol['VJP_retain_graph'])):
                                budget();q_cpu=q_all[spec['normal_index']];require(__import__('hashlib').sha256(q_cpu.tobytes(order='C')).hexdigest()==spec['normal_sha256'],'Exact selected CPU normal bytes/order');q_bank=torch.from_numpy(q_cpu).to(committed.device)
                                P=physical_scalar(committed,bank,spec['metric']);q_direct=torch.autograd.grad(P,committed,retain_graph=True)[0]
                                q_error=float((q_bank-q_direct).abs().max());q_tolerance=1e-10+1e-8*float(q_direct.abs().max())
                                require(q_error<=q_tolerance and torch.isfinite(q_direct).all() and float(q_direct.square().sum())>0,'Actual GPU original scalar derivative matches frozen CPU normal')
                                require(abs(float(P.detach())-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']),'Actual native scalar at fixed E346 anchor')
                                raw[method+'_bank_output_cotangent']=q_bank.detach().cpu().numpy().copy();raw[method+'_direct_output_cotangent']=q_direct.detach().cpu().numpy().copy()
                                def backward():
                                    pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)
                                    require([n for n,g in pairs]==[n for n,v in params],'Every original552 parameter name/order')
                                    return [g for n,g in pairs]
                                gradients=timed('physical_parameter_VJP_'+method,backward);export_gradient(method,params,gradients)
                                phase_receipts.append(dict(model=label,method=method,metric_index=metric_index,metric_spec=spec,metric_value=float(P.detach()),output_normal_error=q_error,output_normal_tolerance=q_tolerance,internal_prefix_grad_flags=flags,complete_output_parity=True,retain_graph=retain))
                                del gradients,q_bank,q_direct,P;gc.collect();torch.cuda.empty_cache()
                            with (OUT/'raw_forward_and_physical_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
                            del q_all,result,committed;gc.collect();torch.cuda.empty_cache()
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
    require(all(x==4000 for x in calls.values()) and len(maps)==3 and len(raw)==32 and map_bytes()==protocol['expected_map_bytes'],'Every exact4000 fields, three complete maps and32 raw arrays')
    result=dict(status='COMPLETE_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE',pid=os.getpid(),
        native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,phase_receipts=phase_receipts,
        named_layout=layout,gradient_maps=maps,parameter_coordinates=156042224,parameter_tensors=552,parameter_VJPs=3,unique_parameter_metrics=3,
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
    else:print('DESCRIBE_ONLY_THREE_FACE_FLOOR_PARAMETER_VJPS')
