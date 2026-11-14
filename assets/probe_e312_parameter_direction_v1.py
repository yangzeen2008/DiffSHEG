# -*- coding: utf-8 -*-
"""Owned actual source-reference parity and complete physical VJPs, zero updates."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e312_parameter_direction_v1.py'
NS='logs/e312_parameter_direction_20261015';OUT=ROOT/NS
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
    require(shutil.disk_usage(ROOT).free>=16<<30,'Fresh free disk16GiB')
    return dict(gpu_inventory=inventory.stdout.decode(),free_host_bytes=m.available,
                free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh four-point parameter numeric probe')
    previous=json.loads((ROOT/'logs/e311_single_region_cost_20261015/protocol_v1.json').read_bytes())
    pairing=json.loads((ROOT/'logs/e312_parameter_direction_basis_20261015/pairing_review_v1.json').read_bytes())
    actual=json.loads((ROOT/'logs/e311_single_region_cost_20261015/author_review_v1.json').read_bytes())
    require(pairing['status']=='PASS_COMPLETE_ONE_REGION_FIXED_DIRECTION_PAIRINGS_ONLY'
        and actual['status']=='PASS_SINGLE_REGION_TWO_REAL_PARAMETER_PATHS_COST_DIAGNOSTICS_ONLY','Earned single-region maps and fixed full direction')
    materials=[r for r in previous['materials'] if r['role'] in ('config','checkpoint','bank','raw_B1','anchor_raw','anchor_delta','anchor_stop')]
    for role,path in [('basis_joint_Adam',pairing['direction_binding']['path']),
        ('pairing_review','logs/e312_parameter_direction_basis_20261015/pairing_review_v1.json'),
        ('pairing_plan','logs/e312_parameter_direction_basis_20261015/CPU_plan_v1.json'),
        ('prior_review','logs/e311_single_region_cost_20261015/author_review_v1.json'),
        ('prior_worker','logs/e311_single_region_cost_20261015/worker_result_v1.json'),
        ('prior_raw','logs/e311_single_region_cost_20261015/raw_forward_and_physical_cotangents_v1.npz')]:
        materials.append(dict(role=role,**snapshot(path)))
    sources=[r for r in previous['sources'] if r['binding']['path']!='assets/probe_e311_single_region_cost_v1.py']+[snapshot(SOURCE)]
    protected=previous['protected']+[snapshot(path) for path in ('article/thesis_draft_2026-10-15_single_region_parameter_cost.md',
        'logs/e311_single_region_cost_20261015/actual_outcome_v1.json','logs/e311_single_region_cost_20261015/delivery_receipt_v1.json',
        'logs/e308_saved_restoration_output_20261015/candidate_stop_v1.json')]
    for row in sources+materials+protected:verify({k:row[k] for k in ('binding','identity')})
    point_specs={f'joint_Adam_{tag}_{sign}':dict(direction='joint_Adam',epsilon=h*c)
        for tag,h in [('h',1e-4),('half_h',5e-5)] for sign,c in [('plus',1.),('minus',-1.)]}
    preflight=resource_preflight();OUT.mkdir()
    protocol=dict(status='PREPARED_ONE_REGION_FOUR_PARAMETER_NUMERICAL_POINTS',sources=sources,materials=materials,protected=protected,
        case=previous['case'],seed=previous['seed'],derived_encoder_hash=previous['derived_encoder_hash'],B1_hash=previous['B1_hash'],
        owner_seconds=1200,whole_case_seconds=1200,worker_seconds=960,watchdog_seconds=990,host_rss_bytes=8<<30,cuda_allocated_bytes=6<<30,
        export_bytes=32<<20,map_export_bytes=0,reserve_bytes=1<<20,field_cap=3200,expected_actual_field_calls=3200,
        parameter_VJPs=0,selected_region='left_fingers/0:60',direction_name='joint_Adam',direction_binding=pairing['direction_binding'],
        point_order=list(point_specs),point_specs=point_specs,fixed_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,
        temporary_anchor_hash=pairing['anchor_hash'],reference_sources=previous['reference_sources'],reference_definition=previous['reference_definition'],
        point_definition='theta1=(theta0+E302_v); each point=(theta0+E302_v)+signed_h*unchanged_E299_joint_Adam_unit_direction',
        expected_raw_arrays=52,expected_parameter_numerical_checks=3,numerical_steps_NOT_candidate_training_scales=True,
        selection_rule='Previously fixed joint Adam numerical direction, fixed prior h and half-h, no fit or winner selection',
        admission_rule='D_h and D_half each agree with archived full parameter pairing, and mutually agree at fixed abs1e-7/rel1e-4. Failure remains unresolved; no adaptive h.',
        cached_anchor_from_successful_E311=True,ordinary_rollout_shape=[1,34,192],
        optimizer_updates=0,optimizer_created=False,model_parameter_updates=0,new_parameter_points=4,new_parameter_solutions=0,
        all42_maps_authorized=False,training_authorized=False,quality='NOT_EVALUATED',authorization_required_before_run=True,physical_preflight=preflight)
    print(json.dumps(dict(status=protocol['status'],binding=save('protocol_v1.json',protocol))))

def check(protocol):
    for row in protocol['sources']:verify(row)
    expected={f'joint_Adam_{tag}_{sign}':dict(direction='joint_Adam',epsilon=h*c)
        for tag,h in [('h',1e-4),('half_h',5e-5)] for sign,c in [('plus',1.),('minus',-1.)]}
    require(protocol['point_order']==list(expected) and protocol['point_specs']==expected
        and protocol['selected_region']=='left_fingers/0:60' and protocol['fixed_h']==[1e-4,5e-5]
        and protocol['field_cap']==3200 and protocol['parameter_VJPs']==0 and protocol['owner_seconds']==1200
        and protocol['whole_case_seconds']==1200 and protocol['optimizer_updates']==0 and protocol['map_export_bytes']==0
        and protocol['derivative_abs']==1e-7 and protocol['derivative_rel']==1e-4,'Fixed four-point one-region numerical scope')

def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']=='ONE_REGION_ONE_DIRECTION_FOUR_PARAMETER_PROBES_TOTAL_1200_SECONDS' and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and authorization['direct_human_reply_confirmed'] is True,'Direct user20min four-point parameter numerical authorization bound to this exact protocol')
    resource_preflight()
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=protocol['owner_seconds'])
    save('pipeline_deadline_v1.json',dict(descriptor=descriptor,total_case_seconds=1200,collector_field_calls=0,maximum_finite_field_calls=3200,optimizer_updates=0,authorization_binding=snapshot(NS+'/user_authorization_v1.json')['binding']))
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
            require(result['status']=='COMPLETE_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT' and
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
    status='COMPLETE_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT' if not errors else 'FAIL_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT'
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
    from torch.nn.utils.stateless import _reparametrize_module
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies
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
    raw={};calls=dict(joint=0,audio=0,expression=0,gesture=0);records=[];handles=[]
    def capture(result,prefix):
        out={prefix+'_committed':result['committed'].detach().cpu().numpy().copy()}
        for i,value in enumerate(result['outputs']):out[prefix+'_window_'+str(i)]=value.detach().cpu().numpy().copy()
        for i,value in enumerate(result['prefix_history']):
            out[prefix+'_prefix_'+str(i)]=value['gt'].detach().cpu().numpy().copy()
            out[prefix+'_mask_'+str(i)]=value['outpainting_mask'].detach().cpu().numpy().copy()
        return out
    opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
    opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1
    opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(144123)
        model=CompleteReference(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True);model.requires_grad_(True);model.eval().double().cpu()
    before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Same full Double E9 source')
    entry=execution_state_hash(model,opt.device);params=list(model.named_parameters());buffers=dict(model.named_buffers())
    require(len(params)==552 and sum(v.numel() for n,v in params)==156042224 and len(buffers)==8,'Same complete topology')
    original_objects={n:id(v) for n,v in params};buffer_objects={n:id(v) for n,v in buffers.items()}
    layout=[];offset=0
    for n,v in params:layout.append(dict(name=n,shape=list(v.shape),offset=offset,count=v.numel()));offset+=v.numel()
    prior=json.loads((ROOT/material['prior_worker']).read_bytes());require(layout==prior['named_layout'],'Original coordinate order and names')
    anchor={n:torch.from_numpy(v) for n,v in B1.items()};direction={}
    with (ROOT/material['anchor_delta']).open('rb') as f,(ROOT/material['basis_joint_Adam']).open('rb') as d:
        for n,v in params:
            budget();a=np.fromfile(f,dtype=np.float64,count=v.numel());u=np.fromfile(d,dtype=np.float64,count=v.numel())
            require(a.size==u.size==v.numel() and np.isfinite(a).all() and np.isfinite(u).all(),'Full fixed anchor and unit direction')
            anchor[n]=v.detach()+torch.from_numpy(a.reshape(tuple(v.shape)));direction[n]=torch.from_numpy(u.reshape(tuple(v.shape)))
        require(f.read(1)==d.read(1)==b'','Every156M anchor and direction coordinate EOF')
    require(digest(anchor)==protocol['temporary_anchor_hash'],'Exact real parameter anchor including B1')
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Real inference-only numerical point')
            calls[name]+=1;require(calls[name]<=protocol['field_cap'],'Exact complete field cap')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:
        handles.append(module.register_forward_pre_hook(observer(name)))
    handles+=install_time_linear_bridges(model)
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    features=case_features(bank,protocol['case'],opt,opt.device)
    try:
        for point in protocol['point_order']:
            budget();torch.cuda.synchronize();start=clock.sample();previous=dict(calls)
            spec=protocol['point_specs'][point];state={n:anchor[n].to(opt.device) for n in buffers}
            for n,v in params:
                budget();state[n]=(anchor[n]+spec['epsilon']*direction[n]).to(opt.device)
            with _reparametrize_module(model,state,tie_weights=True,strict=True):
                point_hash=digest(model.state_dict())
                with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                    with torch.no_grad():
                        result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,
                            shape=(1,34,192),branch='cold_start',mode='normal',seed=protocol['case']['seed'],
                            device=opt.device,before_forward=budget)
                raw.update(capture(result,point));del result
                require(digest(model.state_dict())==point_hash and digest(dict(model.named_buffers()))==protocol['B1_hash'],'Temporary parameters and B1 unchanged by real inference')
            require({n:id(v) for n,v in model.named_parameters()}==original_objects
                and {n:id(v) for n,v in model.named_buffers()}==buffer_objects,'Original parameter and buffer objects restored')
            require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry
                and all(v.grad is None for n,v in params),'Every original source/RNG/options restored, empty grad')
            del state;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget();end=clock.sample()
            counts={k:calls[k]-previous[k] for k in calls};require(all(x==800 for x in counts.values()),'Each real point800 fields')
            row=dict(point=point,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=counts,
                temporary_point_hash=point_hash,source_restored=True,source_state_hash=before,original_objects_restored=True)
            records.append(row);save('progress_'+str(len(records))+'.json',row);print(json.dumps(row),flush=True)
    finally:
        for h in handles:h.remove()
    require(all(x==3200 for x in calls.values()) and len(raw)==52,'All four points and52 original arrays')
    require(digest(anchor)==protocol['temporary_anchor_hash'] and digest(model.state_dict())==before
        and execution_state_hash(model,opt.device)==entry,'Exact fixed anchor and source restoration')
    with (OUT/'finite_point_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**raw)
    result=dict(status='COMPLETE_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT',pid=os.getpid(),native_birth_100ns=common.native_birth()[0],
        actual_counts=calls,records=records,named_layout=layout,parameter_coordinates=156042224,parameter_tensors=552,
        actual_parameter_VJPs=0,new_parameter_points=4,parameter_direction_name='joint_Adam',selected_region=protocol['selected_region'],
        temporary_anchor_hash=protocol['temporary_anchor_hash'],source_state_before=before,source_state_after=digest(model.state_dict()),
        execution_before=entry,execution_after=execution_state_hash(model,opt.device),all_source_states_restored=True,
        raw_binding=snapshot(NS+'/finite_point_outputs_v1.npz',budget)['binding'],optimizer_updates=0,optimizer_created=False,
        model_parameter_updates=0,new_parameter_solutions=0,candidate_checkpoints_written=False,
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed,independent_review=False)
    del model,source,anchor,direction;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],binding=save('worker_result_v1.json',result))),flush=True)
    return 0

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_FIXED_PARAMETER_DIRECTION_FOUR_POINTS')
