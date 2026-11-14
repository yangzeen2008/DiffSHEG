# -*- coding: utf-8 -*-
"""One immutable E374 actual point plus exact E346 full-output parity; zero updates."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e375_current28_fixed_point_v1.py'
NS='logs/e375_current28_fixed_point_20261018';OUT=ROOT/NS
PREV='logs/e293_activity_projection_audit_20261014'


def export_bytes():
    return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file() and
               not x.name.endswith(('_gradients.bin','_displacement.bin'))) if OUT.exists() else 0
def map_bytes():return sum(x.stat().st_size for x in OUT.glob('*_displacement.bin')) if OUT.exists() else 0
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
    common.framework_free();require(not OUT.exists(),'Unique E375 single-point preparation')
    from assets import materialize_e374_current28_candidate_v1 as export_module
    export=export_module.load('materialization_review_v1.json');outcome=export_module.load('materialization_outcome_v1.json')
    require(outcome['status']=='PASS_E374_CPU_EXPORT_AND_ORIGINAL_RESOURCES_CLOSED' and outcome['original_process_closed'] and not outcome['errors'] and export['all22_saved_readback_full_SHAs_verified'],'Accepted unique E374 export')
    previous=read('logs/e370_all_jerk_preparation_20261018/protocol_v1.json')
    keep={'checkpoint','config','bank','raw_B1','anchor_raw','anchor_delta','full_floors','quality_requirements','native_intervals'}
    materials=[x for x in previous['materials'] if x['role'] in keep]
    additions=[('quality_reference','logs/e296_finite_points_20261014/metrics_native_v1.json'),('candidate_review',export_module.NS+'/materialization_review_v1.json'),('candidate_outcome',export_module.NS+'/materialization_outcome_v1.json'),('finite_contract','logs/e372_correction_contract_20261018/one_CPU_assessment_and_finite_validation_contract_v1.json'),('fixed_problem','logs/e372_correction_contract_20261018/fixed28_row_current20_problem_v1.json'),('quality_coverage','logs/e371_all_jerk_consolidation_20261018/current173_coverage_completed_failed_derivatives_v1.json')]
    for role,path in additions:materials.append(dict(role=role,**snapshot(path)))
    materials.append(dict(role='fixed_total',**export['candidate']))
    selected_assets=set(common.HELPERS)|{'assets/probe_e300_physical_reference_v1.py','assets/probe_development_sampling_source_cost_v7.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','assets/diagnostic_transformer_forward_condition_reference_e299_v1.py','assets/diagnostic_transformer_full_generated_condition_e300_v1.py','assets/run_v5_rollout_stage0.py','assets/development_sampling_qpc_contract_e305_v1.py','assets/development_sampling_owned_clock_e305_v1.py','assets/audit_e277_original_double_cfm_preflight_r3.py'}
    sources=[x for x in previous['sources'] if x['binding']['path'].split('/')[0] in ('models','datasets','utils','trainers') or x['binding']['path'].startswith('.venv/') or x['binding']['path'] in selected_assets]
    new=(SOURCE,'assets/audit_e375_current28_fixed_point_v1.py','logs/run_e375_current28_fixed_point_pipeline_20261018_v1.py','assets/start_e375_current28_fixed_point_v1.py','assets/current28_native_gate_e375_v1.py','assets/fixed_point_gate_e342_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/face_min_branch_e338_v1.py')
    sources += [snapshot(path) for path in new]
    for row in sources+previous['protected']:verify(row)
    for row in materials:
        require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'Stable already SHA-reviewed material identity')
        if row['binding']['bytes']<4<<20:verify({k:row[k] for k in ('binding','identity')})
    OUT.mkdir()
    protocol=dict(status='PREPARED_E375_ONE_FIXED_CURRENT28_CANDIDATE_NO_GPU',sources=sources,protected=previous['protected'],materials=materials,
        reference_sources=previous['reference_sources'],derived_encoder_hash=previous['derived_encoder_hash'],B1_hash=previous['B1_hash'],
        temporary_anchor_hash=export['E346_anchor_hash'],candidate_state_hash=export['unique_candidate_state_hash'],seed=previous['seed'],case=previous['case'],
        owner_seconds=600,whole_case_seconds=600,worker_seconds=420,watchdog_seconds=440,CPU_seconds=120,cleanup_reserve_seconds=40,
        cuda_allocated_bytes=6<<30,host_rss_bytes=8<<30,export_bytes=32<<20,reserve_bytes=1<<20,map_export_bytes=0,
        field_cap=1600,expected_actual_field_calls=1600,parameter_VJPs=0,expected_raw_arrays=26,point_order=['anchor_E346','fixed_candidate'],
        optimizer_updates=0,model_parameter_updates=0,new_parameter_points=1,new_parameter_solutions=0,automatic_retries=0,
        actual_parameter_dtype='torch.float64',scientific_tolerance=0,physical_preflight='DEFERRED_TO_FUTURE_SEPARATELY_ACCEPTED_RUNTIME',
        selection_rule='Exactly E374 immutable candidate from fixed E373 coefficients; no solve, scaling, alternative or fallback.',
        acceptance='All173 strict dual-reference native metrics plus42 canonical native absolute amplitude errors and1440 physical floors/existential upper. Record all147 passing-guard changes against exact E346; any new failure STOP. Rounded B1 energy intervals diagnostic only.',
        authorization_required_before_run=True,training_authorized=False,all_other_batches_authorized=False,
        prospective_scope='Future separately accepted shared600sec case includes fresh physical preflight, E346800 fields plus unique candidate800 fields, full CPU native review and cleanup; no backward, new solve, training, retry, promotion or sealed holdout.')
    pb=save('protocol_v1.json',protocol)
    cp=save('CPU_review_plan_v1.json',dict(source_binding=snapshot('assets/audit_e375_current28_fixed_point_v1.py')['binding'],protocol_binding=pb,CPU_seconds=120,CPU_RSS_bytes=2<<30,latest_owner_second=560,original_profile_metric_count=173,original_activity_region_count=42,physical_floor_count=1440,scientific_tolerance=0,uses_original_pipeline_deadline=True,training_authorized=False))
    print(json.dumps(dict(status=protocol['status'],binding=pb,CPU_plan_binding=cp,GPU_started=False)),flush=True)


def check(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['point_order']==['anchor_E346','fixed_candidate'] and protocol['field_cap']==1600 and protocol['parameter_VJPs']==0 and protocol['owner_seconds']==600 and protocol['worker_seconds']==420 and protocol['watchdog_seconds']==440 and protocol['CPU_seconds']==120 and protocol['expected_raw_arrays']==26 and protocol['optimizer_updates']==0,'One fixed point and archived anchor, shared10min, no backward or update')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    authorization=load('user_authorization_v1.json')
    require(authorization['scope']=='ONE_CURRENT28_FIXED_POINT_ANCHOR_PARITY_AND_CPU_600_SECONDS' and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and authorization['direct_human_reply_confirmed'] is True,'Current human continuation bound to the single fixed current28 point and total10min')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    pipeline=load('pipeline_deadline_v1.json');descriptor=pipeline['descriptor']
    require(pipeline['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and os.getppid()==descriptor['owner_pid'],'Original coordinator owns shared clock before all runtime preflight')
    first=clock.sample();qpc.require_domain(descriptor,first);birth,birth_seconds=common.native_birth()
    require(first['tick']<descriptor['owner_start_tick']+420*first['frequency_hz'],'GPU phase still within owner420')
    resource_preflight()
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,
        descriptor=descriptor,attempt=1,automatic_retries=0,optimizer_updates_authorized=0,
        scope='User continuation: the already specified one-case bounded zero-update diagnostic'))
    started=time.monotonic();last=first['tick'];job=None;active=None;construction=None
    peak=0;errors=[];result=None;cleanup=None
    def budget():
        nonlocal last,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now)
        require(last<=tick<descriptor['owner_start_tick']+420*descriptor['frequency_hz'],'GPU supervisor owner420 phase deadline');last=tick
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
                case_deadline_tick=min(descriptor['owner_start_tick']+420*start['frequency_hz'],start['tick']+protocol['worker_seconds']*start['frequency_hz']),
                command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(active)
            while active.poll() is None:
                budget();now=clock.sample()
                require(now['tick']<descriptor['owner_start_tick']+420*now['frequency_hz'],'GPU supervisor stop before independent owner440 watchdog')
                time.sleep(.1)
            require(active.returncode==0,'Actual worker completion')
            signal=support.wait_original_process_signal(active,time.monotonic()+2)
            closed=closer.close_original_popen_handle(active);active=None
            require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original handle close')
            result=load('worker_result_v1.json')
            require(result['status']=='COMPLETE_ONE_CURRENT28_FIXED_POINT_AND_ANCHOR_NO_COMMIT' and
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
    status='COMPLETE_ONE_CURRENT28_FIXED_POINT_AND_ANCHOR_NO_COMMIT' if not errors else 'FAIL_ONE_CURRENT28_FIXED_POINT_AND_ANCHOR_NO_COMMIT'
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
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_B1'],allow_pickle=False) as z:
        archived=z['ordinary_B1'].copy();B1={name[10:]:z[name].copy() for name in z.files if name.startswith('buffer_B1_')}
    config=json.loads((ROOT/material['config']).read_bytes());source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Exact same actual E9')
    require(config['fm_expression_condition']=='x0' and config['fm_prefix_condition'],'Actual FM x0 and live known-prefix path')
    require(digest({n:torch.from_numpy(v) for n,v in B1.items()})==protocol['B1_hash'],'Every actual B1 buffer')
    with np.load(ROOT/material['anchor_raw'],allow_pickle=False) as z:archived_full={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    archived=archived_full['fixed_candidate_committed']
    opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
    opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1;opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(144123)
        model=CompleteReference(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True);del source;gc.collect();model.eval().double().cpu()
    before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Exact same Double E9 source before temporary inference')
    entry=execution_state_hash(model,opt.device);params=list(model.named_parameters());buffers=dict(model.named_buffers());objects={n:id(v) for n,v in params};buffer_objects={n:id(v) for n,v in buffers.items()}
    layout=[];offset=0
    for name,v in params:layout.append(dict(name=name,shape=list(v.shape),offset=offset,count=v.numel()));offset+=v.numel()
    candidate_review=read(material['candidate_review']);require(offset==156042224 and len(params)==552 and len(buffers)==8 and layout==candidate_review['named_layout'],'Every original552 parameter name/shape/offset')
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141);features=case_features(bank,protocol['case'],opt,opt.device)
    calls=dict(joint=0,audio=0,expression=0,gesture=0);records=[];raw={};handles=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Native temporary inference only, no backward')
            calls[name]+=1;require(calls[name]<=1600,'Exact two-point field cap')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
    handles+=install_time_linear_bridges(model)
    def capture(result,prefix):
        values={prefix+'_committed':result['committed'].detach().cpu().numpy().copy()}
        for i,v in enumerate(result['outputs']):values[prefix+'_window_'+str(i)]=v.detach().cpu().numpy().copy()
        for i,v in enumerate(result['prefix_history']):values[prefix+'_prefix_'+str(i)]=v['gt'].detach().cpu().numpy().copy();values[prefix+'_mask_'+str(i)]=v['outpainting_mask'].detach().cpu().numpy().copy()
        return values
    try:
        for point in protocol['point_order']:
            role='anchor_delta' if point=='anchor_E346' else 'fixed_total';state={n:torch.from_numpy(v).to(opt.device) for n,v in B1.items()}
            with (ROOT/material[role]).open('rb') as f:
                for n,v in params:
                    budget();delta=np.fromfile(f,dtype=np.float64,count=v.numel());require(delta.size==v.numel() and np.isfinite(delta).all(),'Full fixed parameter displacement')
                    state[n]=(v.detach()+torch.from_numpy(delta.reshape(tuple(v.shape)))).to(opt.device)
                require(f.read(1)==b'','All156M displacement coordinates exact EOF')
            torch.cuda.synchronize();start=clock.sample();prior=dict(calls)
            with _reparametrize_module(model,state,tie_weights=True,strict=True):
                point_hash=digest(model.state_dict())
                if point=='anchor_E346':require(point_hash==protocol['temporary_anchor_hash']==candidate_review['E346_anchor_hash'],'Original measured E346 reproduced')
                if point=='fixed_candidate':require(point_hash==protocol['candidate_state_hash']==candidate_review['unique_candidate_state_hash'],'Exact E374 saved unique Double candidate')
                require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Exact frozen B1')
                with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                    with torch.no_grad():result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,shape=(1,34,192),branch='cold_start',mode='normal',seed=protocol['case']['seed'],device=opt.device,before_forward=budget)
                values=capture(result,point);del result
                if point=='anchor_E346':
                    require(np.array_equal(values[point+'_committed'],archived),'Exact original full60 anchor parity')
                    require(len(values)==len(archived_full)==13 and all(np.array_equal(value,archived_full[key.replace('anchor_E346','fixed_candidate',1)]) for key,value in values.items()),'Every archived anchor window/prefix/mask exact')
                raw.update(values);del values
                require(digest(model.state_dict())==point_hash and digest(dict(model.named_buffers()))==protocol['B1_hash'],'Temporary point and B1 unchanged by inference')
            torch.cuda.synchronize();end=clock.sample();counts={k:calls[k]-prior[k] for k in calls};require(all(v==800 for v in counts.values()),'Exactly800 fields per complete point')
            require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry and {n:id(v) for n,v in model.named_parameters()}==objects and {n:id(v) for n,v in model.named_buffers()}==buffer_objects,'Original source/options/RNG/parameter and buffer objects restored after each point')
            row=dict(point=point,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=counts,temporary_point_state_hash=point_hash,original_source_restored=True,original_objects_restored=True);records.append(row);save('progress_'+str(len(records))+'.json',row)
            print(json.dumps(row),flush=True);del state;gc.collect();torch.cuda.empty_cache();budget()
    finally:
        for h in handles:h.remove()
    require(calls==dict.fromkeys(('joint','audio','expression','gesture'),1600) and len(raw)==26 and all(v.grad is None for n,v in params),'Exactly two full forwards, all raw arrays and empty source gradients')
    with (OUT/'finite_point_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**raw);f.flush();os.fsync(f.fileno())
    result=dict(status='COMPLETE_ONE_CURRENT28_FIXED_POINT_AND_ANCHOR_NO_COMMIT',pid=os.getpid(),native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,named_layout=layout,state_hash_before=before,state_hash_after=digest(model.state_dict()),execution_hash_before=entry,execution_hash_after=execution_state_hash(model,opt.device),raw_binding=snapshot(NS+'/finite_point_outputs_v1.npz',budget)['binding'],consumed_candidate_binding=next(x['binding'] for x in protocol['materials'] if x['role']=='fixed_total'),full_archived_anchor_parity=True,original_parameter_and_buffer_objects_restored=True,new_parameter_points=1,parameter_VJPs=0,optimizer_updates=0,optimizer_created=False,model_parameter_updates=0,candidate_checkpoints_written=False,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed)
    del model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],binding=save('worker_result_v1.json',result))),flush=True);return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:sys.exit(run())
    elif args==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_ONE_FIXED_POINT_NO_EXECUTION')
