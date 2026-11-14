"""Owned, one-shot actual E9 cold/full activity pullback; zero updates.

Describe by default; --prepare freezes inputs; --run starts the bounded GPU
diagnostic. Three actual parameter VJPs, full binary maps, no optimizer/CFM.
"""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e294_real_activity_pullback_r2.py'
NS='logs/e294_real_activity_pullback_20261014_r2';OUT=ROOT/NS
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
    common.framework_free();require(not OUT.exists(),'Fresh diagnostic namespace')
    design=json.loads((ROOT/PREV/'next_real_pullback_design_v1.json').read_bytes())
    review=json.loads((ROOT/PREV/'projection_review_v1.json').read_bytes())
    old=json.loads((ROOT/'logs/e289_reconstruction_local_trial_20261014/protocol_v1.json').read_bytes())
    previous=json.loads((ROOT/PREV/'offline_plan_v1.json').read_bytes())
    for b in previous['source_bindings']+previous['protected_bindings']+previous['material_bindings']:
        require(snapshot(b['path'])['binding']==b,'Prior bound evidence/source content')
    require(design['selected_case']=='initial_cold_start_full' and design['constraint_group']=='right_fingers'
            and not design['parameter_update'],'Frozen one-case question')
    for b in (design['source_review_binding'],design['source_arrays_binding']):
        require(snapshot(b['path'])['binding']==b,'Bound projection evidence')
    row=next(x for x in review['unit_reviews'] if x['stage']=='initial' and
             x['mode']=='cold_start' and x['scope']=='full')
    finger=next(x for x in row['rows'] if x['group']=='right_fingers')
    require(finger['active'] and finger['energy_gradient_array']==design['gradient_keys']['energy'],
            'Preselected native physical constraint')
    files=set(common.HELPERS)|{SOURCE,'assets/development_sampling_qpc_contract_e279_v1.py',
        'assets/development_sampling_owned_clock_e279_v1.py','assets/diagnostic_live_rollout64_v1.py',
        'assets/diagnostic_original_noise64_v1.py','assets/run_v5_rollout_stage0.py'}
    for folder in ('models','datasets','utils','trainers'):
        files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/folder).rglob('*.py'))
    sources=[snapshot(path) for path in sorted(files)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    materials=[]
    for row in old['materials']:
        item=snapshot(row['binding']['path']);require(item['binding']==row['binding'],'Exact original material')
        materials.append(dict(role=row['role'],**item))
    for role,b in [('projection_arrays',design['source_arrays_binding']),
                   ('base_arrays',json.loads((ROOT/'logs/e292_centered_motion_audit_20261014/objective_review_v1.json').read_bytes())['cotangent_binding']),
                   ('raw_outputs',previous['material_bindings'][0])]:
        item=snapshot(b['path']);require(item['binding']==b,'Exact cotangent/archive material')
        materials.append(dict(role=role,**item))
    protected=[snapshot(b['path']) for b in previous['protected_bindings']]
    protected += [snapshot(PREV+'/'+name) for name in ('next_real_pullback_design_v1.json',
        'projection_review_v1.json','delivery_receipt_v1.json')]
    # Bind the actual narrower native clock contract before the launch boundary.
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    validated_clock=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=1200)
    require(validated_clock['wall_seconds']==1200,'Real native clock accepts fixed cap')
    protected += [snapshot('assets/probe_e294_real_activity_pullback_v1.py'),
        snapshot('logs/e294_real_activity_pullback_20261014/protocol_v1.json'),
        snapshot('logs/e294_real_activity_pullback_20261014/prepared_CPU_review_v1.json'),
        snapshot('logs/e294_real_activity_pullback_20261014/prelaunch_failure_v1.json')]
    preflight=resource_preflight();OUT.mkdir()
    protocol=dict(status='PREPARED_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE',sources=sources,
        materials=materials,protected=protected,design=design,finger_row=finger,
        case=old['plan']['arms'][0]['shared']['steps'][0]['case'],
        derived_encoder_hash=old['derived_encoder_hash'],source_encoder_hash=ENCODER,
        owner_seconds=1200,worker_seconds=1080,watchdog_seconds=1105,
        host_rss_bytes=8<<30,cuda_allocated_bytes=6<<30,export_bytes=32<<20,
        map_export_bytes=4<<30,reserve_bytes=1<<20,field_cap=6400,
        expected_actual_field_calls=4000,parameter_VJPs=3,
        VJP_order=['original','projected','energy'],optimizer_updates=0,
        optimizer_created=False,original_CFM_included=False,Adam_measured=False,
        seed=144123,archived_normal_and_checkpoint_full_parity_required=True,
        graph_storage='One retained native four-window checkpoint graph, three full VJPs '
                      'streamed independently to Float64 binary maps; no persistent GPU gradient maps',
        unused_parameter_policy='None retained in layout metadata, materialized zeros in full map',
        physical_preflight=preflight,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=protocol['status'],binding=save('protocol_v1.json',protocol))))


def check(protocol):
    for s in protocol['sources']:verify(s)
    require(protocol['field_cap']==6400 and protocol['parameter_VJPs']==3 and
            protocol['optimizer_updates']==0 and protocol['owner_seconds']==1200 and
            protocol['VJP_order']==['original','projected','energy'],'Fixed finite diagnostic')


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
            require(result['status']=='COMPLETE_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE' and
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
    status='COMPLETE_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE' if not errors else 'FAIL_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE'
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
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state,execution_state_hash
    from torch.utils.checkpoint import set_checkpoint_early_stop
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_outputs'],allow_pickle=False) as z:archived=z['initial_cold_start_commit'].copy()
    keys=protocol['design']['gradient_keys']
    with np.load(ROOT/material['base_arrays'],allow_pickle=False) as z:original=z[keys['original_E292']].copy()
    with np.load(ROOT/material['projection_arrays'],allow_pickle=False) as z:
        projected=z[keys['projected']].copy();support=z[keys['energy']].copy()
    energy=np.zeros_like(original);fr=protocol['finger_row'];energy[:,fr['start']:fr['stop'],fr['coordinates']]=support
    seeds=dict(original=original,projected=projected,energy=energy)
    require(all(x.shape==(1,60,192) and x.dtype==np.float64 and np.isfinite(x).all() for x in seeds.values()),'Fixed complete cotangents')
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
    before=digest(model.state_dict());require(before==protocol['derived_encoder_hash'],'Exact Double E9 state')
    entry=execution_state_hash(model,opt.device)
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    params=list(model.named_parameters());N=sum(v.numel() for n,v in params)
    require(len(params)==552 and N==156042224 and all(v.grad is None and v.dtype==torch.float64 for n,v in params),'Full real topology')
    calls=dict(joint=0,audio=0,expression=0,gesture=0);handles=[];records=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training,'Actual eval field');calls[name]+=1
            require(calls[name]<=protocol['field_cap'],'Actual field cap')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:
        handles.append(module.register_forward_pre_hook(observer(name)))
    handles+=install_time_linear_bridges(model)
    def timed(stage,action,expected_calls):
        budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls)
        value=action();torch.cuda.synchronize();end=clock.sample();budget()
        delta={k:calls[k]-prior[k] for k in calls}
        require(all(x==expected_calls for x in delta.values()),'Exact actual stage field counts')
        row=dict(stage=stage,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=delta)
        records.append(row);save('progress_'+str(len(records))+'.json',row)
        print(json.dumps(row),flush=True);return value
    maps=[];layout=[];case=protocol['case'];features=case_features(bank,case,opt,opt.device)
    try:
        with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
            with torch.no_grad():
                normal=timed('ordinary_cold_four_window',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),
                    features,shape=(1,34,192),branch='cold_start',mode='normal',seed=case['seed'],
                    device=opt.device,before_forward=budget),800)
            normal_array=normal['committed'].cpu().numpy().copy();del normal
            require(np.array_equal(normal_array,archived),'Complete initial archived output parity')
            with set_checkpoint_early_stop(False):
                result=timed('checkpoint_cold_four_window',lambda:run_stage0_rollout(sampler,ActualFloat64Field(model),
                    features,shape=(1,34,192),branch='cold_start',mode='checkpoint',seed=case['seed'],
                    device=opt.device,before_forward=budget),800)
                committed=result['committed'];checkpoint_array=committed.detach().cpu().numpy().copy()
                require(np.array_equal(checkpoint_array,archived),'Complete checkpoint/archive output parity')
                for index,label in enumerate(protocol['VJP_order']):
                    cotangent=torch.from_numpy(seeds[label]).to(opt.device)
                    gradients=timed('parameter_VJP_'+label,lambda:torch.autograd.grad(committed,
                        [v for n,v in params],grad_outputs=cotangent,retain_graph=index<2,allow_unused=True),800)
                    path=OUT/(label+'_gradients.bin');offset=0;connection=[]
                    with path.open('xb') as f:
                        for j,((name,param),grad) in enumerate(zip(params,gradients)):
                            budget();connection.append(grad is not None)
                            value=torch.zeros(param.shape,dtype=torch.float64) if grad is None else grad.detach().cpu()
                            require(value.dtype==torch.float64 and torch.isfinite(value).all(),'Finite full real parameter VJP')
                            raw=memoryview(value.numpy()).cast('B');require(f.write(raw)==len(raw),'Complete raw gradient write')
                            if index==0:layout.append(dict(name=name,shape=list(param.shape),offset=offset,count=param.numel()))
                            offset+=param.numel();del value
                        f.flush();os.fsync(f.fileno())
                    require(offset==N and path.stat().st_size==N*8,'Complete actual named map')
                    maps.append(dict(label=label,binding=snapshot(NS+'/'+path.name,budget)['binding'],
                                     connected=connection,connected_parameter_count=sum(connection)))
                    del gradients,cotangent;gc.collect();torch.cuda.empty_cache()
                    require(all(v.grad is None for n,v in params),'No gradient accumulation')
            del result,committed;gc.collect();torch.cuda.empty_cache()
    finally:
        for h in handles:h.remove()
    require(execution_state_hash(model,opt.device)==entry and digest(model.state_dict())==before,
            'Full buffers/weights/modes/options/RNG preserved')
    require(all(x==protocol['expected_actual_field_calls'] for x in calls.values()),'Exact complete4000 actual fields')
    with (OUT/'raw_output_parity_v1.npz').open('xb') as f:
        np.savez_compressed(f,ordinary=normal_array,checkpoint=checkpoint_array,
                            original_cotangent=original,projected_cotangent=projected,energy_cotangent=energy)
    arrays={row['label']:np.memmap(ROOT/row['binding']['path'],dtype=np.float64,mode='r',shape=(N,)) for row in maps}
    products={key:0. for key in ('energy_original','energy_projected','energy_energy','original_original','projected_projected')}
    for start in range(0,N,262144):
        budget();a=arrays['energy'][start:start+262144];b=arrays['original'][start:start+262144];c=arrays['projected'][start:start+262144]
        for key,u,v in [('energy_original',a,b),('energy_projected',a,c),('energy_energy',a,a),
                         ('original_original',b,b),('projected_projected',c,c)]:products[key]+=float(np.dot(u,v))
    for value in arrays.values():value._mmap.close()
    del arrays,a,b,c
    result=dict(status='COMPLETE_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE',pid=os.getpid(),
        native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,
        parameter_tensors=552,parameter_coordinates=N,parameter_VJPs=3,named_layout=layout,
        gradient_maps=maps,full_normal_checkpoint_archive_parity=True,
        raw_binding=snapshot(NS+'/raw_output_parity_v1.npz',budget)['binding'],
        state_hash_before=before,state_hash_after=digest(model.state_dict()),
        execution_hash_before=entry,execution_hash_after=execution_state_hash(model,opt.device),
        output_pairings=dict(original=float(np.sum(energy*original)),projected=float(np.sum(energy*projected))),
        actual_parameter_products=products,negative_gradient_activity_derivative=-products['energy_projected'],
        optimizer_updates=0,optimizer_created=False,original_CFM_included=False,Adam_measured=False,
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed,independent_review=False)
    del model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],products=products,binding=save('worker_result_v1.json',result))),flush=True)
    return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:sys.exit(run())
    elif args==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE')
