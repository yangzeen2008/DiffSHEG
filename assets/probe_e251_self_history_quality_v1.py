"""Explicit four-process E9 full self-history comparison; no training or old-token reuse.

Each fresh CUDA process generates 16 own-history windows for one seed and solver.
Total authorized field calls: 9600. One parent owns a kill-on-close Windows Job,
the original 900s experiment deadline and 240s worker/270s watchdog bounds.
No warmup, optimizer, gradient VJP, full-chain quality claim or default change.
"""
from pathlib import Path
import ast,copy,hashlib,importlib,importlib.abc,importlib.util,json,os,stat,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/probe_e251_self_history_quality_v1.py'
NS='logs/e251_self_history_quality_20261013';OUT=ROOT/NS
PREVIOUS='logs/e250_cold_sampling_cost_20261013/final_receipt_v1.json'
PREVIOUS_SHA='6e72c77649733097eef01a2af55537d87d6b68ddc4c9d6237c8bfc5b4345ad07'
BASE='C:/Users/yangz/AppData/Local/Programs/Python/Python39/python.exe'
UUID='GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54'
GPU_NAME='NVIDIA GeForce RTX 4070 SUPER'
ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED=144123
HELPERS=(SOURCE,'utils/rollout_process_supervisor.py','assets/development_sampling_owned_job_construction_v1.py',
 'assets/development_sampling_qpc_contract_v1.py','assets/development_sampling_owned_clock_v1.py',
 'assets/development_sampling_popen_close_v1.py','assets/development_sampling_native_reference_support_v5.py',
 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py',
 'assets/score_e251_self_history_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')
def require(ok,message):
    if not ok:raise RuntimeError(message)
def identity(s):return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def plain(path):
    s=path.lstat();require(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode) and not getattr(s,'st_file_attributes',0)&0x400,'Ordinary input file');return s
def snapshot(path,check=lambda:None):
    p=Path(path);p=p if p.is_absolute() else ROOT/p;s=plain(p);h=hashlib.sha256();count=0
    with p.open('rb') as f:
        require(identity(os.fstat(f.fileno()))==identity(s),'Original input handle')
        while True:
            check();raw=f.read(1<<20)
            if not raw:break
            h.update(raw);count+=len(raw);check()
        require(identity(os.fstat(f.fileno()))==identity(s),'Input handle stable')
    require(identity(plain(p))==identity(s) and count==s.st_size,'Input path stable')
    label=p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    return dict(binding=dict(path=label,bytes=count,sha256=h.hexdigest()),identity=identity(s))
def verify(row,check=lambda:None):require(snapshot(row['binding']['path'],check)==row,'Raw SHA and all five identity fields unchanged')
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=2<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Fixed metadata and export caps')
    with (OUT/name).open('xb') as f:require(f.write(raw)==len(raw),'Complete exclusive publication');f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def export_bytes():return sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) if OUT.exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())
def framework_free():require(not any(n.split('.')[0] in ('torch','numpy','models','datasets','trainers') for n in sys.modules),'Framework-free parent')
def helpers():
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_owned_job_construction_v1 as jobs
    from assets import development_sampling_popen_close_v1 as closer
    from assets import development_sampling_native_reference_support_v5 as support
    return qpc,jobs,closer,support
def prepare():
    framework_free();require(not OUT.exists(),'Fresh once-only self-history namespace')
    old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned successful cold-cost archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_COLD_SINGLE_WINDOW_COST_PAIR','Actual E9 cold-cost predecessor')
    baseline=json.loads((ROOT/next(b['path'] for b in final['artifact_bindings'] if b['path'].endswith('/preservation_v1.json'))).read_bytes())
    rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-e9-cold-sampling-cost.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        r=snapshot(b['path']);require(r['binding']==b,'Original preceding cold-cost raw');rows[b['path']]=r
    for r in rows.values():verify(r)
    tree=ast.parse((ROOT/'assets/development_sampling_full_material_v2.py').read_bytes())
    fixed_node=next(n.value for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=='_FIXED_ROWS')
    class Constants(ast.NodeTransformer):
        def visit_Name(self,node):
            require(node.id=='EMPTY_SHA256','Only documented empty-file SHA');return ast.copy_location(ast.Constant(value=hashlib.sha256(b'').hexdigest()),node)
    fixed=ast.literal_eval(Constants().visit(fixed_node));materials=[]
    for role,path,size,sha in fixed:
        r=snapshot(path);require(r['binding']['bytes']==size and r['binding']['sha256']==sha,'Same original development material');r['role']=role;materials.append(r)
    sources=[snapshot(path) for path in sorted(set(HELPERS)|{r['binding']['path'] for r in materials if r['binding']['path'].endswith('.py')})]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20 and all(r['binding']['bytes']<=1<<20 for r in sources),'Unchanged source caps')
    for r in sources:compile((ROOT/r['binding']['path']).read_bytes(),str(ROOT/r['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[path] for path in sorted(rows)],previous=old['binding']))
    cases=[dict(steps=50,seed=144123),dict(steps=25,seed=144123),dict(steps=25,seed=244123),dict(steps=50,seed=244123)]
    protocol=dict(schema='E251_SELF_HISTORY_DEVELOPMENT_COMPARISON_V1',sources=sources,materials=materials,previous=old['binding'],cases=cases,
        steps_order=[50,25,25,50],seeds=[144123,244123],expected_calls=[3200,1600,1600,3200],total_field_calls=9600,
        batch_size=4,shape=[4,34,192],windows_per_chain=16,committed_shape=[4,180,192],first_commit=[0,30],later_commit=[20,30],next_history=[10,30],lookahead=[30,34],
        clips=['1_wayne_0_114_114','2_scott_0_104_104','3_solomon_0_81_81','4_lawrence_0_87_87'],
        source_local_window_indices=list(range(10,26)),source_start_frame15=100,seed_rule='seed_base + window_index',
        fresh_process_each=True,warmup_calls=0,gt_prefix=False,own_history=True,postprocessing=False,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',
        owner_seconds=900,worker_seconds=240,watchdog_seconds=270,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=32<<20,reserve_bytes=1<<20,
        training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,quality='PENDING_DEVELOPMENT_DESCRIPTIVE_EVALUATION',
        independent_review=False,full_gradient_scientific_completions='0/2',formal_margin='NOT_SET',training_admission='NO_GO',
        cold_window_replay=dict(seed=144123,reference_paths={str(s):'logs/e250_cold_sampling_cost_20261013/generated_'+str(s)+'.npy' for s in (50,25)},bitwise_required=True),
        quality_contract=dict(scopes=['complete180','cold30','continuation150'],pose=['all','arm','finger','left_finger','right_finger'],face=['all','upper_face','mouth_jaw','jawOpen','brow'],
            methods=['SO3_geodesic_RMS_P95_PCK_lt_0.5rad','raw_face_coefficient_RMSE','pred_GT_step_angle_P95_max','local_increment_speed_and_jerk_proxy_RMS','motion_amplitude_relative_to_GT'],
            gt_pose='raw_gt_axis_angle',gt_face='raw_gt_face',gt_frames=[0,180],gt_used_only_by_posthoc_CPU_score=True,
            acceptance_margin=None,formal_noninferiority=False,overlapping_windows_independent=False,CPU_wall_seconds=30,CPU_host_rss_bytes=2<<30),
        timing_scope='sum of 16 synchronized sampler intervals per chain, including each first sampler cold interval and observer overhead; excludes condition preparation, seeding, D2H, saves and state checks; separate chain wall interval includes preparation and durable per-window observations')
    print(json.dumps(dict(status='PREPARED_SELF_HISTORY_COMPARISON',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows),field_call_cap=9600)))
def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['cases']==[dict(steps=50,seed=144123),dict(steps=25,seed=144123),dict(steps=25,seed=244123),dict(steps=50,seed=244123)]
        and protocol['expected_calls']==[3200,1600,1600,3200] and protocol['total_field_calls']==9600 and protocol['windows_per_chain']==16,'Exact frozen full-chain specification')
def native_birth():
    import ctypes as c
    from ctypes import wintypes as w
    k=c.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=w.HANDLE
    k.GetProcessTimes.argtypes=[w.HANDLE]+[c.POINTER(w.FILETIME)]*4
    values=[w.FILETIME() for _ in range(4)];require(k.GetProcessTimes(k.GetCurrentProcess(),*[c.byref(v) for v in values]),'Original current process birth')
    birth=values[0].dwLowDateTime+(values[0].dwHighDateTime<<32)
    return birth,float(birth/10**7-11644473600)
def run():
    import subprocess
    framework_free();p=load('protocol_v1.json');check_sources(p)
    require(not (OUT/'run_consumed_v1.json').exists(),'One parent execution, no retry')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_seconds=native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=900)
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
    results=[];failures=[];job=None;active=None;started=time.monotonic();last_tick=first['tick'];peak=0;cleanup=None;construction_error=None
    def budget():
        nonlocal last_tick,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now);require(last_tick<=tick<descriptor['owner_deadline_tick'],'Original live parent QPC deadline');last_tick=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if job is not None:
            members=job.members();require(len(members)<=3,'Bounded owned process count');rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss);require(rss<=4<<30,'Owned tree RSS cap')
        require(export_bytes()+(1<<20)<=32<<20,'Original export reserve')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as error:construction_error=error;raise
        for case in p['cases']:
            steps,seed=case['steps'],case['seed'];label=str(steps)+'_'+str(seed)
            budget();case_start=clock.sample();nonce=uuid.uuid4().hex
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command=[str(Path(BASE)),'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',str(steps),str(seed)]
            with (OUT/f'worker_{label}_stdout.txt').open('xb') as stdout,(OUT/f'worker_{label}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{label}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),owner_native_birth_100ns=birth,
                    descriptor=descriptor,case_start_sample=case_start,case_deadline_tick=min(descriptor['owner_deadline_tick'],case_start['tick']+240*case_start['frequency_hz']),
                    nonce=nonce,steps=steps,seed=seed,command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<case_start['tick']+270*now['frequency_hz'],'Original per-worker watchdog deadline');time.sleep(.1)
                require(active.returncode==0,'Actual cost worker returned successfully')
                deadline=time.monotonic()+2;signal=support.wait_original_process_signal(active,deadline)
                close=closer.close_original_popen_handle(active);active=None
                result=load(f'worker_{label}_result.json');require(result['status']=='PASS_COMPLETE_SELF_HISTORY_CHAIN' and result['actual_field_calls']==4*steps*16 and result['steps']==steps and result['seed']==seed and result['completed_windows']==16,'Exact completed real field calls')
                result['parent_popen_close']=close;result['parent_process_signal_wait']=signal;results.append(result)
        budget()
    except BaseException as error:failures.append(dict(type=type(error).__name__,message=str(error)))
    finally:
        if construction_error is not None:
            try:job=jobs.recover_failed_job(construction_error)
            except BaseException as error:failures.append(dict(type=type(error).__name__,message=str(error)))
        if job is not None:
            cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,error:failures.append(dict(stage=stage,type=type(error).__name__,message=str(error))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:
        failures.append(dict(type='CleanupIncomplete',message='Original Job empty and checked physical close required'))
    for row in p['sources']:
        try:verify(row)
        except BaseException as error:failures.append(dict(type=type(error).__name__,message=str(error)))
    for row in load('preservation_v1.json')['protected']:
        try:verify(row)
        except BaseException as error:failures.append(dict(type=type(error).__name__,message=str(error)))
    status='PASS_COMPLETE_SELF_HISTORY_GENERATION' if not failures and len(results)==4 else 'FAIL_COMPLETE_SELF_HISTORY_GENERATION'
    summary=dict(status=status,results=results,errors=failures,owner_descriptor=descriptor,parent_pid=os.getpid(),
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_rss_bytes=peak,owned_cleanup=cleanup,
        field_calls=sum(r['actual_field_calls'] for r in results),optimizer_updates=0,training_authorized=False,
        scientific_completion=False,quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO',independent_review=False)
    if status.startswith('PASS'):
        summary['paired_50_over_25_ratios']={str(seed):next(r['sampling_seconds'] for r in results if r['seed']==seed and r['steps']==50)/next(r['sampling_seconds'] for r in results if r['seed']==seed and r['steps']==25) for seed in p['seeds']}
    print(json.dumps(dict(status=status,actual_binding=save('actual_outcome_v1.json',summary),errors=failures)));return 0 if not failures else 1
def worker(steps,seed):
    require(steps in (50,25) and seed in (144123,244123),'Exact worker case');label=str(steps)+'_'+str(seed);p=load('protocol_v1.json');check_sources(p);request=load(f'request_{label}.json')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and sys.argv==request['command'][6:],'Exact real direct worker identity and argv')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        # Parent supplies OS containment and continuous tree RSS/QPC supervision.
        # Worker uses this same absolute deadline between tensor/model operations.
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now)
        require(last<=tick<request['case_deadline_tick'],'Original Windows QPC worker deadline');last=tick
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=2<<30,'Actual whole-worker CUDA allocator cap')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    import ctypes as c
    nvml=c.WinDLL('C:/Windows/System32/nvml.dll');nvml.nvmlInit_v2.restype=c.c_int
    require(nvml.nvmlInit_v2()==0,'Actual NVML initialization')
    try:
        physical=c.c_void_p();nvml.nvmlDeviceGetHandleByUUID.argtypes=[c.c_char_p,c.POINTER(c.c_void_p)]
        require(nvml.nvmlDeviceGetHandleByUUID(UUID.encode('ascii'),c.byref(physical))==0,'Actual bound physical UUID')
        name=c.create_string_buffer(256);nvml.nvmlDeviceGetName.argtypes=[c.c_void_p,c.c_void_p,c.c_uint]
        require(nvml.nvmlDeviceGetName(physical,name,256)==0 and name.value.decode('utf8')==GPU_NAME,'Actual physical GPU name')
    finally:require(nvml.nvmlShutdown()==0,'Actual NVML shutdown')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as actual_torch
    torch=actual_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Current bound software/device')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(min(1.,(2<<30)/torch.cuda.get_device_properties(0).total_memory))
    source_rows={r['binding']['path']:r for r in p['sources']};executed=[]
    for package in ('models','datasets','utils'):
        require(package not in sys.modules,'Fresh inference package namespace');m=types.ModuleType(package);m.__path__=[];m.__package__=package;sys.modules[package]=m
    leaves={path[:-3].replace('/','.'):path for path in source_rows if path.startswith(('models/','datasets/','utils/')) and not path.endswith('/__init__.py') and path!='utils/rollout_process_supervisor.py'}
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(source_rows[path],budget);raw=(ROOT/path).read_bytes();module.__file__=str(ROOT/path)
            exec(compile(raw,module.__file__,'exec',dont_inherit=True),module.__dict__);verify(source_rows[path],budget);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils'):return None
            require(name in leaves and target is None,'Only bound inference leaves, no reload')
            return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    finder=Finder();sys.meta_path.insert(0,finder)
    model_module=importlib.import_module('models.transformer');flow_module=importlib.import_module('models.flow_matching')
    material={r['role']:r['binding']['path'] for r in p['materials']};config=json.loads((ROOT/material['config']).read_bytes());opt=types.SimpleNamespace(**config)
    opt.mode='test';opt.is_train=False;opt.device=torch.device('cuda:0');opt.resume=False;opt.reset_lr=False;opt.new_cache=False;opt.rebuild_motion_cache=False
    opt.fm_solver='rk4';opt.fm_sample_steps=steps;opt.fm_transition_blend=0;opt.fm_rotation_speed_limit_deg=0.;opt.fm_rotation_smoothing_strength=0.
    opt.visualize_unify_x0_step=0;opt.mean_pose_path=None;opt.batch_size=4
    model=model_module.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    from assets import probe_development_sampling_source_cost_v7 as hash_source
    state=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    require(hash_source.nested_tensor_hash(state['encoder'],torch,check=budget)==ENCODER,'Original full checkpoint encoder SHA')
    model.load_state_dict(state['encoder'],strict=True);del state;model.requires_grad_(False);model.eval();model.to(opt.device)
    before=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==ENCODER,'Full loaded encoder SHA')
    with np.load(ROOT/material['bank'],allow_pickle=False) as bank:
        arrays={key:bank[key].copy() for key in ('mel','hubert','speaker','aa_mean','aa_std')}
    for key,shape in (('mel',(4,16,34,128)),('hubert',(4,16,34,1024)),('speaker',(4,16,1)),('aa_mean',(141,)),('aa_std',(141,))):
        require(arrays[key].shape==shape and np.isfinite(arrays[key]).all(),'Exact bound open bank shape')
    require(np.array_equal(arrays['speaker'][:,0,0],np.arange(4,dtype=np.int32)),'Original four speaker identities')
    diffusion=flow_module.FlowMatching(opt);diffusion.set_axis_angle_stats(arrays['aa_mean'],arrays['aa_std'],141)
    calls=0
    def observed(module,args):
        nonlocal calls
        budget();require(calls<4*steps*16 and not module.training and not torch.is_grad_enabled(),'Authorized real readonly chain forward');calls+=1
    hook=model.register_forward_pre_hook(observed)
    import random
    windows=[];commits=[];intervals=[];prefix=None
    chain_start=clock.sample();qpc.require_domain(request['descriptor'],chain_start)
    for wi in range(16):
        budget();context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
        if wi:
            require(prefix is not None and prefix.shape==(4,20,192),'Own generated history only')
            context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True
        condition=dict(gt=context,outpainting_mask=mask)
        mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device)
        speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
        require(torch.equal(speaker,torch.arange(4,device=opt.device)),'Original same four speakers each window')
        kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
        random.seed(seed+wi);np.random.seed(seed+wi);torch.manual_seed(seed+wi);torch.cuda.manual_seed_all(seed+wi)
        rng_sha=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        torch.cuda.synchronize();start=clock.sample();qpc.require_domain(request['descriptor'],start);before_calls=calls
        with torch.no_grad():output=diffusion.sample_with_inpaint(model,(4,34,192),model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=opt.device)
        torch.cuda.synchronize();end=clock.sample();qpc.require_domain(request['descriptor'],end)
        require(calls-before_calls==4*steps and output.shape==(4,34,192) and output.dtype==torch.float32 and bool(torch.isfinite(output).all()),'Finite full window and actual NFE')
        generated=output.detach().cpu().numpy().copy()
        if wi:require(np.array_equal(generated[:,:20],prefix),'Exact hard own-history retention')
        if wi==0 and seed==144123:
            reference=np.load(ROOT/p['cold_window_replay']['reference_paths'][str(steps)],allow_pickle=False)
            require(np.array_equal(reference,generated),'Bitwise cold replay of completed E250 result')
        windows.append(generated);commits.append(generated[:,:30] if wi==0 else generated[:,20:30]);prefix=generated[:,10:30].copy()
        interval=dict(window_index=wi,seed=seed+wi,start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_field_calls=calls-before_calls,input_rng_sha256=rng_sha,gt_prefix=False,own_history=wi>0)
        intervals.append(interval)
        with (OUT/f'windows_{label}.jsonl').open('ab') as f:f.write((json.dumps(interval,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
        print(json.dumps(dict(window=wi+1,of=16,steps=steps,seed=seed,field_calls=calls)),flush=True)
    chain_end=clock.sample();qpc.require_domain(request['descriptor'],chain_end)
    require(calls==4*steps*16,'Complete 16-window chain actual calls')
    hook.remove();after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER,'Unchanged full parameter and buffer hash')
    require(all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()),'No parameter gradients or update')
    generated=np.stack(windows,axis=1);committed=np.concatenate(commits,axis=1);require(committed.shape==(4,180,192),'Exact committed physical chain');np.save(OUT/f'generated_{label}.npy',generated,allow_pickle=False);np.save(OUT/f'committed_{label}.npy',committed,allow_pickle=False)
    peaks=dict(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    raw_sample=sum(row['sampling_ticks'] for row in intervals);require(raw_sample>0 and chain_end['tick']<request['case_deadline_tick'],'Original bounded sampling endpoints')
    result=dict(status='PASS_COMPLETE_SELF_HISTORY_CHAIN',steps=steps,actual_field_calls=calls,seed=seed,completed_windows=16,pid=os.getpid(),native_birth_100ns=native_birth()[0],
        window_intervals=intervals,chain_start_sample=chain_start,chain_end_sample=chain_end,chain_wall_seconds=(chain_end['tick']-chain_start['tick'])/chain_end['frequency_hz'],sampling_ticks=raw_sample,sampling_seconds=raw_sample/chain_end['frequency_hz'],cold_replay_bitwise_verified=True if seed==144123 else None,
        source_modules_executed=executed,model_hash_before=before,model_hash_after=after,output_binding=snapshot(NS+f'/generated_{label}.npy')['binding'],
        committed_binding=snapshot(NS+f'/committed_{label}.npy')['binding'],output_shape=list(generated.shape),committed_shape=list(committed.shape),output_dtype=str(generated.dtype),finite_output=True,whole_worker_cuda_peaks=peaks,
        field_call_observer='actual model forward_pre_hook, no synthetic counter',optimizer_updates=0,parameter_gradients_present=False,
        quality='NOT_EVALUATED',scientific_completion=False,training_authorized=False,physical_gpu_uuid=UUID,physical_gpu_name=GPU_NAME,
        software=dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version()),timing_scope=p['timing_scope'])
    del output,model,diffusion,mel,hubert,kwargs,condition,arrays,windows,commits,prefix,context,mask;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{label}_result.json',result);print(json.dumps(dict(status=result['status'],steps=steps,field_calls=calls)));return 0
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==3 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2])))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',steps=[50,25],field_calls=9600,optimizer_updates=0,training_authorized=False)))
