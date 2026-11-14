"""Real pose-history x face-history 2x2 probe with fixed RK4/25.
Four fresh GPU processes; total400 real field calls; zero updates.
Original joint-history corners replay bitwise before mixed histories.
"""
from pathlib import Path
import ast,copy,hashlib,importlib,importlib.abc,importlib.util,json,os,stat,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/probe_e254_modality_history_v1.py'
NS='logs/e254_modality_history_20261013';OUT=ROOT/NS
PREVIOUS='logs/e253_cross_history_20261013/final_receipt_v1.json'
PREVIOUS_SHA='3ec25526f80d282bef22f350f8959555bbbdadc1d4a0a784a470d362744b4c5a'
BASE='C:/Users/yangz/AppData/Local/Programs/Python/Python39/python.exe'
UUID='GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54'
GPU_NAME='NVIDIA GeForce RTX 4070 SUPER'
ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED=144123
HELPERS=(SOURCE,'utils/rollout_process_supervisor.py','assets/development_sampling_owned_job_construction_v1.py',
 'assets/development_sampling_qpc_contract_v1.py','assets/development_sampling_owned_clock_v1.py',
 'assets/development_sampling_popen_close_v1.py','assets/development_sampling_native_reference_support_v5.py',
 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py',
 'assets/score_e254_modality_history_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')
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
    require(len(raw)<=2<<20 and export_bytes()+len(raw)+(1<<20)<=8<<20,'Fixed metadata and export caps')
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
    framework_free();require(not OUT.exists(),'Fresh once-only modality-history namespace')
    old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned complete E253 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_CROSS_HISTORY_GENERATION' and final['actual_field_calls']==600,'Original successful local intervention')
    baseline=json.loads((ROOT/'logs/e253_cross_history_20261013/preservation_v1.json').read_bytes())
    rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-local-cross-history.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Original preceding experiment artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/'logs/e253_cross_history_20261013/protocol_v1.json').read_bytes())
    design_path='logs/e253_cross_history_20261013/next_modality_history_design_v1.json';design=json.loads((ROOT/design_path).read_bytes())
    require(design['window_index']==7 and design['seed']==144130 and design['expected_field_calls']==400 and design['solver_steps']==25 and not design['execution_ready'],'Original proposed modality split')
    materials=oldp['materials'];inputs=oldp['history_inputs']
    for row in materials+list(inputs.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    corners={str(s):snapshot(design['corner_reference']['all'+str(s)]) for s in (50,25)}
    sources={r['binding']['path']:r for r in oldp['sources']}
    for path in HELPERS+('assets/prepare_e254_modality_history_v1.py','assets/analyze_e252_solomon_drift_v1.py'):sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20 and all(r['binding']['bytes']<=1<<20 for r in sources),'Original source caps')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    tree=ast.parse((ROOT/'models/transformer.py').read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UniDiffuser');node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_forward_impl')
    calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='encoder_exp']
    require(len(calls)==1 and isinstance(calls[0].args[0],ast.Name) and calls[0].args[0].id=='expression','Actual expression branch input in frozen source')
    cases=[dict(steps=25,seed=144130,pose_history_steps=x,face_history_steps=y) for x,y in ((50,50),(25,25),(50,25),(25,50))]
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    protocol=dict(schema='E254_MODALITY_HISTORY_2X2_LOCAL_PROBE_V1',sources=sources,materials=materials,history_inputs=inputs,corner_inputs=corners,previous=old['binding'],selection_binding=snapshot(design_path)['binding'],cases=cases,
        expected_calls=[100,100,100,100],total_field_calls=400,solver_steps=25,seed=144130,window_index=7,batch_size=4,shape=[4,34,192],history_slice=[0,20],pose_channels=[0,141],face_channels=[141,192],commit_slice=[20,30],physical_GT_slice=[90,100],
        clips=oldp['clips'],selected_clip_index=2,selection_reason=oldp['selection_reason'],reference_rng_sha256=oldp['reference_rng_sha256'],fresh_process_each=True,warmup_calls=0,gt_prefix=False,postprocessing=False,
        corner_bitwise_required=True,mixed_launch_requires_both_corners=True,source_readout=dict(path='models/transformer.py',class_name='UniDiffuser',method='_forward_impl',line_start=node.lineno,line_end=node.end_lineno,expression_branch_receives_expression=True,predicted_expression_conditions_gesture=True),
        expected_face_unknown_output_invariant_to_pose_history=True,face_invariance_scope=[20,34],expectation_role='source consistency check; not a quality or scientific admission margin',
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',owner_seconds=180,worker_seconds=60,watchdog_seconds=75,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,
        CPU_wall_seconds=30,CPU_host_rss_bytes=2<<30,training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,quality='PENDING_LOCAL_MODALITY_HISTORY_SCORE',independent_review=False,full_gradient_scientific_completions='0/2',formal_margin='NOT_SET',training_admission='NO_GO',
        timing_scope=oldp['timing_scope'],interpretation_contract='single selected local window; synthetic mixed histories are response diagnostics, not a deployable inference recipe or whole-chain/generalization result')
    print(json.dumps(dict(status='PREPARED_REAL_MODALITY_HISTORY_2X2',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows),field_call_cap=400)))
def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    expected=[dict(steps=25,seed=144130,pose_history_steps=x,face_history_steps=y) for x,y in ((50,50),(25,25),(50,25),(25,50))]
    require(protocol['cases']==expected and protocol['expected_calls']==[100]*4 and protocol['total_field_calls']==400 and protocol['window_index']==7 and protocol['pose_channels']==[0,141] and protocol['face_channels']==[141,192],'Exact frozen modality-history factorial')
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
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=180)
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
    results=[];failures=[];job=None;active=None;started=time.monotonic();last_tick=first['tick'];peak=0;cleanup=None;construction_error=None
    def budget():
        nonlocal last_tick,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now);require(last_tick<=tick<descriptor['owner_deadline_tick'],'Original live parent QPC deadline');last_tick=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if job is not None:
            members=job.members();require(len(members)<=3,'Bounded owned process count');rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss);require(rss<=4<<30,'Owned tree RSS cap')
        require(export_bytes()+(1<<20)<=8<<20,'Original export reserve')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as error:construction_error=error;raise
        for case in p['cases']:
            steps,seed,pose_history,face_history=case['steps'],case['seed'],case['pose_history_steps'],case['face_history_steps'];label=str(pose_history)+'_'+str(face_history)
            if pose_history!=face_history:require(len(results)>=2 and all(r['corner_bitwise_verified'] for r in results[:2]),'Both original full-history corners before mixed generation')
            budget();case_start=clock.sample();nonce=uuid.uuid4().hex
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command=[str(Path(BASE)),'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',str(steps),str(seed),str(pose_history),str(face_history)]
            with (OUT/f'worker_{label}_stdout.txt').open('xb') as stdout,(OUT/f'worker_{label}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{label}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),owner_native_birth_100ns=birth,
                    descriptor=descriptor,case_start_sample=case_start,case_deadline_tick=min(descriptor['owner_deadline_tick'],case_start['tick']+60*case_start['frequency_hz']),
                    nonce=nonce,steps=steps,seed=seed,pose_history_steps=pose_history,face_history_steps=face_history,command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<case_start['tick']+75*now['frequency_hz'],'Original per-worker watchdog deadline');time.sleep(.1)
                require(active.returncode==0,'Actual cost worker returned successfully')
                deadline=time.monotonic()+2;signal=support.wait_original_process_signal(active,deadline)
                close=closer.close_original_popen_handle(active);active=None
                result=load(f'worker_{label}_result.json');require(result['status']=='PASS_MODALITY_HISTORY_CELL' and result['actual_field_calls']==4*steps and result['steps']==steps and result['seed']==seed and result['pose_history_steps']==pose_history and result['face_history_steps']==face_history,'Exact completed real field calls')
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
    status='PASS_MODALITY_HISTORY_GENERATION' if not failures and len(results)==4 else 'FAIL_MODALITY_HISTORY_GENERATION'
    summary=dict(status=status,results=results,errors=failures,owner_descriptor=descriptor,parent_pid=os.getpid(),
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_rss_bytes=peak,owned_cleanup=cleanup,
        field_calls=sum(r['actual_field_calls'] for r in results),optimizer_updates=0,training_authorized=False,
        scientific_completion=False,quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO',independent_review=False)
    if status.startswith('PASS'):require(summary['field_calls']==400,'Exact complete four-cell actual NFE')
    print(json.dumps(dict(status=status,actual_binding=save('actual_outcome_v1.json',summary),errors=failures)));return 0 if not failures else 1
def worker(steps,seed,pose_history,face_history):
    require(steps==25 and seed==144130 and pose_history in (50,25) and face_history in (50,25),'Exact worker case');label=str(pose_history)+'_'+str(face_history);p=load('protocol_v1.json');check_sources(p);request=load(f'request_{label}.json')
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
    for row in list(p['history_inputs'].values())+list(p['corner_inputs'].values()):verify(row,budget)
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
    wi=p['window_index'];prefix=np.load(ROOT/p['history_inputs'][str(pose_history)]['binding']['path'],allow_pickle=False)[:,wi,:20].copy()
    face_source=np.load(ROOT/p['history_inputs'][str(face_history)]['binding']['path'],allow_pickle=False)[:,wi,:20,141:].copy();prefix[:,:,141:]=face_source
    require(prefix.shape==(4,20,192) and prefix.dtype==np.float32 and np.isfinite(prefix).all(),'Original saved generated history')
    context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
    context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True;condition=dict(gt=context,outpainting_mask=mask)
    mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device)
    speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
    require(torch.equal(speaker,torch.arange(4,device=opt.device)),'Same four bank speakers')
    kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
    calls=0
    def observed(module,args):
        nonlocal calls
        budget();require(calls<4*steps and not module.training and not torch.is_grad_enabled(),'Exact real readonly single-window field cap');calls+=1
    hook=model.register_forward_pre_hook(observed)
    import random
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    rng_sha=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest();require(rng_sha==p['reference_rng_sha256'],'Actual identical previous window RNG')
    torch.cuda.synchronize();start=clock.sample();qpc.require_domain(request['descriptor'],start)
    with torch.no_grad():output=diffusion.sample_with_inpaint(model,(4,34,192),model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=opt.device)
    torch.cuda.synchronize();end=clock.sample();qpc.require_domain(request['descriptor'],end);hook.remove()
    require(calls==4*steps and output.shape==(4,34,192) and output.dtype==torch.float32 and bool(torch.isfinite(output).all()),'Exact single finite window and NFE')
    generated=output.detach().cpu().numpy().copy();require(np.array_equal(generated[:,:20],prefix),'Hard original history retention')
    np.save(OUT/f'generated_{label}.npy',generated,allow_pickle=False)
    reference=np.load(ROOT/p['corner_inputs'][str(pose_history)]['binding']['path'],allow_pickle=False)
    bitwise=np.array_equal(generated,reference)
    observation=dict(steps=steps,pose_history_steps=pose_history,face_history_steps=face_history,seed=seed,actual_field_calls=calls,input_rng_sha256=rng_sha,original_corner_array_equal=bool(bitwise) if pose_history==face_history else None,reference_max_abs_difference=float(np.max(np.abs(generated-reference))),output_binding=snapshot(NS+f'/generated_{label}.npy')['binding'])
    save(f'cell_observation_{label}.json',observation)
    if pose_history==face_history:require(bitwise,'Exact saved E253 full-history corner before mixed interpretation')
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER,'Full unchanged parameter/buffer SHA')
    require(all(not v.requires_grad and v.grad is None for v in model.parameters()),'No gradients or updates')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    for row in list(p['history_inputs'].values())+list(p['corner_inputs'].values()):verify(row,budget)
    require(start['tick']<end['tick']<request['case_deadline_tick'],'Original bounded sampling interval')
    result=dict(status='PASS_MODALITY_HISTORY_CELL',steps=steps,pose_history_steps=pose_history,face_history_steps=face_history,seed=seed,window_index=wi,actual_field_calls=calls,pid=os.getpid(),native_birth_100ns=native_birth()[0],
        start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],input_rng_sha256=rng_sha,history_prefix_sha256=hashlib.sha256(prefix.tobytes()).hexdigest(),corner_bitwise_verified=bool(bitwise) if pose_history==face_history else None,
        model_hash_before=before,model_hash_after=after,output_binding=observation['output_binding'],output_shape=list(generated.shape),output_dtype=str(generated.dtype),finite_output=True,source_modules_executed=executed,
        whole_worker_cuda_peaks=dict(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_reserved_bytes=torch.cuda.max_memory_reserved()),field_call_observer='actual real model forward_pre_hook',optimizer_updates=0,parameter_gradients_present=False,training_authorized=False,quality='NOT_EVALUATED',scientific_completion=False,
        physical_gpu_uuid=UUID,physical_gpu_name=GPU_NAME,software=dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version()),timing_scope=p['timing_scope'])
    del output,model,diffusion,mel,hubert,kwargs,condition,arrays,prefix,context,mask;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{label}_result.json',result);print(json.dumps(dict(status=result['status'],steps=steps,pose_history_steps=pose_history,face_history_steps=face_history,field_calls=calls)));return 0
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==5 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2]),int(args[3]),int(args[4])))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',steps=[50,25],field_calls=400,optimizer_updates=0,training_authorized=False)))
