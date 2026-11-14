"""Real E9 CPU-stage and guarded GPU full-grid branch replay. No training."""
from pathlib import Path
import ast,copy,hashlib,importlib,importlib.abc,importlib.util,json,os,stat,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/probe_e255_branch_prototype_v1.py'
NS='logs/e255_branch_prototype_20261013';OUT=ROOT/NS
PREVIOUS='logs/e254_modality_history_20261013/final_receipt_v1.json'
PREVIOUS_SHA='7e917af26bfe58eb1ff0580fb20918ae57cfc9f31d02f5fdeb595f351bbdd467'
BASE='C:/Users/yangz/AppData/Local/Programs/Python/Python39/python.exe'
UUID='GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54'
GPU_NAME='NVIDIA GeForce RTX 4070 SUPER'
ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED=144123
HELPERS=(SOURCE,'utils/rollout_process_supervisor.py','assets/development_sampling_owned_job_construction_v1.py',
 'assets/development_sampling_qpc_contract_v1.py','assets/development_sampling_owned_clock_v1.py',
 'assets/development_sampling_popen_close_v1.py','assets/development_sampling_native_reference_support_v5.py',
 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py',
 'assets/directed_branch_rk4_prototype_v1.py','assets/prepare_e255_branch_prototype_v1.py','assets/score_e255_branch_prototype_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')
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
    framework_free();require(not OUT.exists(),'Fresh additive branch prototype namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned E254 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_MODALITY_HISTORY_GENERATION','Real directed response predecessor')
    baseline=json.loads((ROOT/'logs/e254_modality_history_20261013/preservation_v1.json').read_bytes());rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-modal-history-direction.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Previous original artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/'logs/e254_modality_history_20261013/protocol_v1.json').read_bytes());materials=oldp['materials'];histories=oldp['history_inputs']
    for row in materials+list(histories.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    sources={r['binding']['path']:r for r in oldp['sources']}
    for path in HELPERS:sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20,'Original source cap')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=dict(schema='E255_REAL_SOURCE_BRANCH_RK4_PROTOTYPE_V1',sources=sources,materials=materials,history_inputs=histories,previous=old['binding'],profiles=dict(
        cpu=dict(device='cpu',batch_size=1,clip_indices=[2],grid_steps=50,fine_steps=2,gesture_steps=1,expected_counts=dict(joint=8,audio=17,expression=17,gesture=20),owner_seconds=120,worker_seconds=90,watchdog_seconds=100),
        gpu=dict(device='cuda:0',batch_size=4,clip_indices=[0,1,2,3],grid_steps=50,fine_steps=50,gesture_steps=25,expected_counts=dict(joint=200,audio=401,expression=401,gesture=500),owner_seconds=180,worker_seconds=60,watchdog_seconds=75)),
        window_index=7,seed=144130,shape_tail=[34,192],history_source_steps=50,history_slice=[0,20],commit_slice=[20,30],GT_slice=[90,100],clips=oldp['clips'],selected_clip_index=2,
        cpu_partial_trajectory_only=True,gpu_requires_completed_cpu_bitwise_stage_replay=True,gpu_original_window_bitwise_required=True,gpu_full_equal_grid_bitwise_required=True,candidate_expression_equals_original_50_bitwise_required=True,
        prototype='expression RK4 stage tape + gesture same-grid replay or two-to-one node-driven coarse RK4',coarse_midpoints='snap to intervening float32 fine node; report maximum deviation from arithmetic coarse midpoint',endpoint_extra_expression_evaluations=1,
        standalone_candidate_head_counts=dict(audio=201,expression=201,gesture=100,joint=0),counts_role='actual branch invocations, not joint NFE or measured speedup',shared_tape_in_this_audit=True,no_unbiased_cost_claim=True,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',warmup_calls=0,postprocessing=False,gt_prefix=False,training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,
        host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,cleanup_seconds=2,CPU_score_seconds=30,CPU_score_rss_bytes=2<<30,independent_review=False,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    print(json.dumps(dict(status='PREPARED_REAL_BRANCH_PROTOTYPE',binding=save('protocol_v1.json',p),protected_files=len(rows))))
def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['profiles']['cpu']['expected_counts']==dict(joint=8,audio=17,expression=17,gesture=20) and protocol['profiles']['gpu']['expected_counts']==dict(joint=200,audio=401,expression=401,gesture=500) and protocol['profiles']['gpu']['fine_steps']==50 and protocol['profiles']['gpu']['gesture_steps']==25,'Exact prototype profiles')
def native_birth():
    import ctypes as c
    from ctypes import wintypes as w
    k=c.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=w.HANDLE
    k.GetProcessTimes.argtypes=[w.HANDLE]+[c.POINTER(w.FILETIME)]*4
    values=[w.FILETIME() for _ in range(4)];require(k.GetProcessTimes(k.GetCurrentProcess(),*[c.byref(v) for v in values]),'Original current process birth')
    birth=values[0].dwLowDateTime+(values[0].dwHighDateTime<<32)
    return birth,float(birth/10**7-11644473600)
def run(mode):
    import subprocess
    framework_free();p=load('protocol_v1.json');check_sources(p);profile=p['profiles'][mode]
    if mode=='gpu':require(load('actual_cpu_v1.json')['status']=='PASS_BRANCH_PROTOTYPE_CPU','CPU real stage replay before GPU')
    require(not (OUT/f'run_consumed_{mode}_v1.json').exists(),'One parent execution, no retry')
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_seconds=native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=profile['owner_seconds'])
    save(f'run_consumed_{mode}_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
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
        for case in [mode]:
            label=mode
            budget();case_start=clock.sample();nonce=uuid.uuid4().hex
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID if mode=='gpu' else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command=[str(Path(BASE)),'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',mode]
            with (OUT/f'worker_{label}_stdout.txt').open('xb') as stdout,(OUT/f'worker_{label}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{label}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),owner_native_birth_100ns=birth,
                    descriptor=descriptor,case_start_sample=case_start,case_deadline_tick=min(descriptor['owner_deadline_tick'],case_start['tick']+profile['worker_seconds']*case_start['frequency_hz']),
                    nonce=nonce,mode=mode,command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<case_start['tick']+profile['watchdog_seconds']*now['frequency_hz'],'Original per-worker watchdog deadline');time.sleep(.1)
                require(active.returncode==0,'Actual cost worker returned successfully')
                deadline=time.monotonic()+2;signal=support.wait_original_process_signal(active,deadline)
                close=closer.close_original_popen_handle(active);active=None
                result=load(f'worker_{label}_result.json');require(result['status']=='PASS_BRANCH_PROTOTYPE_'+mode.upper() and result['actual_counts']==profile['expected_counts'],'Complete real profile and actual head counts')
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
    status='PASS_BRANCH_PROTOTYPE_'+mode.upper() if not failures and len(results)==1 else 'FAIL_BRANCH_PROTOTYPE_'+mode.upper()
    summary=dict(status=status,results=results,errors=failures,owner_descriptor=descriptor,parent_pid=os.getpid(),
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_rss_bytes=peak,owned_cleanup=cleanup,
        actual_counts=results[0]['actual_counts'] if results else None,optimizer_updates=0,training_authorized=False,
        scientific_completion=False,quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status=status,actual_binding=save(f'actual_{mode}_v1.json',summary),errors=failures)));return 0 if not failures else 1
def worker(mode):
    require(mode in ('cpu','gpu'),'Exact real profile');label=mode;p=load('protocol_v1.json');check_sources(p);profile=p['profiles'][mode];request=load(f'request_{label}.json');steps=50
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
    for row in list(p['history_inputs'].values()):verify(row,budget)
    if mode=='gpu':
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
    require(str(torch.__version__)=='2.1.0+cu121','Bound actual Torch version')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if mode=='gpu':
        require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Bound actual GPU')
        torch.cuda.set_per_process_memory_fraction(min(1.,(2<<30)/torch.cuda.get_device_properties(0).total_memory))
    else:require(not torch.cuda.is_initialized(),'CPU prototype has no CUDA context')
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
    opt.mode='test';opt.is_train=False;opt.device=torch.device(profile['device']);opt.resume=False;opt.reset_lr=False;opt.new_cache=False;opt.rebuild_motion_cache=False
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
    from assets import directed_branch_rk4_prototype_v1 as prototype
    wi=p['window_index'];indices=profile['clip_indices'];batch=profile['batch_size'];shape=(batch,34,192);seed=p['seed']
    prefix=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)[indices,wi,:20].copy()
    context=torch.zeros(shape,device=opt.device);mask=torch.zeros(shape,dtype=torch.bool,device=opt.device);context[:,:20]=torch.from_numpy(prefix).to(opt.device);mask[:,:20]=True;condition=dict(gt=context,outpainting_mask=mask)
    mel=torch.from_numpy(arrays['mel'][indices,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][indices,wi].copy()).to(opt.device);speaker=torch.from_numpy(arrays['speaker'][indices,wi].copy()).to(opt.device).long().reshape(-1)
    kwargs=dict(audio_emb=mel,length=torch.full((batch,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
    counts=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[]
    def observer(name):
        def pre(module,args):
            budget();require(not module.training and not torch.is_grad_enabled() and counts[name]<profile['expected_counts'][name],'Original real module call cap');counts[name]+=1
        return pre
    for name,module in (('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)):hooks.append(module.register_forward_pre_hook(observer(name)))
    def seed_rng():
        torch.manual_seed(seed)
        if mode=='gpu':torch.cuda.manual_seed_all(seed)
    def sync():
        if mode=='gpu':torch.cuda.synchronize()
    saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);seed_rng();sync();start=clock.sample()
    with torch.no_grad():
        reference=prototype.reference_sampler(diffusion,torch,profile['fine_steps'])(model,shape,kwargs,condition,progress=False,device=opt.device)
        if mode=='gpu':
            original=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)[:,wi]
            require(np.array_equal(reference.cpu().numpy(),original),'Original E251 entire 50-step window replay')
        seed_rng();initial=torch.randn(*shape,device=opt.device);noise=torch.randn_like(context)
        tape=prototype.expression_tape(model,diffusion,torch,initial,noise,condition,kwargs,profile['fine_steps'],50)
        equal,eq_timing=prototype.gesture_from_tape(diffusion,torch,tape,1)
        require(torch.equal(reference,equal),'Bitwise actual-source equal-grid replay')
        candidate,coarse_timing=prototype.gesture_from_tape(diffusion,torch,tape,2)
        require(torch.equal(reference[...,141:],candidate[...,141:]) and torch.equal(candidate[:,:20],context[:,:20]),'Original expression and exact known history preserved')
    sync();end=clock.sample();require(counts==profile['expected_counts'],'Exact actual module counts')
    for hook in hooks:hook.remove()
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER and all(not v.requires_grad and v.grad is None for v in model.parameters()),'Original weights/buffers and zero gradients')
    require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Original shared mode flags restored')
    bindings={}
    for key,value in (('reference',reference),('equal',equal),('candidate',candidate)):
        require(value.shape==shape and bool(torch.isfinite(value).all()),'Finite exact-shaped real outputs');np.save(OUT/f'{key}_{mode}.npy',value.cpu().numpy(),allow_pickle=False);bindings[key]=snapshot(NS+f'/{key}_{mode}.npy')['binding']
    require(mode=='gpu' or not torch.cuda.is_initialized(),'CPU remains free of CUDA context')
    result=dict(status='PASS_BRANCH_PROTOTYPE_'+mode.upper(),mode=mode,pid=os.getpid(),native_birth_100ns=native_birth()[0],actual_counts=counts,bindings=bindings,full_all50_equivalence=mode=='gpu',partial_cpu_step_count=profile['fine_steps'] if mode=='cpu' else None,
        bitwise_equal_grid=True,bitwise_original_expression_in_candidate=True,start_sample=start,end_sample=end,execution_ticks=end['tick']-start['tick'],execution_seconds=(end['tick']-start['tick'])/end['frequency_hz'],coarse_timing=coarse_timing,equal_timing=eq_timing,
        cached_expression_stages=4*profile['fine_steps'],cached_nodes=profile['fine_steps']+1,standalone_candidate_head_counts=p['standalone_candidate_head_counts'] if mode=='gpu' else dict(audio=9,expression=9,gesture=4,joint=0),standalone_candidate_cost_measured=False,
        model_hash_before=before,model_hash_after=after,optimizer_updates=0,parameter_gradients_present=False,mode_flags_restored=True,source_modules_executed=executed,CUDA_context_initialized=torch.cuda.is_initialized(),
        whole_worker_cuda_peaks=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()) if mode=='gpu' else None)
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    del reference,equal,candidate,tape,model,diffusion,context,mask,initial,noise;import gc;gc.collect()
    if mode=='gpu':torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{mode}_result.json',result);print(json.dumps(dict(status=result['status'],actual_counts=counts)));return 0
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif len(args)==2 and args[0]=='--run' and args[1] in ('cpu','gpu'):raise SystemExit(run(args[1]))
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',training_authorized=False,optimizer_updates=0)))
