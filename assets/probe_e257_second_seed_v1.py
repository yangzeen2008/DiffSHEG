"""Real fresh-process original50 and expression50/gesture25 own-history pair."""
from pathlib import Path
import ast,copy,hashlib,importlib,importlib.abc,importlib.util,json,os,stat,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/probe_e257_second_seed_v1.py'
NS='logs/e257_second_seed_20261013';OUT=ROOT/NS
PREVIOUS='logs/e256_own_history_branch_20261013/final_receipt_v1.json'
PREVIOUS_SHA='cde16b25f92ac7d968d39249a241dfd0c9386c13805bc87593d29ac77499c8e4'
BASE='C:/Users/yangz/AppData/Local/Programs/Python/Python39/python.exe'
UUID='GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54'
GPU_NAME='NVIDIA GeForce RTX 4070 SUPER'
ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED=244123
HELPERS=(SOURCE,'utils/rollout_process_supervisor.py','assets/development_sampling_owned_job_construction_v1.py',
 'assets/development_sampling_qpc_contract_v1.py','assets/development_sampling_owned_clock_v1.py',
 'assets/development_sampling_popen_close_v1.py','assets/development_sampling_native_reference_support_v5.py',
 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py',
 'assets/directed_branch_rk4_prototype_v1.py','assets/prepare_e257_second_seed_v1.py','assets/score_e257_second_seed_v1.py','assets/score_e251_self_history_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')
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
    framework_free();require(not OUT.exists(),'Fresh reversed second-seed namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned complete E256 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and final['complete_own_history_expression_bitwise_preserved'],'Existing functional admission of unchanged candidate')
    baseline=json.loads((ROOT/'logs/e256_own_history_branch_20261013/preservation_v1.json').read_bytes());rows={row['binding']['path']:row for row in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-branch-own-history-cost-quality.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Original prior evidence');rows[b['path']]=row
    for row in rows.values():verify(row)
    prior=json.loads((ROOT/'logs/e256_own_history_branch_20261013/protocol_v1.json').read_bytes());design=json.loads((ROOT/'logs/e256_own_history_branch_20261013/next_second_seed_design_v1.json').read_bytes())
    require(design['seed']==244123 and design['order']==['candidate','reference'] and not design['candidate_implementation_changed'],'Original second-seed reverse-order design')
    materials=prior['materials'];histories=dict(prior['history_inputs']);histories['50']=snapshot(design['reference_path'])
    e251=json.loads((ROOT/'logs/e251_self_history_quality_20261013/actual_outcome_v1.json').read_bytes());binding=next(x['output_binding'] for x in e251['results'] if x['seed']==244123 and x['steps']==50);require(histories['50']['binding']==binding,'Original second-seed full50 output')
    for row in materials+list(histories.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    sources={row['binding']['path']:row for row in prior['sources']}
    for path in HELPERS:sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)];require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Original source cap')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    old_tree=ast.parse((ROOT/'assets/probe_e256_own_history_branch_v1.py').read_bytes());new_tree=ast.parse((ROOT/SOURCE).read_bytes())
    node=lambda t:next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    require(ast.dump(node(old_tree),include_attributes=False)==ast.dump(node(new_tree),include_attributes=False),'Actual generation worker implementation unchanged')
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=copy.deepcopy(prior);p.update(schema='E257_REVERSED_SECOND_SEED_OWN_HISTORY_BRANCH_V1',sources=sources,materials=materials,history_inputs=histories,previous=old['binding'],order=['candidate','reference'],seed=244123,second_seed_reversed_order=True,parent_case_endpoints=True,
        candidate_code_changed=False,worker_AST_identical=True,bootstrap_admission=old['binding'],bootstrap_reason='E256 complete original replay and candidate exact expression already verified; fresh baseline may follow candidate')
    print(json.dumps(dict(status='PREPARED_REVERSED_SECOND_SEED',binding=save('protocol_v1.json',p),protected_files=len(rows))))
def check_sources(p):
    for row in p['sources']:verify(row)
    require(p['order']==['candidate','reference'] and p['seed']==244123 and p['windows']==16 and p['worker_AST_identical'] and not p['candidate_code_changed'] and p['cases']['reference']['expected_counts']==dict(joint=3200,audio=3200,expression=3200,gesture=3200) and p['cases']['candidate']['expected_counts']==dict(joint=0,audio=3216,expression=3216,gesture=1600),'Frozen unchanged second-seed reversed pair')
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
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=p['owner_seconds'])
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
        for variant in p['order']:
            label=variant;profile=p['cases'][variant]
            require(p['bootstrap_admission']['sha256']==PREVIOUS_SHA,'Prior functional admission before reversed-order sampling')
            budget();case_start=clock.sample();nonce=uuid.uuid4().hex
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command=[str(Path(BASE)),'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',variant]
            with (OUT/f'worker_{label}_stdout.txt').open('xb') as stdout,(OUT/f'worker_{label}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{label}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),owner_native_birth_100ns=birth,
                    descriptor=descriptor,case_start_sample=case_start,case_deadline_tick=min(descriptor['owner_deadline_tick'],case_start['tick']+profile['worker_seconds']*case_start['frequency_hz']),
                    nonce=nonce,variant=variant,command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<case_start['tick']+profile['watchdog_seconds']*now['frequency_hz'],'Original per-worker watchdog deadline');time.sleep(.1)
                require(active.returncode==0,'Actual cost worker returned successfully')
                deadline=time.monotonic()+2;signal=support.wait_original_process_signal(active,deadline)
                close=closer.close_original_popen_handle(active);active=None
                result=load(f'worker_{label}_result.json');require(result['status']=='PASS_OWN_HISTORY_BRANCH_CHAIN' and result['variant']==variant and result['actual_counts']==profile['expected_counts'],'Complete real profile and actual head counts')
                case_end=clock.sample();qpc.require_domain(descriptor,case_end)
                result['parent_case_start_sample']=case_start;result['parent_case_end_sample']=case_end;result['parent_case_ticks']=case_end['tick']-case_start['tick'];result['parent_case_seconds']=result['parent_case_ticks']/descriptor['frequency_hz'];result['parent_case_scope']='before Popen through original process signal and checked physical handle close; excludes result read/next-case work and final shared Job close'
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
    status='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' if not failures and len(results)==2 else 'FAIL_STANDALONE_OWN_HISTORY_BRANCH_PAIR'
    summary=dict(status=status,results=results,errors=failures,owner_descriptor=descriptor,parent_pid=os.getpid(),
        outer_elapsed_seconds=time.monotonic()-started,peak_tree_rss_bytes=peak,owned_cleanup=cleanup,
        actual_counts={key:sum(row['actual_counts'][key] for row in results) for key in ('joint','audio','expression','gesture')},optimizer_updates=0,training_authorized=False,
        scientific_completion=False,quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status=status,actual_binding=save('actual_outcome_v1.json',summary),errors=failures)));return 0 if not failures else 1
def worker(variant):
    require(variant in ('reference','candidate'),'Exact real chain');mode='gpu';label=variant;p=load('protocol_v1.json');check_sources(p);profile=p['cases'][variant];request=load(f'request_{label}.json');steps=50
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
    import random
    old=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)
    counts=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[]
    def observer(name):
        def pre(module,args):
            budget();require(not module.training and not torch.is_grad_enabled() and counts[name]<profile['expected_counts'][name],'Actual readonly branch call cap');counts[name]+=1
        return pre
    for name,module in (('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)):hooks.append(module.register_forward_pre_hook(observer(name)))
    def cache_storage(tape):
        storages={}
        def walk(x):
            if isinstance(x,torch.Tensor):
                s=x.untyped_storage();storages[(str(x.device),s.data_ptr())]=s.nbytes()
            elif isinstance(x,dict):
                for v in x.values():walk(v)
            elif isinstance(x,(list,tuple)):
                for v in x:walk(v)
        walk(tape);return sum(storages.values()),len(storages)
    windows=[];commits=[];intervals=[];prefix=None;cache_peak=0;saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);chain_start=clock.sample()
    for wi in range(16):
        budget();context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
        if wi:context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True
        condition=dict(gt=context,outpainting_mask=mask)
        mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device);speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
        kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
        random.seed(p['seed']+wi);np.random.seed(p['seed']+wi);torch.manual_seed(p['seed']+wi);torch.cuda.manual_seed_all(p['seed']+wi)
        rng=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest();prior=dict(counts);torch.cuda.synchronize();start=clock.sample();cache_bytes=0;cache_storages=0;coarse=None
        with torch.no_grad():
            if variant=='reference':output=diffusion.sample_with_inpaint(model,(4,34,192),kwargs,condition,progress=False,device=opt.device)
            else:
                initial=torch.randn(4,34,192,device=opt.device);noise=torch.randn_like(context)
                tape=prototype.expression_tape(model,diffusion,torch,initial,noise,condition,kwargs,50,50);cache_bytes,cache_storages=cache_storage(tape);cache_peak=max(cache_peak,cache_bytes)
                output,coarse=prototype.gesture_from_tape(diffusion,torch,tape,2);del tape,initial,noise
        torch.cuda.synchronize();end=clock.sample();released_allocated=torch.cuda.memory_allocated()
        generated=output.cpu().numpy().copy();require(generated.shape==(4,34,192) and generated.dtype==np.float32 and np.isfinite(generated).all(),'Exact finite window')
        if wi:require(np.array_equal(generated[:,:20],prefix),'Exact own previous history')
        if variant=='reference':require(np.array_equal(generated,old[:,wi]),'Original E251 full window bitwise replay')
        else:require(np.array_equal(generated[:,:,141:],old[:,wi,:,141:]),'Own-history expression equals original50 at every window')
        require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Shared mode flags restored each window')
        delta={key:counts[key]-prior[key] for key in counts};expected={key:val//16 for key,val in profile['expected_counts'].items()};require(delta==expected,'Actual per-window branch counts')
        row=dict(window_index=wi,seed=p['seed']+wi,start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_counts=delta,input_rng_sha256=rng,own_history=wi>0,GT_prefix=False,cache_referenced_unique_storage_bytes=cache_bytes,cache_storage_count=cache_storages,cuda_allocated_after_cache_release=released_allocated,coarse_timing=coarse)
        intervals.append(row);windows.append(generated);commits.append(generated[:,:30] if wi==0 else generated[:,20:30]);prefix=generated[:,10:30].copy()
        with (OUT/f'windows_{variant}.jsonl').open('ab') as f:f.write((json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
        del output;print(json.dumps(dict(variant=variant,window=wi+1,of=16,actual_counts=counts)),flush=True)
    chain_end=clock.sample();require(counts==profile['expected_counts'],'Complete actual chain branch counts')
    for hook in hooks:hook.remove()
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER and all(not v.requires_grad and v.grad is None for v in model.parameters()),'No parameter/buffer or gradient change')
    generated=np.stack(windows,axis=1);committed=np.concatenate(commits,axis=1);require(committed.shape==(4,180,192),'Exact180 physical commit')
    np.save(OUT/f'generated_{variant}.npy',generated,allow_pickle=False);np.save(OUT/f'committed_{variant}.npy',committed,allow_pickle=False)
    result=dict(status='PASS_OWN_HISTORY_BRANCH_CHAIN',variant=variant,seed=p['seed'],pid=os.getpid(),native_birth_100ns=native_birth()[0],actual_counts=counts,completed_windows=16,original_full_chain_bitwise_replayed=variant=='reference',expression_all_windows_bitwise_preserved=True,
        output_binding=snapshot(NS+f'/generated_{variant}.npy')['binding'],committed_binding=snapshot(NS+f'/committed_{variant}.npy')['binding'],window_intervals=intervals,chain_start_sample=chain_start,chain_end_sample=chain_end,
        sampling_ticks=sum(x['sampling_ticks'] for x in intervals),sampling_seconds=sum(x['sampling_ticks'] for x in intervals)/chain_end['frequency_hz'],chain_wall_seconds=(chain_end['tick']-chain_start['tick'])/chain_end['frequency_hz'],cache_referenced_storage_peak_bytes=cache_peak,
        whole_worker_cuda_peaks=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()),model_hash_before=before,model_hash_after=after,optimizer_updates=0,parameter_gradients_present=False,mode_flags_restored=True,source_modules_executed=executed,timing_scope=p['timing_scope'])
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    del model,diffusion,windows,commits,prefix,context,mask,kwargs,mel,hubert;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{variant}_result.json',result);print(json.dumps(dict(status=result['status'],variant=variant,actual_counts=counts)));return 0
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',training_authorized=False,optimizer_updates=0)))
