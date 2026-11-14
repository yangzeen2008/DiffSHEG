"""One-shot zero-update original-nine diagnostic. Only authorized LAN execution."""
import ast, contextlib, copy, datetime, hashlib, importlib, importlib.abc, importlib.util
import json, os, random, socket, sys, time, traceback, types, uuid, zipfile
from pathlib import Path
ROOT=Path('F:/study/DiffSHEG')
WORK=ROOT/'.lan-runtime/missing_chain_diagnostic_v1'
OUT=ROOT/'logs/c010_missing_chain_diagnostic_real_LAN_20261109_once_v1'
BASE=ROOT/'.lan-runtime/python3913/python.exe'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
from assets import probe_e250_cold_sampling_cost_v2 as C
require=C.require
def load(p): return json.loads(Path(p).read_text('utf-8'))
def save(name,value):
    b=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
    require(len(b)<=1<<20,'single JSON1MiB')
    require(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())+len(b)<=32<<20,'output32MiB')
    with (OUT/name).open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
def verify(b,check=lambda:None):
    p=Path(b['path']);h=hashlib.sha256();n=0;s=p.stat()
    with p.open('rb') as f:
        while True:
            check();raw=f.read(1<<20)
            if not raw:break
            h.update(raw);n+=len(raw)
    require(n==b['bytes'] and h.hexdigest()==b['sha256'],'SHA '+str(p))
    require((s.st_size,s.st_mtime_ns,s.st_ino)==(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino),'source stable')
def ident(pid):
    import psutil
    p=psutil.Process(pid);return dict(pid=pid,creation_time=p.create_time(),parent_pid=p.ppid())
def setup():
    require(socket.gethostname().upper()=='WIN-V3J7UIJ7742','fixed hostname')
    require(os.environ.get('USERNAME','').lower()=='administrator','fixed user')
    p=load(WORK/'protocol.json');packet=load(WORK/'packet.json')
    require(hashlib.sha256((WORK/'protocol.json').read_bytes()).hexdigest()==packet['protocol_sha256'],'protocol')
    for b in packet['code_bindings']:verify(b)
    return p,packet
def preflight():
    import psutil, subprocess, shutil
    p,k=setup();require(not OUT.exists(),'fresh run root');require(not (WORK/'CLAIM').exists(),'fresh claim')
    for name in ('parent','original_protocol','original_config','source_archive'):
        verify(p['source_declarations'][name])
    verify(p['parameter_layout_binding'])
    for path,sha in p['samples']['manifest_stat_bindings'].items():
        q=ROOT/path;verify(dict(path=str(q),bytes=q.stat().st_size,sha256=sha))
    roots=p['quota']['roots'];rows=[];total=0
    for text in roots:
        q=Path(text);size=sum(x.stat().st_size for x in q.rglob('*') if x.is_file()) if q.exists() else 0
        rows.append(dict(path=text,exists=q.exists(),bytes=size));total+=size
    require(total+(128<<20)<=32<<30,'shared family quota')
    gpu=subprocess.Popen(['nvidia-smi','--query-gpu=uuid,name,memory.free,memory.total','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    gpu_id=ident(gpu.pid);gpu_out,gpu_err=gpu.communicate(timeout=10)
    require(gpu.returncode==0,'nvidia-smi native');g=[s.strip() for s in gpu_out.strip().split(',')]
    _,_,closer,_=C.helpers();gpu_close=closer.close_original_popen_handle(gpu);require(gpu_close['physical_handle_closed'],'preflight GPU helper handle')
    require(g[:2]==[C.UUID,C.GPU_NAME] and int(g[2])>=10240,'GPU identity/free')
    require(psutil.virtual_memory().available>=16<<30 and shutil.disk_usage(ROOT).free>=48<<30,'RAM/disk')
    active=[]
    for proc in psutil.process_iter(['pid','create_time','cmdline']):
        args=proc.info['cmdline'] or []
        if any('c010_missing_chain_diagnostic_once_v1.py' in a for a in args) and '--owner' in args:active.append(proc.info)
    require(not active,'no existing owner; resume instead')
    result=dict(status='PASS_READ_ONLY_PREFLIGHT',identity=ident(os.getpid()),gpu=g,gpu_helper_identity=gpu_id,gpu_helper_native_exit=gpu.returncode,gpu_helper_close=gpu_close,quota_bytes=total,quota_roots=rows)
    print(json.dumps(result));return 0
def owner():
    import subprocess,psutil
    p,k=setup();require(not OUT.exists(),'once root');OUT.mkdir()
    with (WORK/'CLAIM').open('x') as f:f.write(str(os.getpid()))
    qpc,jobs,closer,support=C.helpers();clock=qpc.clock_module().NativeQPC();start=clock.sample();birth,birth_sec=C.native_birth()
    desc=qpc.clock_module().make_descriptor(start,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_sec,wall_seconds=600)
    save('grant.json',dict(descriptor=desc,identity=ident(os.getpid()),protocol_sha256=k['protocol_sha256'],fresh=True,updates=0))
    job=None;active=None;children=[];errors=[];cleanup=None
    def budget():
        s=clock.sample();tick=qpc.require_domain(desc,s)
        require(tick<desc['owner_deadline_tick'],'owner600s')
        require(not (OUT/'STOP.json').exists(),'STOP')
        if job is not None:
            mem=job.members();require(len(mem)<=3 and sum(v['rss_bytes'] for v in mem.values())+psutil.Process().memory_info().rss<=6<<30,'tree RSS/count')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:
            job=jobs.recover_failed_job(e);raise
        for role in ('watchdog','worker'):
            budget();env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='offline',MPLCONFIGDIR=str(WORK/'cache'),CUDA_CACHE_PATH=str(WORK/'cuda-cache'))
            cmd=[str(BASE),'-I','-S','-B','-X','utf8',str(WORK/'entry.py'),'--'+role]
            out=(OUT/(role+'_stdout.txt')).open('xb');err=(OUT/(role+'_stderr.txt')).open('xb')
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=4);active=child
            row=ident(child.pid);row.update(role=role,command=cmd);save(role+'_request.json',row);job.attach_and_resume(child);children.append((child,out,err,row))
        while children[1][0].poll() is None:budget();time.sleep(.1)
        require(children[1][0].returncode==0,'worker native0')
        (OUT/'FINISHED').write_text('worker exited')
        while children[0][0].poll() is None:budget();time.sleep(.1)
        require(children[0][0].returncode==0,'watchdog native0')
        for proc,stdout,stderr,row in children:
            signal=support.wait_original_process_signal(proc,time.monotonic()+2)
            closed=closer.close_original_popen_handle(proc);row.update(native_exit=proc.returncode,signal=signal,close=closed)
            require(closed['physical_handle_closed'],'original handle closed');stdout.close();stderr.close()
        active=None;require(load(OUT/'worker_result.json')['status']=='PASS_CONTROLLED_TWO_CASE_MISSING_CHAIN','worker scientific/control result')
        require(load(OUT/'worker_release.json')['status']=='PASS_RELEASED_ALLOCATOR_BASELINE','actual post-release allocator baseline')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=stage,error=str(e))))
        for _,a,b,_ in children:a.close();b.close()
    good=not errors and cleanup is not None and cleanup['job_empty'] and (cleanup['job_close'] or {}).get('closed') and not cleanup['failure_facts']
    save('owner_result.json',dict(status='PASS_ZERO_UPDATE_DIAGNOSTIC' if good else 'STOP_ZERO_UPDATE_DIAGNOSTIC',errors=errors,children=[x[3] for x in children],cleanup=cleanup,identity=ident(os.getpid()),descriptor=desc))
    if not good:save('STOP.json',dict(errors=errors,no_retry=True))
    return 0 if good else 1
def watchdog():
    import psutil
    grant=load(OUT/'grant.json');qpc,_,_,_=C.helpers();clock=qpc.clock_module().NativeQPC();desc=grant['descriptor'];owner_id=grant['identity']
    save('watchdog_identity.json',ident(os.getpid()))
    while not (OUT/'FINISHED').exists():
        require(psutil.Process(owner_id['pid']).create_time()==owner_id['creation_time'],'original owner')
        tick=qpc.require_domain(desc,clock.sample())
        if tick>=desc['owner_deadline_tick']-30*desc['frequency_hz']:
            save('watchdog_STOP.json',dict(reason='reserve cleanup before hard600s',identity=ident(os.getpid())))
            psutil.Process(owner_id['pid']).terminate();return 1
        time.sleep(.2)
    return 0
def worker():
    p,packet=setup();grant=load(OUT/'grant.json');req=load(OUT/'worker_request.json');require(os.getpid()==req['pid'] and os.getppid()==grant['identity']['pid'],'worker ownership')
    qpc,_,_,_=C.helpers();clock=qpc.clock_module().NativeQPC();desc=grant['descriptor'];torch=None;phase_start=clock.sample()['tick'];phase_cap=180;io=[]
    def budget():
        tick=qpc.require_domain(desc,clock.sample());require(tick<desc['owner_deadline_tick'] and tick-phase_start<phase_cap*desc['frequency_hz'],'phase/total deadline')
        require(not (OUT/'STOP.json').exists(),'workerSTOP')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=6<<30 and torch.cuda.max_memory_reserved()<=7<<30,'CUDA caps')
    for n in ('parent','original_protocol','original_config','source_archive'):verify(p['source_declarations'][n],budget)
    import numpy as np
    import torch as T
    torch=T;require(str(T.__version__)=='2.1.0+cu121' and T.cuda.is_available() and T.cuda.device_count()==1 and T.cuda.get_device_name(0)==C.GPU_NAME,'original CUDA runtime')
    T.cuda.init();T.set_num_threads(1);T.cuda.set_per_process_memory_fraction((6<<30)/T.cuda.get_device_properties(0).total_memory)
    def rng():return (random.getstate(),np.random.get_state(),T.get_rng_state(),T.cuda.get_rng_state())
    def restore_rng(v):random.setstate(v[0]);np.random.set_state(v[1]);T.set_rng_state(v[2]);T.cuda.set_rng_state(v[3])
    def rd(v):
        h=hashlib.sha256();h.update(repr(v[0]).encode());h.update(v[1][1].tobytes());h.update(repr(v[1][2:]).encode());h.update(v[2].numpy().tobytes());h.update(v[3].numpy().tobytes());return h.hexdigest()
    host_rng=rng();host_digest=rd(host_rng);host_flags=(T.backends.cuda.matmul.allow_tf32,T.backends.cudnn.allow_tf32,T.backends.cudnn.benchmark,T.backends.cudnn.deterministic,T.are_deterministic_algorithms_enabled())
    raw_sources={};proto=load(p['source_declarations']['original_protocol']['path']);dest=WORK/'bound_sources';dest.mkdir()
    with zipfile.ZipFile(p['source_declarations']['source_archive']['path']) as z:
        for name,sha in proto['source_hashes'].items():
            if name.endswith('.py') and name.split('/')[0] in ('models','datasets','trainers','utils','options'):
                b=z.read(name);require(hashlib.sha256(b).hexdigest()==sha,'archive member');q=dest/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b);raw_sources[name]=b
        serializer=z.read('assets/run_v5_late_lr_pair.py').decode()
    ns=dict(torch=T,hashlib=hashlib);fn=next(x for x in ast.parse(serializer).body if isinstance(x,ast.FunctionDef) and x.name=='nested_hash');exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'original_hash','exec'),ns);statehash=ns['nested_hash']
    for name in list(sys.modules):
        if name.split('.')[0] in ('models','datasets','trainers','utils','options'):del sys.modules[name]
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','trainers','utils','options'):return None
            key=name.replace('.','/');a=key+'.py';b=key+'/__init__.py'
            if a in raw_sources:return importlib.util.spec_from_file_location(name,str(dest/a))
            if b in raw_sources:return importlib.util.spec_from_file_location(name,str(dest/b),submodule_search_locations=[str(dest/key)])
            if '/' not in key:
                module=types.ModuleType(name);module.__path__=[str(dest/key)];module.__spec__=importlib.util.spec_from_loader(name,loader=None,is_package=True);sys.modules[name]=module;return module.__spec__
            raise RuntimeError('Unbound production leaf '+name)
    finder=Finder();sys.meta_path.insert(0,finder)
    allowed_read=[dest,Path(sys.base_prefix),ROOT/'.venv/Lib/site-packages',WORK,OUT,Path(p['samples']['read_root'])]
    exact={Path(p['source_declarations'][n]['path']).resolve() for n in ('parent','original_protocol','original_config','source_archive')}
    exact.update(Path(b['path']).resolve() for b in packet['code_bindings'])
    exact.add(Path(p['parameter_layout_binding']['path']).resolve())
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        q=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC)))
        valid=any(q==a or q.is_relative_to(a) for a in ([WORK,OUT] if writing else allowed_read)) or (not writing and q in exact)
        if not valid:io.append(dict(path=str(q),mode=str(mode),write=writing));raise PermissionError('Scoped IO '+str(q))
    sys.addaudithook(audit)
    modelmod=importlib.import_module('models.transformer');trainermod=importlib.import_module('trainers.ddpm_beat_trainer');flowmod=importlib.import_module('models.flow_matching');pref=importlib.import_module('utils.prefix_conditioning');Dataset=importlib.import_module('datasets.beat').BeatDataset
    cfg=load(p['source_declarations']['original_config']['path']);cfg.update(mode='test',is_train=False,device=T.device('cuda:0'),new_cache=False,rebuild_motion_cache=False,workers=0,visualize_unify_x0_step=0,gradient_diagnostics_every=0)
    for split in ('train','val','test'):cfg[split+'_data_path']=str(Path(p['source_declarations']['cache_root'])/split)+os.sep
    cfg['mean_pose_path']=cfg['train_data_path'];opt=types.SimpleNamespace(**cfg)
    random.seed(2026110904);np.random.seed(2026110904);T.manual_seed(2026110904);T.cuda.manual_seed(2026110904)
    model=modelmod.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    state=T.load(p['source_declarations']['parent']['path'],map_location='cpu',mmap=True,weights_only=True);require(statehash(state['encoder'])==p['parent_model_sha256'],'actual E9 content');model.load_state_dict(state['encoder'],strict=True);del state;model.to(opt.device).train();model.requires_grad_(True)
    data=Dataset(opt,'train',build_cache=False);require(len(data)==38468,'exact train count');batch=T.utils.data.default_collate([data[0]]);target=T.cat((batch['pose_axis_angle'],batch['facial']),-1).to(opt.device);require(tuple(target.shape)==(1,34,192),'exact row0')
    params=list(model.named_parameters());layout=load(p['parameter_layout_binding']['path']);require([(n,list(v.shape)) for n,v in params]==[(x['name'],x['shape']) for x in layout['parameters']],'exact layout')
    trainer=trainermod.DDPMTrainer_beat.__new__(trainermod.DDPMTrainer_beat);trainer.opt=opt;trainer.device=opt.device;trainer.epoch=9;trainer.encoder=model;trainer.diffusion=flowmod.FlowMatching(opt);trainer.mse_criterion=T.nn.MSELoss(reduction='none');trainer.in_sem=batch['sem'].to(opt.device)
    trainer.axis_angle_mean=T.as_tensor(data.mean_pose_axis_angle,device=opt.device,dtype=T.float32);trainer.axis_angle_std=T.as_tensor(np.maximum(data.std_pose_axis_angle,.01),device=opt.device,dtype=T.float32);trainer.face_std=np.load(Path(cfg['train_data_path'])/'facial52/json_std.npy',allow_pickle=False)
    trainer.diffusion.set_axis_angle_stats(data.mean_pose_axis_angle,np.maximum(data.std_pose_axis_angle,.01),141)
    comp=Path(next(b['path'] for b in p['helper_bindings'] if b['path'].endswith('c010_antithetic_components_v1.py'))).read_text()
    bridge_ns=dict(ast=ast,hashlib=hashlib,copy=copy,types=types,contextmanager=contextlib.contextmanager,_MISSING=object())
    nodes=[n for n in ast.parse(comp).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('FixedBridgeInputs','compile_fixed_training_loss','installed_fixed_training_loss')];exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'bound_fixed_bridge','exec'),bridge_ns)
    original_modes={n:m.training for n,m in model.named_modules()};original_options=copy.deepcopy(vars(opt));buffers={n:b.detach().clone() for n,b in model.named_buffers()};versions={n:v._version for n,v in params};initial=statehash(model.state_dict());require(initial==p['parent_model_sha256'],'E9 loaded state')
    z=T.randn((1,34,192),generator=T.Generator().manual_seed(2026110901)).to(opt.device);tau=T.tensor([.5],device=opt.device);counts=dict(root=0,audio=0,E=0,G=0,AD_started=0,AD_completed=0);results=[];handles=[];final_restore=False
    phase_start=clock.sample()['tick'];phase_cap=240
    def ad(*args,**kw):
        budget();counts['AD_started']+=1;require(counts['AD_started']<=8,'AD cap');g=T.autograd.grad(*args,**kw);T.cuda.synchronize();counts['AD_completed']+=1;budget();return g
    def reset():
        with T.no_grad():
            for n,b in model.named_buffers():b.copy_(buffers[n])
    try:
        for case in p['cases']:
            reset();T.manual_seed(2026110902);T.cuda.manual_seed(2026110902);condition=pref.make_training_prefix_condition(target,prefix_frames=20,unconditional_probability=case['forced_unconditional_probability'],context_noise_std=.02)
            T.manual_seed(2026110903);T.cuda.manual_seed(2026110903);pair_rng=rng();reference=None;d_cpu=None;delta_cpu=None
            for mode in ('A','B'):
                reset();restore_rng(pair_rng);tap={};handles=[]
                def observer(key):
                    def h(module,args):budget();counts[key]+=1;require(counts[key]<=4,'root/module cap')
                    return h
                for key,module in [('root',model),('audio',model.encoder_aud),('E',model.encoder_exp),('G',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(key)))
                def eh(module,args,out):tap.update(e=out,xe=args[0],times=args[1],y=args[7])
                def gh(module,args):
                    H=args[2];tap['H']=H;require(tuple(H.shape)==(1,34,307),'G input tap')
                    if mode=='B':
                        t=(tap['times']/1000).to(tap['xe'].dtype).view(1,1,1);live=tap['xe']-t*tap['e'];y=tap['y'];live=T.where(y['outpainting_mask'],y['gt'].detach(),live);require(T.equal(live.detach(),H[...,256:].detach()),'samevalue livec');new=T.cat((H[...,:256],live),-1);require(T.equal(new.detach(),H.detach()),'samevalue H');return args[:2]+(new,)+args[3:]
                handles.extend([model.encoder_exp.register_forward_hook(eh),model.encoder_ges.register_forward_pre_hook(gh)])
                tape=bridge_ns['FixedBridgeInputs'](z,tau,T,expected_shape=(1,34,192))
                with bridge_ns['installed_fixed_training_loss'](trainer.diffusion,raw_sources['models/flow_matching.py'].decode(),proto['source_hashes']['models/flow_matching.py'],vars(flowmod),tape):
                    trainer.forward((batch['aud_feat'],target,trainer.one_hot(batch['id'],opt.speaker_dim)),add_cond={'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)},inpaint_dict=condition);trainer.backward_G()
                require(set(trainer.loss_terms)==set(x['name'] for x in p['nine_terms']),'allnine');terms=[trainer.loss_terms[x['name']] for x in p['nine_terms']];require(all(T.isfinite(x) and x.dtype==T.float32 for x in terms),'finite FP32 losses')
                values=dict(output=trainer.fake_noise.detach().clone(),endpoint=trainer.fake_x0.detach().clone(),target=trainer.real_noise.detach().clone(),terms=[x.detach().clone() for x in terms],total=trainer.final_loss.detach().clone(),buffers={n:b.detach().clone() for n,b in model.named_buffers()},rng=rd(rng()))
                if mode=='A':
                    reference=values;gr=ad(trainer.final_loss,terms+[v for _,v in params],allow_unused=True,retain_graph=True,create_graph=False);require(all(g is not None and float(g)==1 for g in gr[:9]),'nine adjoints');d_cpu=[None if g is None else g.detach().cpu() for g in gr[9:]];del gr
                    lam=ad(trainer.final_loss,tap['H'],retain_graph=True,create_graph=False)[0][...,256:];free=(~tap['y']['outpainting_mask']).to(lam.dtype);cot=-(tap['times']/1000).view(1,1,1)*free*lam.detach();dg=ad(tap['e'],[v for _,v in params],grad_outputs=cot,allow_unused=True,retain_graph=False,create_graph=False);delta_cpu=[None if g is None else g.detach().cpu() for g in dg];del dg,lam,cot
                else:
                    require(all(T.equal(values[k],reference[k]) for k in ('output','endpoint','target','total')) and all(T.equal(a,b) for a,b in zip(values['terms'],reference['terms'])),'forward/loss parity');require(values['rng']==reference['rng'] and all(T.equal(b,reference['buffers'][n]) for n,b in values['buffers'].items()),'poststate parity')
                    fg=ad(trainer.final_loss,terms+[v for _,v in params],allow_unused=True,create_graph=False);require(all(g is not None and float(g)==1 for g in fg[:9]),'reference adjoints');rows=[];sums=dict(d2=0.,delta2=0.,f2=0.,residual2=0.,fd=0.)
                    for (name,param),dv,dd,fv in zip(params,d_cpu,delta_cpu,fg[9:]):
                        dv=T.zeros_like(param,device='cpu') if dv is None else dv;dd=T.zeros_like(dv) if dd is None else dd;fv=T.zeros_like(dv) if fv is None else fv.detach().cpu();require(T.isfinite(dv).all() and T.isfinite(dd).all() and T.isfinite(fv).all(),'finite vectors');res=fv-dv-dd;scale=1e-6+1e-4*T.maximum(T.maximum(fv.abs(),dv.abs()),dd.abs());require(bool((res.abs()<=scale).all()),'independent chain identity '+name)
                        if name.startswith('encoder_ges.'):require(not bool(dd.count_nonzero()),'Gprivate Delta zero')
                        a,b,c,e=dv.double(),dd.double(),fv.double(),res.double();row=dict(name=name,d2=float(a.square().sum()),delta2=float(b.square().sum()),f2=float(c.square().sum()),residual2=float(e.square().sum()),fd=float((a*c).sum()));rows.append(row)
                        for k in sums:sums[k]+=row[k]
                    import math
                    norms={k:math.sqrt(sums[k]) for k in ('d2','delta2','f2','residual2')};resolved=norms['delta2']>10*(norms['residual2']+2**-23*(norms['d2']+norms['f2']));results.append(dict(case=case['id'],resolved_nonzero=resolved,sums=sums,norms=norms,parameter_rows=rows,quality='NOT_MEASURED'));del fg
                require(all(v.grad is None and v._version==versions[n] for n,v in params),'no parameter update/grad');
                for h in handles:h.remove()
                handles=[];tap.clear();del terms,values;trainer.loss_terms={};trainer.final_loss=None
            del d_cpu,delta_cpu,reference
        phase_start=clock.sample()['tick'];phase_cap=120;reset();require(statehash(model.state_dict())==initial,'E9 final model/buffers');require(vars(opt)==original_options,'options exactly restored');require(all(m.training==original_modes[n] for n,m in model.named_modules()),'modes')
        restore_rng(host_rng);require(rd(rng())==host_digest,'fresh worker RNG restored');require(host_flags==(T.backends.cuda.matmul.allow_tf32,T.backends.cudnn.allow_tf32,T.backends.cudnn.benchmark,T.backends.cudnn.deterministic,T.are_deterministic_algorithms_enabled()),'flags restored');final_restore=True
        for n in ('parent','source_archive','original_config','original_protocol'):verify(p['source_declarations'][n],budget)
        require(counts==dict(root=4,audio=4,E=4,G=4,AD_started=8,AD_completed=8),'complete actual cost')
        save('worker_result.json',dict(status='PASS_CONTROLLED_TWO_CASE_MISSING_CHAIN',identity=ident(os.getpid()),counts=counts,cases=results,model_before=initial,model_after=initial,host_rng_restored=True,host_flags_restored=True,updates=0,io_violations=io,allocator_scope='peak6/7GiB checked; baseline post-release verification pending',historical_unknowns_unchanged=True,quality='NOT_MEASURED'))
    finally:
        for h in handles:h.remove()
        reset();restore_rng(host_rng)
        if not final_restore:save('worker_failure_state.json',dict(identity=ident(os.getpid()),counts=counts,rng_restored=rd(rng())==host_digest,model_restored=statehash(model.state_dict())==initial,io_violations=io))
    return 0
if __name__=='__main__':
    try:
        mode=sys.argv[1];code={'--preflight':preflight,'--owner':owner,'--watchdog':watchdog,'--worker':worker}[mode]()
        if mode=='--worker' and code==0:
            import gc,torch
            gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
            allocated=torch.cuda.memory_allocated();reserved=torch.cuda.memory_reserved()
            require(allocated==0 and reserved==0,'fresh worker post-release allocator baseline')
            save('worker_release.json',dict(status='PASS_RELEASED_ALLOCATOR_BASELINE',identity=ident(os.getpid()),allocated=allocated,reserved=reserved,historical_neural_unknowns_unchanged=True))
    except BaseException:
        traceback.print_exc();code=1
    raise SystemExit(code)
