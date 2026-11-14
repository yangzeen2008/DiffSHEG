"""One E9, two clean-expression geometry states; 18 roots and 4 input-only VJPs."""
import ast
import gc
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
import types
import zipfile

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_learned_readout_geometry_real_LAN_20261108_once_v1'
CONTEXT=ROOT/'logs/c010_learned_readout_geometry_CPU_20261108_v1/plan.json'
START=time.monotonic()
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'


def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def require(value,message):
    if not value:raise RuntimeError(message)


def save(name,value):
    with (RUN/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def runtime_library_read(path):
    base=Path(sys.base_prefix).resolve()
    return (path.is_relative_to(ROOT/'.venv') or path.is_relative_to(base/'Lib')
            or path.is_relative_to(base/'DLLs') or path==base/'python39.zip')



def classify_geometry(ad,fd1,fd2):
    import math
    values=[x for mat in (ad,fd1,fd2) for row in mat for x in row]
    require(all(math.isfinite(x) for x in values),'Finite geometry matrices')
    discrepancy=max(abs(a-b) for left,right in ((ad,fd1),(ad,fd2),(fd1,fd2)) for ra,rb in zip(left,right) for a,b in zip(ra,rb))
    scale=max(1.,max(abs(x) for row in ad for x in row))
    eta=max(1e-4,10*discrepancy)
    symmetry=abs(ad[0][1]-ad[1][0])
    minimum=(ad[0][0]+ad[1][1]-math.sqrt((ad[0][0]-ad[1][1])**2+(ad[0][1]+ad[1][0])**2))/2
    if discrepancy>.05*scale:verdict='INCONCLUSIVE_NUMERICAL_DISAGREEMENT'
    elif symmetry>2*eta or minimum < -2*eta:verdict='NUMERICALLY_RESOLVED_NECESSARY_GEOMETRY_VIOLATION'
    else:verdict='NO_VIOLATION_DETECTED_IN_FIXED_SPAN'
    return dict(AD=ad,FD_001=fd1,FD_0005=fd2,max_discrepancy=discrepancy,eta=eta,
                symmetry_discrepancy=symmetry,min_symmetric_eigenvalue=minimum,verdict=verdict,
                guard_kind='Heuristic numerical check, not formal roundoff or quality bound')

def main():
    import psutil
    me=psutil.Process()
    plan=json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(Path(sys.base_prefix).resolve()==Path(plan['runtime_base_prefix']).resolve() and sys.version_info[:3]==(3,9,13),'Exact issued private Python library base')
    require(plan['role']=='E9_READOUT_GEOMETRY_18F_4INPUT' and plan['maximum_root_calls']==18,'Current role')
    RUN.mkdir(exist_ok=False)
    identity=dict(pid=me.pid,create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce'],started=time.time()))
    allowed={str(Path(x['path']).resolve()):x for x in plan['input_bindings']+[plan['source_binding']]}
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn'):
            raise PermissionError('No child process')
        if event=='import' and str(args[0]).split('.')[0]=='trainers':
            raise PermissionError('No trainer/optimizer role')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2]
        writing=any(c in str(mode) for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            require(p.is_relative_to(RUN) and p.suffix.lower() in ('.py','.json'),'Only new bound code/scalar outputs writable')
        elif p.is_relative_to(ROOT):
            library=runtime_library_read(p)
            own=p.is_relative_to(RUN) and p.suffix.lower() in ('.py','.pyc','.json')
            monitor=p==ROOT/'.lan-runtime/learned_readout_geometry_v1/monitor_ready.json'
            require(str(p) in allowed or p==CONTEXT or library or own or monitor,'Not a bound current input: '+str(p))
    sys.addaudithook(audit)
    started_calls=completed_calls=0
    vjp_started=vjp_completed=0;leaf_holder=dict(value=None);model_flags_restored=None;loaded_flags=None
    model=hook=post_hook=draws=None;torch=np=None;host=flags_before=None;restored=None
    before_model=after_model=None;rows=[];states=[];error=None
    active_stage='preflight';active_input=None;error_filename=None;error_type=None
    max_rss=0;alloc_peak=reserved_peak=0
    def check():
        nonlocal max_rss,alloc_peak,reserved_peak
        require(time.monotonic()-START<plan['remaining_wall_seconds'],'Worker240-second deadline')
        max_rss=max(max_rss,me.memory_info().rss)
        require(max_rss<=16<<30,'16GiB role RSS')
        require(not me.children(recursive=True),'No descendant process')
        require(sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=16<<20,'16MiB scalar/source output')
        if torch is not None and torch.cuda.is_initialized():
            alloc_peak=max(alloc_peak,torch.cuda.max_memory_allocated())
            reserved_peak=max(reserved_peak,torch.cuda.max_memory_reserved())
            require(alloc_peak<=10<<30 and reserved_peak<=11<<30,'Original CUDA10/11GiB')
    try:
        check()
        require(psutil.virtual_memory().available>=16<<30,'Original model RAM admission')
        require(psutil.disk_usage(str(ROOT)).free>=48<<30,'Original model disk admission')
        for b in plan['input_bindings']:
            active_stage='input_binding';active_input=b['path']
            p=Path(b['path']);require(p.resolve()==p and p.stat().st_size==b['bytes'],'Exact input path/size')
            require(digest_file(p)==b['sha256'],'Input SHA: '+str(p))
        require(plan['remaining_wall_seconds']==240 and plan['owner_wall_seconds']==300,'Fresh bounded diagnostic clock')
        ready=ROOT/'.lan-runtime/learned_readout_geometry_v1/monitor_ready.json'
        while not ready.exists():
            require(time.monotonic()-START<10,'Current supervisor handoff')
            time.sleep(.05)
        ack=json.loads(ready.read_text())
        require(ack['pid']==identity['pid'] and ack['nonce']==plan['nonce'],'Current monitor ready')
        active_stage='source_install';active_input=None
        selection=json.loads(Path(plan['selection_provenance']).read_text(encoding='utf-8'))['data']['train']
        chosen=[]
        for row in selection:
            if row['clip'] in {v['clip'] for v in chosen}:continue
            chosen.append(row)
            if len(chosen)==2:break
        require([(r['clip'],r['window_indices'][0],r['speaker_bank_value']) for r in chosen]==[(r['clip'],r['cache_index'],r['speaker_bank_value']) for r in plan['cases']],'Exact relocated provenance selection')
        protocol=json.loads(Path(plan['original_protocol']).read_text(encoding='utf-8'))
        cfg=json.loads(Path(plan['original_config']).read_text(encoding='utf-8'))
        require(cfg['classifier_free'] is False and cfg['rot_6d'] is False,'Original FM domain')
        # Extract code only. Never execute the archived worker/main or load old outputs.
        dest=RUN/'bound_sources';dest.mkdir()
        with zipfile.ZipFile(plan['source_archive']) as archive:
            for name,expected in protocol['source_hashes'].items():
                if not name.startswith(('models/','datasets/','utils/','options/')) or not name.endswith('.py'):continue
                rel=Path(name);require(not rel.is_absolute() and '..' not in rel.parts,'Code archive path')
                raw=archive.read(name);require(hashlib.sha256(raw).hexdigest()==expected,'Bound archived source')
                target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as f:f.write(raw)
            serializer=archive.read('assets/run_v5_late_lr_pair.py')
            require(hashlib.sha256(serializer).hexdigest()==protocol['source_hashes']['assets/run_v5_late_lr_pair.py'],'Original serializer')
        for name in ('utils','models','datasets','options'):
            require(name not in sys.modules,'Fresh production namespace')
            package=types.ModuleType(name);package.__path__=[str(dest/name)]
            package.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=package
        active_stage='framework_import'
        import numpy as numpy
        import torch as pytorch
        np,torch=numpy,pytorch
        require(torch.cuda.is_available(),'Original CUDA device')
        torch.cuda.set_device(0)
        require(torch.cuda.mem_get_info()[0]>=10240*1024**2,'Original 10240MiB free GPU admission')
        torch.cuda.reset_peak_memory_stats()
        def flags():
            return dict(grad=torch.is_grad_enabled(),deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),benchmark=torch.backends.cudnn.benchmark,
                cudnn_det=torch.backends.cudnn.deterministic,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,threads=torch.get_num_threads())
        flags_before=flags()
        host=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        def rng_hash():
            h=hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state()),protocol=4))
            h.update(torch.get_rng_state().numpy().tobytes())
            for v in torch.cuda.get_rng_state_all():h.update(v.cpu().numpy().tobytes())
            return h.hexdigest()
        host_hash=rng_hash()
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        def forbidden(*args,**kwargs):raise RuntimeError('Forbidden optimizer/backward/save/sampling')
        native_input_grad=torch.autograd.grad
        def guarded_input_grad(output,inputs,**kwargs):
            nonlocal vjp_started,vjp_completed
            require(inputs is leaf_holder['value'] and inputs is not None and inputs.is_leaf and tuple(inputs.shape)==(1,34,51),'Only the currently registered expression input leaf')
            require(output.numel()==1 and kwargs.get('create_graph') is False and kwargs.get('allow_unused') is False,'Scalar first-order input VJP only')
            require(vjp_started<4 and all(not p.requires_grad and p.grad is None for p in model.parameters()),'Four input VJPs, no parameter gradient role')
            check();vjp_started+=1
            answer=native_input_grad(output,inputs,**kwargs)
            require(len(answer)==1 and answer[0].shape==inputs.shape and torch.isfinite(answer[0]).all(),'Finite complete input VJP')
            vjp_completed+=1;check();return answer
        torch.optim.Optimizer.__init__=forbidden;torch.autograd.grad=guarded_input_grad
        torch.autograd.backward=forbidden;torch.Tensor.backward=forbidden;torch.save=forbidden
        from models.transformer import UniDiffuser
        from utils.prefix_conditioning import normalize_prefix_condition
        opt=types.SimpleNamespace(**cfg);opt.device=torch.device('cuda:0')
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        active_stage='E9_restore';active_input=plan['parent']
        state=torch.load(plan['parent'],map_location='cpu',mmap=True,weights_only=False)
        require(state['ep']==9 and state['total_it']==3010,'E9 checkpoint identity')
        model.load_state_dict(state['encoder'],strict=True);del state
        def model_flags():
            return dict(requires_grad={n:p.requires_grad for n,p in model.named_parameters()},training={n:m.training for n,m in model.named_modules()})
        def restore_model_flags():
            for name,p in model.named_parameters():
                require(p.grad is None,'No parameter grad populated')
                p.requires_grad_(loaded_flags['requires_grad'][name])
            for name,module in model.named_modules():module.training=loaded_flags['training'][name]
        loaded_flags=model_flags()
        model.requires_grad_(False);model.eval();model.to(opt.device)
        require(all(v.dtype==torch.float32 for v in model.parameters()),'Original full FP32')
        fn=next(n for n in ast.parse(serializer.decode('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='nested_hash')
        ns=dict(torch=torch,hashlib=hashlib)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'original_nested_hash','exec'),ns)
        nested_hash=ns['nested_hash'];before_model=nested_hash(model.state_dict())
        require(before_model==protocol['parent_model_sha256'],'Exact E9 model state')
        check()
        active_stage='training_bank';active_input=plan['training_bank']
        with np.load(plan['training_bank'],allow_pickle=False) as z:
            indices=z['indices'].tolist();require(len(indices)==len(set(indices)),'Unique train bank indices')
            take=[indices.index(case['cache_index']) for case in plan['cases']]
            bank={k:z[k][take].copy() for k in ('motion','aud_feat','pretrain_aud_feat','id')}
        require(bank['motion'].shape==(2,34,192),'Two complete original train windows')
        for k in ('motion','aud_feat','pretrain_aud_feat'):
            require(bank[k].dtype==np.float32 and np.isfinite(bank[k]).all(),'Finite original train input')
        require([int(v) for v in bank['id'].reshape(-1)]==[c['speaker_bank_value'] for c in plan['cases']],'Training source speaker IDs')
        def before_call(module,args):
            nonlocal started_calls
            check();require(started_calls<18,'Eighteen roots maximum');started_calls+=1
        def after_call(module,args,output):
            nonlocal completed_calls
            completed_calls+=1;check()
        hook=model.register_forward_pre_hook(before_call);post_hook=model.register_forward_hook(after_call)

        def readout():
            ds=[]
            grid=np.arange(34,dtype=np.float64)
            for mode in (1,33):
                temporal=np.sqrt(2/34)*np.cos(np.pi*(grid+.5)*mode/34)
                direction=np.broadcast_to(temporal[:,None]/np.sqrt(51),(34,51)).copy().astype(np.float32)[None]
                ds.append(torch.from_numpy(direction).to(opt.device))
            gram=[[float((u.double()*v.double()).sum().item()) for v in ds] for u in ds]
            require(max(abs(gram[i][j]-(1. if i==j else 0.)) for i in range(2) for j in range(2))<1e-6,'Actual direction Gram')
            for ci,case in enumerate(plan['cases']):
                check();start_roots=started_calls;start_vjps=vjp_started
                generator=torch.Generator(device='cpu').manual_seed(case['noise_seed'])
                noise=torch.randn(1,34,192,generator=generator)
                noise_sha=hashlib.sha256(noise.numpy().tobytes()).hexdigest()
                require(noise_sha==case['expected_noise_sha256'],'Exact original fixed-noise reconstruction')
                clean=torch.from_numpy(bank['motion'][ci:ci+1]).to(opt.device)
                xt=.5*clean+.5*noise.to(opt.device)
                xg=xt[...,:141].detach();xe=xt[...,141:].detach()
                condition=normalize_prefix_condition(xt,dict(gt=torch.zeros_like(xt),outpainting_mask=torch.zeros_like(xt,dtype=torch.bool)))
                features=dict(audio_emb=torch.from_numpy(bank['aud_feat'][ci:ci+1]).to(opt.device),
                    person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['id'][ci:ci+1]).to(opt.device).long().reshape(-1),num_classes=30).float(),
                    length=torch.full((1,),34,dtype=torch.long,device=opt.device),pe_type=opt.PE,
                    add_cond={'pretrain_aud_feat':torch.from_numpy(bank['pretrain_aud_feat'][ci:ci+1]).to(opt.device)},y=condition)
                times=torch.full((1,),500.,device=opt.device)
                def evaluate(expression):
                    full=torch.cat((xg,expression),dim=-1)
                    output=model(full,timesteps=times,**features)
                    require(tuple(output.shape)==(1,34,192) and torch.isfinite(output).all(),'Original finite field')
                    return expression-.5*output[...,141:]
                state_rng=rng_hash()
                def projected_AD():
                    leaf=xe.clone().requires_grad_(True);leaf_holder['value']=leaf
                    try:
                        with torch.enable_grad():
                            value=evaluate(leaf)
                            matrix=[]
                            for i in range(2):
                                gradient=torch.autograd.grad((value*ds[i]).sum(),leaf,create_graph=False,retain_graph=i==0,allow_unused=False)[0]
                                matrix.append([float((gradient.double()*v.double()).sum().item()) for v in ds])
                            require(leaf.grad is None,'Input autograd.grad leaves grad empty')
                        return matrix
                    finally:leaf_holder['value']=None
                ad=projected_AD();finite=[]
                with torch.no_grad():
                    for eps in (.01,.005):
                        matrix=[[0.,0.],[0.,0.]]
                        for j in range(2):
                            plus=evaluate(xe+eps*ds[j]);minus=evaluate(xe-eps*ds[j])
                            response=(plus.double()-minus.double())/(2*eps)
                            for i in range(2):matrix[i][j]=float((response*ds[i].double()).sum().item())
                        finite.append(matrix)
                require(rng_hash()==state_rng,'No global RNG consumed by current eval/VJPs/FD')
                require(started_calls-start_roots==completed_calls-start_roots==9 and vjp_started-start_vjps==vjp_completed-start_vjps==2,'Exact per-state research counts')
                row=classify_geometry(ad,finite[0],finite[1])
                row.update(source=case['clip'],cache_index=case['cache_index'],flow_time=.5,prefix=0,
                    noise_sha256=noise_sha,direction_gram=gram,root_calls=9,input_VJPs=2)
                rows.append(row);states.append(dict(source=case['clip'],complete=True))
                with (RUN/'progress.json').open('w',encoding='utf-8') as f:
                    json.dump(dict(identity=identity,started_calls=started_calls,completed_calls=completed_calls,
                        input_VJPs_started=vjp_started,input_VJPs_completed=vjp_completed,states=len(states),elapsed_seconds=time.monotonic()-START),f)
        active_stage='two_state_readout_geometry';active_input=None
        readout()
        hook.remove();hook=None;post_hook.remove();post_hook=None
        require(started_calls==completed_calls==18 and vjp_started==vjp_completed==4 and len(rows)==2,'Complete fixed18/4/2 diagnostic')
        after_model=nested_hash(model.state_dict())
        require(after_model==before_model and all(p.grad is None and not p.requires_grad for p in model.parameters()),'E9 parameters/buffers/gradients unchanged')
        check()
        save('measurements.json',dict(fields=rows,units='Derivative of normalized expression clean readout vs its normalized noisy input; not motion quality',
            root_calls=18,input_VJPs=4,parameter_VJPs=0,new_endpoint_noises_selected=0,fixed_noise_reconstructions=2,
            no_quality_gate_run=True,interpretation='Necessary ideal-mean geometry only; not sufficiency, transport or root cause admission'))
    except BaseException as exc:
        error=repr(exc);error_filename=getattr(exc,'filename',None);error_type=type(exc).__name__
    finally:
        cleanup=[]
        if hook is not None:
            try:hook.remove()
            except BaseException as exc:cleanup.append(repr(exc))
        if post_hook is not None:
            try:post_hook.remove()
            except BaseException as exc:cleanup.append(repr(exc))
        if draws is not None:draws.noise=None
        leaf_holder['value']=None
        if model is not None and loaded_flags is not None:
            try:
                if before_model is not None:
                    after_model=nested_hash(model.state_dict())
                    require(after_model==before_model,'E9 state preserved at cleanup')
                restore_model_flags();model_flags_restored=model_flags()==loaded_flags
                require(model_flags_restored,'Actual module/requires_grad flags restore')
            except BaseException as exc:cleanup.append(repr(exc))
        model=None;gc.collect()
        if torch is not None and host is not None:
            try:
                if hasattr(torch._C,'_cuda_clearCublasWorkspaces'):torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
                random.setstate(host[0]);np.random.set_state(host[1]);torch.set_rng_state(host[2]);torch.cuda.set_rng_state_all(host[3])
                torch.set_grad_enabled(flags_before['grad'])
                torch.use_deterministic_algorithms(flags_before['deterministic'],warn_only=flags_before['warn_only'])
                torch.backends.cudnn.benchmark=flags_before['benchmark'];torch.backends.cudnn.deterministic=flags_before['cudnn_det']
                torch.backends.cuda.matmul.allow_tf32=flags_before['matmul_tf32'];torch.backends.cudnn.allow_tf32=flags_before['cudnn_tf32']
                torch.set_num_threads(flags_before['threads'])
                restored=dict(RNG=rng_hash()==host_hash,flags=flags()==flags_before,
                              cuda_allocated_after_release=torch.cuda.memory_allocated(),cuda_reserved_after_release=torch.cuda.memory_reserved())
                require(restored['RNG'] and restored['flags'],'Actual new-role state restoration')
                require(restored['cuda_allocated_after_release']==0,'Actual new-role tensor release')
            except BaseException as exc:cleanup.append(repr(exc))
        if cleanup and error is None:error='Cleanup: '+repr(cleanup)
        if error is None:
            try:
                require(time.monotonic()-START<plan['remaining_wall_seconds'],'Deadline before final SHA')
                require(digest_file(plan['parent'])==allowed[str(Path(plan['parent']).resolve())]['sha256'],'Parent final full SHA unchanged')
                require(time.monotonic()-START<plan['remaining_wall_seconds'],'Deadline after final SHA')
                save('parent_final_SHA.json',dict(path=plan['parent'],sha256=allowed[str(Path(plan['parent']).resolve())]['sha256'],match=True,elapsed_seconds=time.monotonic()-START))
            except BaseException as exc:error=repr(exc)
        report=dict(status='COMPLETE_E9_READOUT_GEOMETRY_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',
            error=error,error_type=error_type,error_filename=error_filename,error_stage=active_stage if error else None,active_input=active_input if error else None,cleanup_errors=cleanup,identity=identity,nonce=plan['nonce'],
            root_calls_started=started_calls,root_calls_completed=completed_calls,
            original_model_before_sha256=before_model,original_model_after_sha256=after_model,
            state_restoration=restored,model_flags_restored=model_flags_restored,optimizer_constructed=False,
            input_VJP_started=vjp_started,input_VJP_completed=vjp_completed,parameter_VJP=0,updates=0,sampling_calls=0,quality_scores=0,
            rows=len(rows),max_observed_rss_bytes=max_rss,CUDA_allocated_peak=alloc_peak,CUDA_reserved_peak=reserved_peak,
            elapsed_seconds=time.monotonic()-START,carried_total_seconds=0.0,remaining_wall_seconds_at_issue=plan['remaining_wall_seconds'],historical_neural_final_host_rng_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json',report)
    if error:raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,root_calls=completed_calls)),flush=True)


if __name__=='__main__':main()
