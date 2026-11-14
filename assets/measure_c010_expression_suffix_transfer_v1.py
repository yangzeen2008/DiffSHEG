"""One frozen E9 temporal suffix-response diagnostic; zero optimizer updates."""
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
RUN=ROOT/'logs/c010_expression_suffix_transfer_real_LAN_20261108_once_v1'
CONTEXT=ROOT/'logs/c010_expression_suffix_transfer_CPU_20261108_v1/plan.json'
WORK=ROOT/'.lan-runtime/expression_suffix_transfer_v1'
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


def main():
    import psutil
    me=psutil.Process()
    plan=json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(Path(sys.base_prefix).resolve()==Path(plan['runtime_base_prefix']).resolve() and sys.version_info[:3]==(3,9,13),'Exact issued private Python library base')
    require(plan['role']=='e9_cold_expression_suffix_transfer_readonly' and plan['maximum_root_calls']==2000,'Current role')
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
            require(str(p) in allowed or p==CONTEXT or p==WORK/'monitor_ready.json' or library or own,'Not a bound current input: '+str(p))
    sys.addaudithook(audit)
    started_calls=completed_calls=0
    model_flags_restored=None;loaded_flags=None
    model=hook=post_hook=draws=None;torch=np=None;host=flags_before=None;restored=None
    before_model=after_model=None;rows=[];states=[];error=None
    payload=None;sampler_proof=None;decoded_bank_members=[]
    trajectory_counts=dict(baseline_started=0,baseline_returned=0,suffix_started=0,suffix_returned=0)
    def trajectory_event(kind,done):trajectory_counts[kind+('_returned' if done else '_started')]+=1
    active_stage='preflight';active_input=None;error_filename=None;error_type=None
    max_rss=0;alloc_peak=reserved_peak=0
    def check():
        nonlocal max_rss,alloc_peak,reserved_peak
        require(time.monotonic()-START<plan['remaining_wall_seconds'],'270-second role deadline')
        max_rss=max(max_rss,me.memory_info().rss)
        require(max_rss<=16<<30,'16GiB role RSS')
        require(not me.children(recursive=True),'No descendant process')
        require(sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=16<<20,'16MiB scalar/source output')
        if torch is not None and torch.cuda.is_initialized():
            alloc_peak=max(alloc_peak,torch.cuda.max_memory_allocated())
            reserved_peak=max(reserved_peak,torch.cuda.max_memory_reserved())
            require(alloc_peak<=10<<30 and reserved_peak<=11<<30,'Original CUDA10/11GiB')
    try:
        active_stage='owner_attach'
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START<10,'Owner attach10-second bound');time.sleep(.02)
        attached=json.loads((WORK/'monitor_ready.json').read_text())
        require(attached['nonce']==plan['nonce'] and attached['pid']==identity['pid'],'Exact owner attach')
        check()
        save('preflight_cpu.json',dict(available_RAM_bytes=psutil.virtual_memory().available,available_disk_bytes=psutil.disk_usage(str(ROOT)).free))
        require(psutil.virtual_memory().available>=16<<30,'Original model RAM admission')
        require(psutil.disk_usage(str(ROOT)).free>=48<<30,'Original model disk admission')
        for b in plan['input_bindings']:
            active_stage='input_binding';active_input=b['path']
            p=Path(b['path']);require(p.resolve()==p and p.stat().st_size==b['bytes'],'Exact input path/size')
            require(digest_file(p)==b['sha256'],'Input SHA: '+str(p))
        require(plan['carried_total_seconds']==0 and plan['remaining_wall_seconds']==270 and plan['owner_wall_seconds']==300,'Fresh270/300 worker/owner budget')
        active_stage='source_install';active_input=None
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
        from scipy.fft import dct
        from scipy.spatial.transform import Rotation
        require(torch.cuda.is_available(),'Original CUDA device')
        torch.cuda.set_device(0)
        gpu_free=torch.cuda.mem_get_info()[0]
        save('preflight_GPU.json',dict(free_GPU_bytes=gpu_free,required_bytes=10240*1024**2))
        require(gpu_free>=10240*1024**2,'Original 10240MiB free GPU admission')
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
        def forbidden(*args,**kwargs):raise RuntimeError('Forbidden optimizer/backward/checkpoint-save')
        torch.optim.Optimizer.__init__=forbidden;torch.autograd.grad=forbidden;torch.autograd.backward=forbidden;torch.Tensor.backward=forbidden;torch.save=forbidden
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
                require(p.grad is None,'No parameter gradient populated')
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
        # Compile current source-only adapters after their exact SHA checks.
        helper_ns={'__name__':'current_suffix_helper'}
        exec(compile(Path(plan['sampler_helper_source']).read_text(encoding='utf-8'),'current_suffix_helper','exec'),helper_ns)
        flow_source=(dest/'models/flow_matching.py').read_text(encoding='utf-8')
        sampler,sampler_proof=helper_ns['compile_sampler'](flow_source,torch,normalize_prefix_condition)
        require(sampler_proof['original_RK4_loop_AST_sha256']==plan['original_RK4_loop_AST_sha256'],'Exact original RK4 math')
        require(cfg['fm_solver']=='rk4' and cfg['fm_sample_steps']==50 and cfg['fm_transition_blend']==0 and cfg['fm_rotation_speed_limit_deg']==cfg['fm_rotation_smoothing_strength']==0,'Frozen original inference configuration')
        require(torch.get_default_dtype()==torch.float32,'Original default time dtype')
        readout_ns={'__name__':'current_suffix_readout'}
        exec(compile(Path(plan['readout_source']).read_text(encoding='utf-8'),'current_suffix_readout','exec'),readout_ns)
        active_stage='training_bank';active_input=plan['training_bank']
        with np.load(plan['training_bank'],allow_pickle=False) as z:
            def member(key):
                require(key in ('indices','aud_feat','pretrain_aud_feat','id','aa_mean','aa_std','face_mean','face_std'),'No GT motion/other bank payload')
                decoded_bank_members.append(key);return z[key]
            indices=member('indices').tolist();require(len(indices)==len(set(indices)),'Unique train bank indices')
            take=[indices.index(case['cache_index']) for case in plan['cases']]
            bank={k:member(k)[take].copy() for k in ('aud_feat','pretrain_aud_feat','id')}
            stats={k:member(k).copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
        for k in ('aud_feat','pretrain_aud_feat'):
            require(bank[k].shape[0]==2 and bank[k].dtype==np.float32 and np.isfinite(bank[k]).all(),'Finite original conditional inputs')
        require([int(v) for v in bank['id'].reshape(-1)]==[c['speaker_bank_value'] for c in plan['cases']],'Exact speakers')
        stats_hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in stats.items()}
        require(stats_hashes==plan['stats_content_hashes'],'Original stats content')
        def before_call(module,args):
            nonlocal started_calls
            check();require(started_calls<2000,'2000 roots maximum');started_calls+=1
        def after_call(module,args,output):
            nonlocal completed_calls
            completed_calls+=1;check()
        hook=model.register_forward_pre_hook(before_call);post_hook=model.register_forward_hook(after_call)

        active_stage='expression_suffix_transfer';active_input=None
        payload=readout_ns['run_readout'](plan,torch,np,dct,Rotation,model,opt,bank,stats,normalize_prefix_condition,sampler,rng_hash,check,lambda:(started_calls,completed_calls),trajectory_event)
        rows=payload['rows'];states=payload['states']
        hook.remove();hook=None;post_hook.remove();post_hook=None
        require(started_calls==completed_calls==2000 and len(states)==2,'Exactly2000 complete original roots')
        require(trajectory_counts==dict(baseline_started=2,baseline_returned=2,suffix_started=16,suffix_returned=16),'Complete independent trajectory counters')
        after_model=nested_hash(model.state_dict())
        require(after_model==before_model and all(p.grad is None and not p.requires_grad for p in model.parameters()),'E9 parameters/buffers/gradients unchanged')
        check()
        save('measurements.json',dict(payload=payload,sampler_proof=sampler_proof,stats_content_hashes=stats_hashes,model_state_sha256=before_model,no_quality_gate_run=True))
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
        if model is not None and loaded_flags is not None:
            try:
                if before_model is not None:
                    after_model=nested_hash(model.state_dict())
                    require(after_model==before_model,'E9 state preserved at cleanup')
                restore_model_flags();model_flags_restored=model_flags()==loaded_flags
                require(model_flags_restored,'Actual module/requires_grad flags restored')
            except BaseException as exc:cleanup.append(repr(exc))
        model=None;bank=stats=None;gc.collect()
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
        report=dict(status='COMPLETE_E9_EXPRESSION_SUFFIX_TRANSFER_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',
            error=error,error_type=error_type,error_filename=error_filename,error_stage=active_stage if error else None,active_input=active_input if error else None,cleanup_errors=cleanup,identity=identity,nonce=plan['nonce'],
            root_calls_started=started_calls,root_calls_completed=completed_calls,
            original_model_before_sha256=before_model,original_model_after_sha256=after_model,
            state_restoration=restored,model_flags_restored=model_flags_restored,optimizer_constructed=False,VJP=0,updates=0,sampling_calls=trajectory_counts,quality_scores=0,GT_motion_array_payload_reads=0,decoded_bank_members=decoded_bank_members,
            strong_relative_transmission_supported=payload['strong_relative_transmission_supported'] if payload is not None else None,
            rows=len(rows),max_observed_rss_bytes=max_rss,CUDA_allocated_peak=alloc_peak,CUDA_reserved_peak=reserved_peak,
            elapsed_seconds=time.monotonic()-START,carried_total_seconds=plan['carried_total_seconds'],remaining_wall_seconds_at_issue=plan['remaining_wall_seconds'],historical_neural_final_host_rng_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json',report)
    if error:raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,root_calls=completed_calls)),flush=True)


if __name__=='__main__':main()
