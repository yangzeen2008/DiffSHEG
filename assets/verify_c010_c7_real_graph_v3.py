"""One C7 real-parent/one-batch/one-VJP diagnostic, never a training entry.

Uses the derived restore selector and bound archived numerical methods in a
separate diagnostic harness. No training owner/Context or gate is enabled.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PLAN = ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1/source_chain_blueprint_final_v1.json'
OUT = ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v3'
BANK = ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/training_bank_v1.npz'
LIMITS = dict(worker_seconds=180, owner_seconds=240, model_calls=1, batch=16, VJPs=1,
    updates=0, minimum_GPU_free_MiB=10240, minimum_host_available_bytes=16 << 30,
    host_RSS_bytes=12 << 30, cuda_allocated_bytes=8 << 30, cuda_reserved_bytes=9 << 30)


def bind(path):
    p=Path(path); h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1 << 20), b''): h.update(block)
    return dict(path=str(p.resolve()), bytes=p.stat().st_size, sha256=h.hexdigest())


def save(name, value):
    with (OUT/name).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')


def preflight():
    import psutil
    q=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True, timeout=3,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    assert len(q.stdout.splitlines()) == 1
    observed=dict(GPU_free_MiB=int(q.stdout.strip()), host_available_bytes=psutil.virtual_memory().available,
                  disk_free_bytes=psutil.disk_usage(str(ROOT)).free)
    assert observed['GPU_free_MiB'] >= LIMITS['minimum_GPU_free_MiB'], 'Original 10GiB GPU admission floor'
    assert observed['host_available_bytes'] >= LIMITS['minimum_host_available_bytes'], 'Host admission floor'
    assert observed['disk_free_bytes'] >= 40 << 30, 'Disk admission floor'
    return observed


def worker():
    import psutil
    from types import SimpleNamespace
    from unittest.mock import patch
    from assets import c010_c7_training_backend_v1 as T
    from assets import c010_c7_execution_backend_v1 as E
    from assets import c010_c7_archive_namespace_v1 as N
    from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO
    B=T.B
    plan=json.loads(PLAN.read_text(encoding='utf-8')); spec=plan['backend_spec']
    state=dict(status='C7_REAL_GRAPH_DIAGNOSTIC_RUNNING', model_calls=0, VJPs=0, updates=0,
        optimizer_step_attempts=0, trainer_update_attempts=0, forbidden_attempts=[], failure=None,
        model_unchanged=None, optimizer_unchanged=None, RNG_restored=None, gradients_unwritten=None,
        no_training_entry_enabled=True, no_quality_evaluation=True, source_plan_binding=bind(PLAN))
    started=time.monotonic(); backend=None; saved_rng=None; torch=None; state_guard=None
    try:
        state['resource_preflight']=preflight()
        # Reproduce the new C7 namespace incompatibility before any model IO.
        loaded={n for n in sys.modules if n=='utils' or n.startswith('utils.')}
        old_allowed={'utils','utils.c010_auxiliary_bundle_prepare_v1',B.__name__}
        state['old_loader_rejects_C7_helpers']=sorted(loaded-old_allowed)
        assert state['old_loader_rejects_C7_helpers']
        N.checked_helpers(); N.loader_method()
        sys.modules['utils.c7_forbidden_fixture']=SimpleNamespace(__file__='not_a_real_helper')
        try:
            try: N.checked_helpers()
            except ValueError: state['unknown_helper_rejected']=True
            else: raise AssertionError('Unknown helper accepted')
        finally: del sys.modules['utils.c7_forbidden_fixture']
        allowed=[spec['parent']['path'],str(BANK),spec['source_archive']['path']]
        allowed += [r['path'] for r in plan['io_manifest_template']['read_only_files']
                    if Path(r['path']).suffix=='.npy']
        policy=OwnedDependencyIO(OUT, payload_allowlist=allowed); policy.install()

        def audit_guard(event,args):
            if event.startswith(('subprocess.','os.system')): raise PermissionError('No diagnostic descendants')
            if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
                p=Path(os.fsdecode(args[0])).resolve()
                if p.suffix in ('.npz','.tar','.pt','.pth','.ckpt','.mdb','.lmdb','.bvh','.rng','.npy'):
                    assert str(p) in {str(Path(v).resolve()) for v in allowed}, 'No unbound numerical payload'
        sys.addaudithook(audit_guard)
        import numpy as np
        import torch as torch_module
        torch=torch_module
        assert torch.cuda.is_available() and torch.get_default_dtype()==torch.float32
        assert torch.cuda.mem_get_info()[0] >= 10 << 30
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        methods,_=T.derived_methods()

        class Diagnostic(B.RealBackend):
            _options=methods['options']
            _install_archive=N.install_archive

            def _check(self):
                assert time.monotonic()-started < LIMITS['worker_seconds'], 'Diagnostic deadline'
                assert not (OUT/'STOP_REQUESTED').exists(), 'Diagnostic stopped'
                assert psutil.Process().memory_info().rss <= LIMITS['host_RSS_bytes'], 'Host RSS cap'
                if torch.cuda.is_initialized():
                    assert torch.cuda.max_memory_allocated() <= LIMITS['cuda_allocated_bytes'], 'CUDA allocation cap'
                    assert torch.cuda.max_memory_reserved() <= LIMITS['cuda_reserved_bytes'], 'CUDA reservation cap'
                assert self.model_calls <= 1 and self.completed_updates == self.update_attempts == 0

            def _event(self,*args,**kwargs): pass
            def run(self,*args,**kwargs): raise RuntimeError('Diagnostic has no training entry')
            def _train_arm(self,*args,**kwargs): raise RuntimeError('Diagnostic forbids training loop')
            def _clean_checkpoint(self,*args,**kwargs): raise RuntimeError('Diagnostic forbids checkpoint')

        backend=Diagnostic(spec); backend.out=OUT; backend.started=started
        backend.torch,backend.np=torch,np; backend.device=torch.device('cuda:0')
        backend.cfg=json.loads(B.read_bound(spec['original_config']).read_text(encoding='utf-8'))
        assert (backend.cfg['batch_size'],backend.cfg['grad_accum_steps'])==(128,2)
        backend._install_archive()
        stat_root=Path(spec['cache_root'])/'train'
        for r in plan['io_manifest_template']['read_only_files']:
            if Path(r['path']).suffix=='.npy': B.read_bound(r)
        backend.dataset=SimpleNamespace(mean_pose_axis_angle=np.load(stat_root/'axis_angle_mean.npy'),
            std_pose_axis_angle=np.load(stat_root/'axis_angle_std.npy'))

        def forbidden(kind):
            def deny(*args,**kwargs):
                state['forbidden_attempts'].append(kind)
                if kind=='optimizer_step': state['optimizer_step_attempts']+=1
                if kind=='trainer_update': state['trainer_update_attempts']+=1
                raise RuntimeError('Forbidden zero-update diagnostic operation: '+kind)
            return deny

        original_grad=torch.autograd.grad
        def single_grad(*args,**kwargs):
            state['VJPs']+=1; assert state['VJPs']==1, 'One real VJP only'
            return original_grad(*args,**kwargs)

        with patch.object(torch.optim.Adam,'step',forbidden('optimizer_step')), \
             patch.object(backend.Trainer,'update',forbidden('trainer_update')), \
             patch.object(backend.Trainer,'step',forbidden('trainer_step')), \
             patch.object(backend.Trainer,'save',forbidden('trainer_save')), \
             patch.object(torch,'save',forbidden('torch_save')), \
             patch.object(torch.Tensor,'backward',forbidden('tensor_backward')), \
             patch.object(torch.autograd,'backward',forbidden('backward')), \
             patch.object(torch.autograd,'grad',single_grad):
            restoration=methods['restore'](backend,T.ARM)
            state['restoration']=restoration
            assert all(restoration[k]==v for k,v in T.REFERENCE_RESTORE_ANCHOR.items()), 'C7 restore anchor'
            trainer=backend.trainer
            before=dict(model=backend.nested_hash(trainer.encoder.state_dict()),
                optimizer=backend.nested_hash(trainer.opt_encoder.state_dict()), RNG=backend._rng_hash())
            saved_rng=backend._rng()
            from assets.c010_c7_readonly_training_state_v1 import ReadonlyTrainingState
            state_guard=ReadonlyTrainingState(trainer.encoder,torch,backend.nested_hash,
                expected_batch_norm_names=('encoder_exp.hubert_encoder.1','encoder_ges.hubert_encoder.1'))
            expected_bank=next(r for r in plan['io_manifest_template']['read_only_files'] if Path(r['path'])==BANK)
            B.read_bound(expected_bank)
            with np.load(BANK,allow_pickle=False) as bank:
                data={name:bank[name][:16].copy() for name in ('motion','aud_feat','pretrain_aud_feat','id','sem','indices')}
            assert data['motion'].shape==(16,34,192) and data['sem'].shape==(16,34)
            state['training_indices']=data['indices'].tolist()
            trainer.epoch=10
            backend._seed(720925+10*1000)
            trainer.in_sem=torch.from_numpy(data['sem']).to(backend.device)
            trainer.forward([torch.from_numpy(data['aud_feat']),torch.from_numpy(data['motion']),
                trainer.one_hot(torch.from_numpy(data['id']),trainer.opt.speaker_dim)],
                add_cond={'pretrain_aud_feat':torch.from_numpy(data['pretrain_aud_feat']).to(backend.device)},inpaint_dict={})
            logs=trainer.backward_G()  # Original name computes losses only; no backward.
            terms=trainer.loss_terms; chosen=trainer.final_loss
            assert set(terms)==set(T.B.C.ORIGINAL_TERMS) and all(v.isfinite().item() for v in terms.values())
            selected=terms[T.C7.C7_TERMS[0]]
            for key in T.C7.C7_TERMS[1:]: selected=selected+terms[key]
            assert torch.equal(chosen,selected)
            params=tuple(trainer.encoder.parameters())
            grads=torch.autograd.grad(chosen,tuple(terms.values())+params,allow_unused=True)
            adjoints={}
            for (key,value),grad in zip(terms.items(),grads[:9]):
                if key in T.C7.C7_TERMS:
                    assert grad is not None and torch.equal(grad,torch.ones_like(value)), key
                else: assert grad is None or not grad.any().item(), key
                adjoints[key]=None if grad is None else float(grad)
            parameter_grads=grads[9:]
            assert all(g is None or g.isfinite().all().item() for g in parameter_grads)
            norm2=sum(float(g.detach().double().square().sum()) for g in parameter_grads if g is not None)
            assert norm2>0
            del grads,parameter_grads
            torch.cuda.synchronize(); backend._check()
            state['model_state_before_buffer_restore_unchanged']=backend.nested_hash(trainer.encoder.state_dict())==before['model']
            state['buffer_transaction']=state_guard.finish()
            state.update(model_calls=backend.model_calls, loss_logs=logs, term_adjoints=adjoints,
                parameter_gradient_L2=norm2**.5, selected_terms=list(T.C7.C7_TERMS),
                excluded_terms=list(T.C7.EXCLUDED_TERMS), batch=16,
                model_unchanged=backend.nested_hash(trainer.encoder.state_dict())==before['model'],
                optimizer_unchanged=backend.nested_hash(trainer.opt_encoder.state_dict())==before['optimizer'],
                gradients_unwritten=all(p.grad is None for p in params),
                RNG_consumed_by_graph=backend._rng_hash()!=before['RNG'])
            backend._restore_rng(saved_rng)
            state['RNG_restored']=backend._rng_hash()==before['RNG']; saved_rng=None
            assert all(state[k] is True for k in ('model_unchanged','optimizer_unchanged','gradients_unwritten','RNG_restored'))
            assert state['model_calls']==state['VJPs']==1 and not state['forbidden_attempts']
            state['status']='C7_REAL_RESTORE_AND_ONE_BATCH_GRAPH_PASS_ZERO_UPDATE_NOT_QUALITY'
        state['payload_files_opened']=sorted(set(policy.payload_opens))
    except BaseException as exc:
        state['failure']=dict(type=type(exc).__name__,message=str(exc))
        state['status']='C7_ZERO_UPDATE_DIAGNOSTIC_STOP_NO_AUTOMATIC_RETRY'
        raise
    finally:
        if backend is not None:
            if state_guard is not None and not state_guard.closed:
                try: state['buffer_transaction_on_exit']=state_guard.finish()
                except BaseException as exc:
                    state['buffer_cleanup_error']=dict(type=type(exc).__name__,message=str(exc),receipt=state_guard.receipt)
            state['model_calls']=backend.model_calls
            if saved_rng is not None:
                backend._restore_rng(saved_rng)
            if backend.training_hook is not None: backend.training_hook.remove(); backend.training_hook=None
        state.update(elapsed_seconds=time.monotonic()-started, execution_ready=False,
            peak_CUDA_allocated_bytes=None if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_CUDA_reserved_bytes=None if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved(),
            process_RSS_bytes=psutil.Process().memory_info().rss)
        save('worker_result_v1.json',state)


def main():
    import psutil
    OUT.mkdir(exist_ok=False)
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    frozen=[bind(PLAN)]+[bind(r['path']) for r in plan['runtime_source_bindings']]
    save('scope_v1.json',dict(status='ONE_C7_REAL_GRAPH_ZERO_UPDATE_ONLY',limits=LIMITS,
        source_bindings=frozen, probe=bind(__file__), namespace_adapter=bind(ROOT/'assets/c010_c7_archive_namespace_v1.py'),
        buffer_state_guard_source=bind(ROOT/'assets/c010_c7_readonly_training_state_v1.py'),
        exposed_training_bank_only=True, full128_microbatch_or_training_loop_not_validated=True,
        generated_trajectories=0, quality_scores=0, automatic_retry=False, queue=[]))
    child=None; known={}; started=time.monotonic()
    try:
        observed=preflight(); save('resource_preflight_v1.json',observed)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        with (OUT/'worker_output_v1.txt').open('xb') as stream:
            child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__)),'--worker'],cwd=ROOT,
                env=env,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while child.poll() is None:
                assert time.monotonic()-started < LIMITS['owner_seconds'], 'Independent diagnostic deadline'
                try: tree=psutil.Process(child.pid).children(recursive=True)+[psutil.Process(child.pid)]
                except psutil.NoSuchProcess: tree=[]
                rss=0
                for p in tree:
                    try: known[p.pid]=p.create_time(); rss+=p.memory_info().rss
                    except psutil.NoSuchProcess: pass
                assert rss<=LIMITS['host_RSS_bytes'], 'Independent process-tree RSS cap'
                assert (OUT/'worker_output_v1.txt').stat().st_size<=1 << 20, 'Diagnostic stdout cap'
                time.sleep(.25)
        assert child.returncode==0, 'Zero-update worker stopped; inspect retained output'
        result=json.loads((OUT/'worker_result_v1.json').read_text(encoding='utf-8'))
        assert result['status']=='C7_REAL_RESTORE_AND_ONE_BATCH_GRAPH_PASS_ZERO_UPDATE_NOT_QUALITY'
        assert all(bind(r['path'])==r for r in frozen)
        save('completion_v1.json',dict(status=result['status'], model_calls=result['model_calls'],VJPs=result['VJPs'],
            updates=0,new_generation=0,new_quality_scores=0,source_bindings_unchanged=True,
            result_binding=bind(OUT/'worker_result_v1.json'),execution_ready=False,queue=[]))
        print(json.dumps(dict(status=result['status'],model_calls=1,VJPs=1,updates=0,execution_ready=False)))
    except BaseException as exc:
        save('failure_v1.json',dict(status='DIAGNOSTIC_STOP_NO_AUTOMATIC_RETRY',error_type=type(exc).__name__,error=str(exc)))
        raise
    finally:
        # No unrelated process is touched: only observed descendants with matching creation times.
        for pid,created in reversed(list(known.items())):
            try:
                p=psutil.Process(pid)
                if p.create_time()==created and p.is_running(): p.kill()
            except psutil.NoSuchProcess: pass
        if child is not None: child.wait(timeout=5)
        alive=[]
        for pid,created in known.items():
            try:
                p=psutil.Process(pid)
                if p.create_time()==created and p.is_running():
                    try: p.wait(timeout=5)
                    except psutil.TimeoutExpired: alive.append(pid)
            except psutil.NoSuchProcess: pass
        save('diagnostic_exit_v1.json',dict(all_recorded_processes_exited=not alive,remaining=alive,
                                          recorded_identities=known,actual_training_owner=False))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']: worker()
    else:
        assert not sys.argv[1:]
        main()
