"""Prepare/run a separate bounded zero-update acceptance of the new wiring.

Preparation is metadata/source only. Run mode is a single independent attempt,
not a training admission. Worker never calls RealBackend.run or trainer.update.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102'
RUN = ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102'
REAL = ROOT/'logs/c010_auxiliary_bundle_real_backend_CPU_20261102'
sys.path.insert(0, str(ROOT))


def require(ok,message):
    if not ok: raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def binding(path):
    p=Path(path).resolve(); h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def checked(b):
    require(binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Bound input changed: '+b['path'])
    return Path(b['path'])


def save(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def prepare():
    require(not PREP.exists(),'Preserve existing preparation')
    old=read(REAL/'final_handoff_v1.json')
    spec=read(REAL/'disabled_wiring_spec_v1.json')
    for b in old['artifacts']+old['protected_unchanged']:checked(b)
    require(spec['training_authorized'] is False and spec['owner_budget'] is None,'Real training stays closed')
    recovery=read(ROOT/'logs/c010_e095_input_recovery_20261024/current_handoff_and_result_v1.json')
    protocol=read(checked(spec['original_protocol']))
    stats=[]
    for name in ('axis_angle_mean.npy','axis_angle_std.npy','facial52/json_mean.npy','facial52/json_std.npy'):
        tail='/val/'+name
        old_b=next(x for x in recovery['input_bindings'] if x['path'].replace('\\','/').endswith(tail))
        train_rel=old_b['path'].replace('/val/','/train/')
        require(protocol['cache_bindings'][train_rel]==old_b['sha256'],'Recorded train/val statistics differ')
        stats.append(dict(path=str(ROOT/train_rel),bytes=old_b['bytes'],sha256=old_b['sha256']))
    for p in (Path(__file__),ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'):
        compile(ast.parse(p.read_text(encoding='utf-8')),str(p),'exec')
    PREP.mkdir()
    plan=dict(schema='c010_auxiliary_bundle_zero_acceptance_v1',status='PREPARED_NOT_RUN',workspace=str(ROOT),output=str(RUN),
        training_authorized=False,real_training_entry_enabled=False,automatic_retry=False,
        limits=dict(owner_seconds=180,worker_seconds=150,cleanup_seconds=10,host_rss_bytes=8<<30,cuda_allocated_bytes=4<<30,
                    cuda_reserved_bytes=5<<30,minimum_host_available_bytes=8<<30,minimum_GPU_free_bytes=6<<30,
                    maximum_model_forwards=2,maximum_loss_graphs=2,maximum_optimizer_steps=0,maximum_backward_calls=0,
                    maximum_sampler_calls=0,maximum_score_calls=0,maximum_checkpoint_writes=0),
        scope=dict(arms=['A_nine','B_four'],cache_index=0,batch=1,epoch=10,seed=730925,model_mode='train',
                   value_equality='exact',uses_original_GT_bridge=True,loss_values_only=True,
                   existing_opened_val_banks_decoded=True,full_panel_evaluated=False),
        backend_spec=binding(REAL/'disabled_wiring_spec_v1.json'),
        backend_source=binding(ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'),entry_source=binding(Path(__file__)),
        preparation_source=binding(ROOT/'utils/c010_auxiliary_bundle_prepare_v1.py'),statistics=stats,
        protected_unchanged=old['protected_unchanged'],owner_launched=False,
        forbidden=['RealBackend.run','trainer.update','trainer.train','optimizer.step','backward','autograd.grad',
                   'sample','sample_with_inpaint','metric_producer','checkpoint_save'],
        interpretation='Restoration/wiring acceptance only, no optimization or scientific training-vs-objective conclusion.')
    save(PREP/'plan_v1.json',plan)
    save(PREP/'static_review_v1.json',dict(status='STATIC_PREPARATION_ONLY',entry_compiled=True,backend_compiled=True,
        plan_binding=binding(PREP/'plan_v1.json'),new_synthetic_tests=0,old_tests_rerun=False,
        statistics_payloads_opened=False,weight_or_bank_payloads_opened=False,models_imported=False,
        model_calls=0,loss_graphs=0,backward_calls=0,optimizer_steps=0,sampler_calls=0,score_calls=0,
        worker_started=False,owner_started=False,training_authorized=False))
    print('PREPARED_NOT_RUN: zero-update owner/worker, numerical limits and closed-training bindings saved')


def _gpu_free():
    r=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
    require(r.returncode==0,'GPU metadata query unavailable')
    values=[int(x.strip()) for x in r.stdout.splitlines() if x.strip()]
    require(len(values)==1,'Single physical GPU required for this fixed acceptance')
    return values[0]*(1<<20)


def owner():
    started=time.monotonic()
    import psutil
    plan=read(PREP/'plan_v1.json'); review=read(PREP/'static_review_v1.json')
    require(review['status']=='STATIC_PREPARATION_ONLY','CPU preparation required')
    checked(review['plan_binding'])
    for k in ('entry_source','backend_source','preparation_source','backend_spec'):checked(plan[k])
    for b in plan['protected_unchanged']:checked(b)
    limits=plan['limits']
    require(psutil.virtual_memory().available>=limits['minimum_host_available_bytes'],'Insufficient host reserve')
    require(_gpu_free()>=limits['minimum_GPU_free_bytes'],'Insufficient GPU reserve')
    require(not RUN.exists(),'One real acceptance attempt only; never overwrite/retry')
    RUN.mkdir(); nonce=secrets.token_hex(24)
    process=psutil.Process()
    token=dict(pid=process.pid,create_time=process.create_time(),nonce=nonce,plan=binding(PREP/'plan_v1.json'))
    save(RUN/'owner_token_v1.json',token)
    env=dict(os.environ,C010_ZERO_ACCEPTANCE_NONCE=nonce,CUDA_VISIBLE_DEVICES='0',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    child=None; known={}; error=None
    try:
        command=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--action','worker']
        with (RUN/'worker_output_v1.txt').open('x',encoding='utf-8') as f:
            child=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while child.poll() is None:
                try:
                    child_process=psutil.Process(child.pid)
                    descendants=child_process.children(recursive=True)+[child_process]
                except psutil.NoSuchProcess:
                    if child.poll() is not None:break
                    raise
                for p in descendants:
                    try:known[p.pid]=p.create_time()
                    except psutil.NoSuchProcess:pass
                rss=0
                for pid,ctime in list(known.items()):
                    try:
                        p=psutil.Process(pid)
                        if p.create_time()==ctime:rss+=p.memory_info().rss
                    except psutil.NoSuchProcess:pass
                require(time.monotonic()-started<limits['owner_seconds']-limits['cleanup_seconds'],'Owner execution deadline reserves cleanup')
                require(rss<=limits['host_rss_bytes'],'Owner process-tree RSS cap')
                require(not (RUN/'STOP_REQUESTED').exists(),'Manual stop requested')
                time.sleep(.2)
            require(child.returncode==0,'Worker ended without PASS; no retry')
        result=read(RUN/'worker_result_v1.json')
        require(result['status']=='PASS_REAL_ZERO_UPDATE_RESTORATION_WIRING_ONLY','Worker acceptance failed')
        require(result['actual']['model_forwards']==2 and result['actual']['optimizer_steps']==0,'Fixed zero-update accounting')
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
        if not (RUN/'STOP_REQUESTED').exists():save(RUN/'STOP_REQUESTED',dict(reason=error))
        raise
    finally:
        # Only descendants discovered beneath this child, with matching creation times.
        if child is not None:
            for pid,ctime in reversed(list(known.items())):
                try:
                    p=psutil.Process(pid)
                    if p.create_time()==ctime and p.is_running():p.kill()
                except psutil.NoSuchProcess:pass
            if child.poll() is None:child.kill()
            child.wait(timeout=limits['cleanup_seconds'])
        preserved=[]
        for b in plan['protected_unchanged']:checked(b);preserved.append(b)
        save(RUN/'owner_result_v1.json',dict(status='STOP_NO_RETRY' if error else 'OWNER_CLOSED_ZERO_UPDATE_ONLY',error=error,
              elapsed_seconds=time.monotonic()-started,child_returncode=None if child is None else child.returncode,
              owned_processes=known,protected_unchanged=preserved,training_authorized=False,queue_created=False))


def worker():
    import psutil
    from contextlib import ExitStack
    from unittest.mock import patch
    plan=read(PREP/'plan_v1.json'); token=read(RUN/'owner_token_v1.json')
    checked(token['plan'])
    parent=psutil.Process(token['pid'])
    require(token['pid'] in [p.pid for p in psutil.Process().parents()] and parent.create_time()==token['create_time']
            and os.environ.get('C010_ZERO_ACCEPTANCE_NONCE')==token['nonce'],'Live original owner ancestry/token required')
    require(plan['training_authorized'] is False,'Zero-update scope cannot admit training')
    for k in ('entry_source','backend_source','preparation_source','backend_spec'):checked(plan[k])
    spec=read(checked(plan['backend_spec'])); started=time.monotonic(); limits=plan['limits']
    payloads=[spec[k] for k in ('parent','generation_features','loss_labels')]+plan['statistics']
    allowed_payloads={os.path.normcase(str(Path(b['path']).resolve())) for b in payloads}
    payload_opens=[]; counters=dict(model_forwards=0,loss_graphs=0,optimizer_steps=0,backward_calls=0,
                                  sampler_calls=0,score_calls=0,checkpoint_writes=0,forbidden_attempts=0)
    def audit(event,args):
        if event.startswith(('socket.connect','socket.getaddrinfo','urllib.Request')):
            raise RuntimeError('Acceptance does not download or access network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve(); mode=args[1]; flags=args[2]
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:require(p.is_relative_to(RUN),'Writes restricted to owned acceptance directory')
            key=os.path.normcase(str(p))
            require('sealed' not in key,'No sealed files')
            if p.suffix.lower() in ('.npy','.npz','.tar','.pt','.pth','.ckpt','.mdb','.bvh','.rng'):
                require(key in allowed_payloads,'Unselected payload access: '+str(p))
                require(not writing,'Real payload files are read-only')
                payload_opens.append(str(p))
    sys.addaudithook(audit)
    result=dict(status='STOP_BEFORE_COMPLETION',actual=counters)
    backend=None; host=None; flags=None
    try:
        import numpy as np
        import torch
        from utils import c010_auxiliary_bundle_real_backend_v1 as B
        from utils import c010_auxiliary_bundle_prepare_v1 as C

        class ZeroOnlyBackend(B.RealBackend):
            def run(self,*a,**kw):raise RuntimeError('Training backend run forbidden in acceptance')
            def _train_arm(self,*a,**kw):raise RuntimeError('Training stage forbidden in acceptance')
            def _generate(self,*a,**kw):raise RuntimeError('Generation forbidden in acceptance')
            def _score_cpu(self,*a,**kw):raise RuntimeError('Scoring forbidden in acceptance')
            def _scoring_bundles(self,*a,**kw):raise RuntimeError('Score-input stage forbidden in acceptance')
            def _clean_checkpoint(self,*a,**kw):raise RuntimeError('Checkpoint save forbidden in acceptance')
            def _check(self):
                require(time.monotonic()-started<limits['worker_seconds'],'Worker wall deadline')
                require(parent.is_running() and parent.create_time()==token['create_time'],'Original owner is alive')
                require(not (RUN/'STOP_REQUESTED').exists(),'Owner stop')
                require(psutil.Process().memory_info().rss<=limits['host_rss_bytes'],'Worker RSS cap')
                require(torch.cuda.max_memory_allocated(self.device)<=limits['cuda_allocated_bytes']
                        and torch.cuda.max_memory_reserved(self.device)<=limits['cuda_reserved_bytes'],'Worker CUDA cap')
                require(counters['model_forwards']<=2 and counters['loss_graphs']<=2,'Exact acceptance query cap')
        backend=ZeroOnlyBackend(spec);backend.out=RUN;backend.started=started
        backend.np,backend.torch=np,torch;backend.device=torch.device('cuda:0')
        require(torch.cuda.is_available(),'CUDA unavailable')
        host=backend._rng()
        flags=dict(threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
                   warn=torch.is_deterministic_algorithms_warn_only_enabled(),benchmark=torch.backends.cudnn.benchmark,
                   cudnn_deterministic=torch.backends.cudnn.deterministic,tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_tf32=torch.backends.cudnn.allow_tf32)
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        backend.cfg=read(checked(spec['original_config']))
        require(not backend.cfg.get('gradient_diagnostics_every',0),'No gradient diagnostics')
        backend._install_archive()

        def blocked(*args,**kwargs):
            counters['forbidden_attempts']+=1
            raise RuntimeError('Forbidden update/backward/sampler/checkpoint operation')
        with ExitStack() as stack:
            for name in ('update','train','save','step','clip_norm','generate_batch','test','test_arbitrary_len'):
                if hasattr(backend.Trainer,name):stack.enter_context(patch.object(backend.Trainer,name,blocked))
            stack.enter_context(patch.object(torch.optim.Adam,'step',blocked))
            stack.enter_context(patch.object(torch.autograd,'backward',blocked))
            stack.enter_context(patch.object(torch.autograd,'grad',blocked))
            stack.enter_context(patch.object(torch.Tensor,'backward',blocked))
            fm=sys.modules['models.flow_matching'].FlowMatching
            for name in ('sample','sample_with_inpaint'):stack.enter_context(patch.object(fm,name,blocked))
            # Raw train statistics have the same historical file digests as val.
            stat_arrays=[np.load(checked(b),allow_pickle=False) for b in plan['statistics']]
            aa_mean,aa_std,face_mean,face_std=stat_arrays
            with np.load(checked(spec['generation_features']),allow_pickle=False) as z:
                features=C.select_conditions({k:z[k].copy() for k in z.files},C.cases()[0]['id'])
            with np.load(checked(spec['loss_labels']),allow_pickle=False) as z:
                labels={k:z[k].copy() for k in z.files}
            require(set(labels)==C.LABEL_KEYS,'Exact existing label bank')
            require(np.array_equal(labels['aa_mean'],aa_mean) and np.array_equal(labels['aa_std'],np.maximum(aa_std,.01))
                    and np.array_equal(labels['face_mean'],face_mean) and np.array_equal(labels['face_std'],face_std),'Label/train statistics identity')
            positions=np.flatnonzero(labels['indices']==0);require(positions.size==1,'Exactly the fixed opened index0')
            target=labels['target'][positions].copy();semantic=labels['sem'][positions].copy();del labels
            require(target.shape==(1,34,192) and semantic.shape==(1,34),'One real loss probe window')
            backend.dataset=types.SimpleNamespace(mean_pose_axis_angle=aa_mean,std_pose_axis_angle=aa_std)
            rows=[];observed=[]
            original_selector=C.select_backward_scalar
            def selector(terms,total,arm):
                chosen=original_selector(terms,total,arm)
                observed.append(dict(arm=arm,selected_is_original=chosen is total,
                    original_total=float(total.detach()),selected_total=float(chosen.detach()),
                    terms={k:float(v.detach()) for k,v in terms.items()}))
                return chosen
            stack.enter_context(patch.object(C,'select_backward_scalar',selector))

            def one_arm(arm):
                backend.phase='ZERO_RESTORE_'+arm;backend._check()
                restoration=backend._restore_parent(arm)
                t=backend.trainer;t.epoch=10
                roundtrip=backend._rng();rng_sha=backend._rng_hash()
                backend._seed(987654321);backend._restore_rng(roundtrip)
                require(backend._rng_hash()==rng_sha,'Actual RNG restore roundtrip')
                before_model=backend.nested_hash(t.encoder.state_dict())
                before_adam=backend.nested_hash(t.opt_encoder.state_dict())
                def count_forward(module,args):
                    counters['model_forwards']+=1;backend._check()
                hook=t.encoder.register_forward_pre_hook(count_forward)
                try:
                    backend._seed(730925);before_draws=backend._rng_hash()
                    t.in_sem=torch.from_numpy(semantic.copy()).to(backend.device)
                    t.forward([torch.from_numpy(features['aud_feat'][:1].copy()),torch.from_numpy(target.copy()),
                               t.one_hot(torch.from_numpy(features['id'][:1].copy()),t.opt.speaker_dim)],
                              add_cond={'pretrain_aud_feat':torch.from_numpy(features['pretrain_aud_feat'][:1].copy()).to(backend.device)},inpaint_dict={})
                    counters['loss_graphs']+=1;backend._check()
                    logs=t.backward_G()  # Original historical name computes losses only.
                    torch.cuda.synchronize(backend.device)
                    require(backend.nested_hash(t.encoder.state_dict())==before_model,'Model state mutated without update')
                    require(backend.nested_hash(t.opt_encoder.state_dict())==before_adam,'Adam state mutated without update')
                    require(all(p.grad is None for p in t.encoder.parameters()),'Gradient buffers must remain empty')
                    require({int(v['step']) for v in t.opt_encoder.state.values()}=={1510},'No optimizer update')
                    return dict(arm=arm,restore=restoration,rng_roundtrip=True,before_draws=before_draws,
                        after_draws=backend._rng_hash(),logs=logs,model_unchanged=True,Adam_unchanged=True,grad_buffers_empty=True)
                finally:
                    hook.remove();backend._release_trainer()
            for arm in C.ARMS:rows.append(one_arm(arm))
            for field in ('model','parent_adam','trainable_layout','rng_after_restore'):
                require(rows[0]['restore'][field]==rows[1]['restore'][field],'Paired actual restore '+field)
            require(rows[0]['before_draws']==rows[1]['before_draws'] and rows[0]['after_draws']==rows[1]['after_draws'],'Paired actual RNG draw stream')
            require(len(observed)==2 and observed[0]['selected_is_original'] and not observed[1]['selected_is_original'],'Actual selector object routing')
            require(observed[0]['terms']==observed[1]['terms'] and observed[0]['original_total']==observed[1]['original_total'],'Actual matched nine-term values')
            require(counters['model_forwards']==counters['loss_graphs']==2 and counters['forbidden_attempts']==0,'Exact zero-update invocation accounting')
            result=dict(status='PASS_REAL_ZERO_UPDATE_RESTORATION_WIRING_ONLY',rows=rows,selector_observations=observed,
                        actual=counters,real_training_authorized=False,quality_admission='NOT_EVALUATED',
                        real_gradient_connectivity_proved=False,checkpoint_replay_proved=False)
    except BaseException as exc:
        result.update(status='STOP_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        if backend is not None:
            backend._release_trainer()
            if host is not None:backend._restore_rng(host)
            if flags is not None:
                torch.set_num_threads(flags['threads']);torch.use_deterministic_algorithms(flags['deterministic'],warn_only=flags['warn'])
                torch.backends.cudnn.benchmark=flags['benchmark'];torch.backends.cudnn.deterministic=flags['cudnn_deterministic']
                torch.backends.cuda.matmul.allow_tf32=flags['tf32'];torch.backends.cudnn.allow_tf32=flags['cudnn_tf32']
            if hasattr(backend,'old_utils_path'):sys.modules['utils'].__path__=backend.old_utils_path
            if hasattr(backend,'archive_path') and backend.archive_path in sys.path:sys.path.remove(backend.archive_path)
        result.update(payload_files_opened=sorted(set(payload_opens)),elapsed_seconds=time.monotonic()-started,
                      plan_binding=token['plan'],worker_pid=os.getpid(),training_authorized=False,queue_created=False)
        save(RUN/'worker_result_v1.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=('prepare','run','worker'),default='prepare')
    action=p.parse_args().action
    {'prepare':prepare,'run':owner,'worker':worker}[action]()
