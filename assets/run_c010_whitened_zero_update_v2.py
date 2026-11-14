"""Independent owned-process GPU parity probe: eight fields, one VJP, zero steps.

Default disabled. Preparation reads metadata/cache, never labels/E9 weights.
Original CPU connector tests are not rerun. Real launches need a separate bound
single-attempt zero-update scope; no optimizer, learning or retry implementation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_ce_live_outputs import LiveResourceGuard

OUT=ROOT/'logs/c010_whitened_zero_runtime_v2_20261025'
DEFAULT=OUT/'disabled_protocol_v1.json'
TRAIN=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z/enabled_protocol_v1.json'
BASELINE=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z/actual_run/worker_result_v1.json'
HANDOFF=ROOT/'logs/c010_C32_whitened_original_connector_20261025/connector_handoff_v1.json'
LIMITS=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_scoring_seconds=60,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=8<<20)


def read(path):
    path=Path(path);require(path.stat().st_size<=8<<20,'Bounded runtime metadata')
    return json.loads(path.read_text('utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def selected_cases(baseline):
    require([r['source_index'] for r in baseline['source_results']]==list(range(4)),'Four prior opened sources')
    return [dict(index=i*2+j,source_index=i,draw=j,window=0,seed=row['cases'][j]['seed'],
        prefix=row['cases'][j]['prefix'],known_prefix_frames=row['cases'][j]['known_prefix_frames'])
        for i,row in enumerate(baseline['source_results']) for j in range(2)]


def prepare():
    train=read(TRAIN);b=read(BASELINE);h=read(HANDOFF)
    require(h['original_loss_connector_implemented'] and not h['training_authorized'],'Completed disabled connector')
    previous=read(ROOT/'logs/c010_C32_whitened_original_connector_20261025/disabled_connector_protocol_v1.json')
    paths=[Path(__file__),ROOT/'assets/verify_c010_whitened_route_phase_v1.py',
        ROOT/'utils/c010_whitened_arm_executor_v3.py',ROOT/'utils/c010_whitened_original_objective_v2.py',
        ROOT/'utils/c010_es_owned_process.py',ROOT/'utils/c010_ce_live_outputs.py',ROOT/'utils/c010_es_bound_inputs.py',
        ROOT/'utils/c010_original_source_adapter.py',ROOT/'assets/e580_paired_recipe_methods_v1.py',
        ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',
        ROOT/'logs/c010_whitened_zero_real_20261025T064023Z/actual_run/worker_result_v1.json',
        ROOT/'logs/c010_whitened_zero_runtime_20261025/model_free_checks_v1/model_free_result_v1.json']
    bindings=previous['source_and_input_bindings']+h['bindings']+train['parent_loader_source_bindings']
    bindings += [file_binding(p) for p in paths]+[file_binding(TRAIN),file_binding(BASELINE),file_binding(HANDOFF),train['original_candidate_binding']]
    sources={b['path']:b for b in bindings}
    sources[b['arrays_binding']['path']]=b['arrays_binding']
    p=dict(schema='c010_whitened_zero_runtime_protocol_v2',protocol_file=str(DEFAULT),
        execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,
        limits=LIMITS,cases=selected_cases(b),fields=8,VJP_requests=1,updates=0,optimizer_instances=0,
        original_terms=train['original_terms'],training_sources=train['training_sources'],
        original_candidate_binding=train['original_candidate_binding'],parent=train['parent'],
        parent_loader_source_bindings=train['parent_loader_source_bindings'],
        baseline_worker_binding=file_binding(BASELINE),cached_arrays_binding=b['arrays_binding'],
        factory_handoff_binding=previous['component_factory_handoff_binding'],
        source_bindings=list(sources.values()),precision=dict(hidden_and_nine_losses='exact replay',
            each_V_block_relative_L2='sqrt(eps32)',joint_clip_relative_L2='sqrt(eps32)'),
        labels='Original four already opened training joins only;16 selected rows/4 old endpoint equality labels; no development or sealed labels',
        purpose='Actual GPU/owned-process connection parity only; no quality or new optimization research',
        prior_failure_binding=file_binding(ROOT/'logs/c010_whitened_zero_real_20261025T064023Z/actual_run/worker_result_v1.json'),
        unchanged_owner_checks_binding=file_binding(ROOT/'logs/c010_whitened_zero_runtime_20261025/model_free_checks_v1/model_free_result_v1.json'),
        automatic_retry=False,automatic_extension=False,default_inference_changed=False,quality_evaluated=False,queued_actions=[])
    OUT.mkdir(exist_ok=False);bounded_json(DEFAULT,p);sources_check(load())
    print(json.dumps(dict(status='ZERO_UPDATE_RUNTIME_IMPLEMENTED_DISABLED',fields=8,VJP_requests=1,updates=0)))


def load(path=None):
    path=DEFAULT if path is None else Path(path).resolve();p=read(path)
    require(p['schema']=='c010_whitened_zero_runtime_protocol_v2' and p['protocol_file']==str(path),'Explicit runtime identity')
    require(p['limits']==LIMITS and (p['fields'],p['VJP_requests'],p['updates'],p['optimizer_instances'])==(8,1,0,0),'Fixed zero-update budget')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')) and p['training_authorized'] is False
        and p['parameter_updates_permitted'] is False and p['automatic_retry'] is p['automatic_extension'] is False,'No update or retry branch')
    training_binding=next(b for b in p['source_bindings'] if Path(b['path']).resolve()==TRAIN.resolve())
    for binding in (p['baseline_worker_binding'],training_binding):
        require(file_binding(binding['path'])==binding,'Prior bridge metadata')
    b=read(p['baseline_worker_binding']['path']);t=read(TRAIN)
    require(p['cases']==selected_cases(b) and p['training_sources']==t['training_sources']
        and p['parent']==t['parent'] and p['original_candidate_binding']==t['original_candidate_binding']
        and p['parent_loader_source_bindings']==t['parent_loader_source_bindings']
        and p['original_terms']==t['original_terms'],'Same opened support and original contract')
    return p


def sources_check(p):
    for b in p['source_bindings']:
        require(file_binding(b['path'])==b,'Runtime source/cache changed: '+b['path'])


def admit(p,scope):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Real zero-update runtime disabled before scope/token/model')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate bound single-attempt scope')
    a=read(scope['path'])
    require(a['schema']=='c010_whitened_zero_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_whitened_zero_update_parity_probe' and a['protocol_sha256']==digest(p)
        and bool(a['user_instruction']) and a['limits']==LIMITS and a['fields']==8 and a['VJP_requests']==1
        and a['updates']==0 and a['allow_retry'] is a['allow_extension'] is False,'Exact one zero-update scope')


class Ledger:
    def __init__(self,cases,check):
        self.cases=cases;self.check=check;self.fields=0;self.completed=0;self.active=None;self.AD_attempts=0;self.AD_completed=0
    def begin(self,case):
        self.check();require(self.active is None and self.completed<len(self.cases) and case==self.cases[self.completed],'Exact next field case')
        self.active=case
    def field(self,branch):
        self.check();require(branch=='candidate' and self.active is not None and self.fields==self.completed
            and self.fields<len(self.cases),'Only one candidate field per case, no reference or extra fields')
        self.fields+=1
    def finish(self):
        self.check();require(self.active is not None and self.fields==self.completed+1,'Exactly one completed field')
        self.completed+=1;self.active=None
    def before_AD(self):
        self.check();require(self.completed==self.fields==8 and self.active is None and self.AD_attempts==0,'One VJP after eight complete graphs')
        self.AD_attempts=1
    def after_AD(self):
        self.check();require(self.AD_attempts==1 and self.AD_completed==0,'Single completed VJP')
        self.AD_completed=1


def worker(p,token,root,check):
    state=dict(schema='c010_whitened_zero_worker_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
        fields=0,completed_fields=0,VJP_attempts=0,VJP_completed=0,updates=0,optimizer_instances=0,
        cases=[],failure=None,old_bridge_replayed=False,all_states_unchanged=False,actual_parent_checkpoint_verified=False)
    ledger=Ledger(p['cases'],check);hooks=[];arrays={};torch=None;e=None
    try:
        import psutil
        require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes'],'Host RAM floor before model')
        require(psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Disk floor before model')
        import torch
        import numpy as np
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'GPU floor before parent load')
        torch.cuda.reset_peak_memory_stats()
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_es_bound_inputs import load_original_parents
        from utils.c010_whitened_arm_executor_v3 import load_bound_components,WhitenedArmExecutor
        from utils.c010_whitened_original_objective_v2 import original_objective_session
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        original=read(p['original_candidate_binding']['path'])
        require(original['training_source_metadata']==p['training_sources'],'Exact original training join')
        sources,join=load_joined_training(original,check_budget=check)
        bounded_json(root/'original_training_join_v1.json',join)
        old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
        base,adapter,lineage=load_bound_components(p['factory_handoff_binding'])
        e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
        state['actual_parent_checkpoint_verified']=True
        initial_adapter=_tree_hash(e.adapter.state_dict());initial_base=_tree_hash(e.base_head.state_dict())
        old_meta=read(p['baseline_worker_binding']['path'])
        with np.load(p['cached_arrays_binding']['path'],allow_pickle=False) as cache:
            with original_objective_session(e,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as s:
                hooks=[e.candidate.register_forward_pre_hook(lambda m,a:ledger.field('candidate')),
                    e.reference.register_forward_pre_hook(lambda m,a:ledger.field('reference'))]
                captured=[]
                hooks.append(e.candidate.encoder_ges.out.register_forward_pre_hook(lambda m,a:captured.append(a[0].detach().cpu().numpy().copy())))
                for case in p['cases']:
                    ledger.begin(case);captured.clear()
                    args=sources[case['source_index']].original_arguments(case['window'],device=e._engine.device)
                    g=s.build(*args,seed=case['seed'])
                    old_case=old_meta['source_results'][case['source_index']]['cases'][case['draw']]
                    require(len(captured)==1 and np.array_equal(captured[0],cache[case['prefix']+'_hidden']),'Exact original hidden replay')
                    require(g.receipt['known_prefix_frames']==case['known_prefix_frames']
                        and all(g.logs[k]==old_case['terms'][k]['weighted_loss_value'] for k in p['original_terms']),'Exact original nine loss replay')
                    arrays[case['prefix']+'_hidden']=captured[0]
                    state['cases'].append(dict(case=case,logs=g.logs,receipt=g.receipt));ledger.finish()
                ledger.before_AD();payload=s.gradients(tuple(s.graphs));ledger.after_AD()
                require(s.VJP_attempts==s.VJP_completed==1 and s.field.calls==8,'Actual connector counters')
                for name,values in (('raw',payload['gradients']),('clipped',payload['clipped_gradients'])):
                    for i,value in enumerate(values):arrays[f'{name}_{i}']=value.detach().cpu().numpy().copy()
                state['gradient_L2']=payload['gradient_L2'];state['clip_scale']=payload['clip_scale']
                for hook in hooks:hook.remove()
                hooks=[]
        require(not e._session and _tree_hash(e.adapter.state_dict())==initial_adapter
            and _tree_hash(e.base_head.state_dict())==initial_base==lineage['base_head']['head_sha256']
            and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
            and all(not q.requires_grad and q.grad is None for m in (e.reference,e.candidate,e.base_head) for q in m.parameters())
            and all(q.grad is None and torch.count_nonzero(q)==0 for q in e.adapter.parameters()),'Unchanged parents/C32/zero adapter, no .grad writes')
        e._guard_fixed(values=True);check()
        with (root/'gradient_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        state.update(arrays_binding=file_binding(root/'gradient_arrays_v1.npz'),old_bridge_replayed=True,
            all_states_unchanged=True,adapter_state_sha256=initial_adapter,base_state_sha256=initial_base,
            lineage=lineage,label_join_binding=file_binding(root/'original_training_join_v1.json'))
    except BaseException as exc:
        state['failure']=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for hook in hooks:hook.remove()
        state.update(fields=ledger.fields,completed_fields=ledger.completed,VJP_attempts=ledger.AD_attempts,VJP_completed=ledger.AD_completed,
            elapsed_from_owner=time.monotonic()-token['start'],quality_evaluated=False,queued_actions=[],
            peak_GPU_allocated_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved())
        bounded_json(root/'worker_result_v1.json',state)


def expected_gradients(np,p,cache,geometry):
    """Independent cached chain rule, FP64 accumulation of bound FP32 operands."""
    w=cache['head_0'].astype(np.float64);b=cache['head_1'].astype(np.float64);blocks=[[],[]]
    for case in p['cases']:
        key=case['prefix'];hidden=cache[key+'_hidden'].astype(np.float64)
        pre=hidden@w.T+b;a=pre/(1+np.exp(-pre));n=case['known_prefix_frames']
        require(n in (0,20),'Actual original mask role')
        mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
        fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free;fa=(a-mean)*free
        go=cache[key+'_gout'].astype(np.float64).reshape(34,24)
        for i,(feature,name) in enumerate(((fd,'DC_root'),(fa,'AC_root'))):
            root=geometry[name].astype(np.float32).astype(np.float64)
            blocks[i].append(go.T@feature.reshape(34,-1)@root.T)
    return tuple(np.mean(block,axis=0) for block in blocks)


def score_arrays(np,p,w,actual,cache,geometry,old_meta):
    require(w['failure'] is None and w['fields']==w['completed_fields']==8 and w['VJP_attempts']==w['VJP_completed']==1
        and w['updates']==w['optimizer_instances']==0 and w['old_bridge_replayed'] and w['all_states_unchanged']
        and w['actual_parent_checkpoint_verified'] and [r['case'] for r in w['cases']]==p['cases'],'Complete unchanged worker')
    expected_keys={c['prefix']+'_hidden' for c in p['cases']}|{f'{kind}_{i}' for kind in ('raw','clipped') for i in range(2)}
    require(set(actual)==expected_keys,'Exact result arrays, no extra labels or weights')
    for row in w['cases']:
        c=row['case'];key=c['prefix'];before=old_meta['source_results'][c['source_index']]['cases'][c['draw']]
        require(np.array_equal(actual[key+'_hidden'],cache[key+'_hidden'])
            and all(row['logs'][k]==before['terms'][k]['weighted_loss_value'] for k in p['original_terms']),'Independent exact bridge readback')
    raw=expected_gradients(np,p,cache,geometry);errors=[];threshold=float(np.sqrt(np.finfo(np.float32).eps))
    for i,shape in enumerate(((24,65),(24,64))):
        v=actual[f'raw_{i}'];m=raw[i]
        require(v.shape==shape and v.dtype==np.float32 and np.isfinite(v).all() and np.linalg.norm(m)>0,'Both finite nonzero V blocks')
        error=float(np.linalg.norm(v.astype(np.float64)-m)/np.linalg.norm(m));errors.append(error)
        require(error<=threshold,'Each V block cached/GPU chain-rule parity')
    norm=math.sqrt(sum(float(np.square(v).sum()) for v in raw));scale=min(1.,.5/(norm+1e-6))
    clipped=tuple(v*scale for v in raw)
    clip_error=math.sqrt(sum(float(np.square(actual[f'clipped_{i}'].astype(np.float64)-v).sum()) for i,v in enumerate(clipped)))/math.sqrt(sum(float(np.square(v).sum()) for v in clipped))
    require(all(actual[f'clipped_{i}'].shape==v.shape and actual[f'clipped_{i}'].dtype==np.float32
        and np.isfinite(actual[f'clipped_{i}']).all() for i,v in enumerate(clipped)) and clip_error<=threshold,'Independent joint V clipping parity')
    clipped_norm=math.sqrt(sum(float(np.square(actual[f'clipped_{i}'].astype(np.float64)).sum()) for i in range(2)))
    require(clipped_norm<=.5*(1+5*np.finfo(np.float32).eps),'Clipped payload respects actual joint norm cap')
    require(abs(w['gradient_L2']-norm)/norm<=threshold and abs(w['clip_scale']-scale)<=threshold*max(scale,1e-12),'Gradient scalar receipts')
    return dict(status='REAL_GPU_CONNECTION_PARITY_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION',V_block_relative_L2_errors=errors,
        joint_clip_relative_L2_error=clip_error,numerical_threshold=threshold,exact_hidden_cases=8,exact_nine_term_cases=8,
        fields=8,VJP_requests=1,updates=0,quality_evaluated=False)


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import numpy as np
    require('torch' not in sys.modules,'Independent CPU scorer, no model/framework')
    w=read(root/'worker_result_v1.json')
    require(w['protocol_sha256']==digest(p) and w['attempt_nonce']==token['nonce'],'Exact worker identity')
    require(file_binding(w['arrays_binding']['path'])==w['arrays_binding'] and w['arrays_binding']['bytes']<4<<20,'Bound worker arrays')
    h=read(p['factory_handoff_binding']['path']);check()
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as actual,np.load(p['cached_arrays_binding']['path'],allow_pickle=False) as cache,np.load(h['geometry_binding']['path'],allow_pickle=False) as geometry:
        result=score_arrays(np,p,w,{k:actual[k] for k in actual.files},cache,geometry,read(p['baseline_worker_binding']['path']))
    check();sources_check(p)
    result.update(protocol_sha256=digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'),arrays_binding=w['arrays_binding'],queued_actions=[])
    bounded_json(root/'CPU_readback_v1.json',result)


def owned_pair(p,output,command_factory,*,extra_token=None):
    """New owner integration, also testable with explicitly synthetic stages.

    Returns only lifecycle/stage execution, never scientific completion.
    """
    root=Path(output).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']))
    token.update(protocol_file=p.get('protocol_file'),**(extra_token or {}))
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    command=lambda mode:command_factory(mode,path,sha)
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None;cpu=[None]
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None and time.monotonic()<token['worker_deadline'],'Owner/watchdog absolute deadline')
                if cpu[0] is not None:require(time.monotonic()-cpu[0]<p['limits']['CPU_scoring_seconds'],'Owner CPU scorer deadline')
                return prior('worker_deadline')
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
            worker_binding=file_binding(root/'worker_result_v1.json')
            worker_result=read(worker_binding['path']);arrays_binding=worker_result.get('arrays_binding')
            cpu[0]=time.monotonic();supervise_stage(command('scorer'),'scorer',token,path,job,cwd=ROOT,guard=guard)
            require(file_binding(worker_binding['path'])==worker_binding,'Worker result changed during scoring')
            if arrays_binding:require(file_binding(arrays_binding['path'])==arrays_binding,'Worker arrays changed during scoring')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced owned watchdog cleanup')
        job.close()
        bounded_json(root/'lifecycle_v1.json',dict(protocol_sha256=digest(p),attempt_nonce=token['nonce'],failure=failure,
            resources_closed=not remaining and watch is not None and watch.returncode==0,remaining_job_PIDs=remaining,
            owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Owned probe stopped; no automatic retry')
    for mode in ('worker','scorer'):
        child=read(root/(mode+'_owner_receipt_v1.json'))
        require(child['failure'] is None and child['return_code']==0 and not Identity(**child['child']).alive(),'Exact stage process exited')
    return token


def run(p,output,scope):
    admit(p,scope);sources_check(p)
    auth=Path(scope['path']);bounded_json(auth.with_name(auth.name+'.used.json'),dict(protocol_sha256=digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):
        return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir'])
    r=read(root/'CPU_readback_v1.json');w=read(root/'worker_result_v1.json');sources_check(p)
    require(r['status']=='REAL_GPU_CONNECTION_PARITY_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION'
        and r['protocol_sha256']==digest(p) and r['attempt_nonce']==token['nonce'],'Complete CPU parity receipt')
    complete=dict(status='WHITENED_ZERO_UPDATE_PARITY_COMPLETE_NOT_QUALITY',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
        actual_fields=w['fields'],actual_VJP_requests=w['VJP_completed'],updates=0,optimizer_instances=0,
        resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('owner_token_v1.json','worker_result_v1.json','gradient_arrays_v1.npz','CPU_readback_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root);reserve=len(json.dumps(complete,ensure_ascii=False,indent=2).encode('utf-8'))
    require(time.monotonic()<token['owner_deadline'] and total+reserve<=LIMITS['output_bytes'] and logs<=LIMITS['log_bytes'],'Final publication budget')
    bounded_json(root/'completion_v1.json',complete);print(json.dumps(complete),flush=True)


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);sources_check(p)
    require(token['protocol_sha256']==digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==LIMITS,'Bound owned runtime')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job)
    start=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Worker absolute deadline/STOP')
        if kind=='scorer':require(now-start<LIMITS['CPU_scoring_seconds'],'Scorer deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=LIMITS['GPU_allocated_bytes']
                and torch.cuda.max_memory_reserved()<=LIMITS['GPU_reserved_bytes'],'GPU peak caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--scope',type=Path)
    q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        require(p['execution_enabled'] is p['execution_ready'] is True,'Runtime disabled before token/output/model')
        if a.run:run(p,a.out,None if a.scope is None else file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
