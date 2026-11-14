"""One real original nine-term C head-gradient read, zero parameter updates.

Independent diagnostic protocol: eight original field calls on the first opened
training source, one head VJP. No sampling, optimizer, retry or CE2 admission.
The old ES derivative is read only for a descriptive cross-objective comparison.
"""
from pathlib import Path
import argparse
import ast
import gc
import json
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_original_head_real_zero_20261025'
PROTOCOL_NAME='frozen_protocol_v2.json'
from utils.c010_original_endpoint_driver import C,tasks,require
from utils.c010_ce2_contract import load_candidate,protocol_sha
from utils.c010_es_owned_process import (bounded_json,file_binding,WindowsJob,make_token,
    python_command,await_release,supervise_stage,watchdog)
from utils.c010_ce_live_outputs import LiveResourceGuard


def read(path):return json.loads(Path(path).read_text('utf8'))
def save(name,value):bounded_json(OUT/name,value)


def prepare():
    p=load_candidate();require(p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is False,'CE2 stays disabled')
    selected=next(t for t in tasks(p) if t.kind=='original_update')
    source=p['data']['train'][selected.source_index]
    require(source['clip']=='1_wayne_0_16_16' and source['window_indices']==[2120,2121,2122,2123]
            and selected.recipe==C and selected.field_cap==8,'One fixed first-opened source / eight original draws')
    previous_path=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025/final_handoff_v1.json'
    previous=read(previous_path)
    grad=next(b for b in previous['artifacts'] if Path(b['path']).name=='small_head_derivative_v1.npz')
    old_protocol=next(b for b in previous['artifacts'] if Path(b['path']).name=='frozen_protocol_v1.json')
    graph_handoff=ROOT/'logs/c010_original_control_graph_20261025/final_handoff_v1.json'
    require(read(graph_handoff)['actual_E9_model_calls']==0,'Original full C graph still lacks real E9 execution evidence')
    limits=dict(worker_seconds=300,watchdog_seconds=330,owner_seconds=360,worker_RSS_bytes=8<<30,
        GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,minimum_available_host_bytes=12<<30,
        minimum_free_GPU_bytes=9<<30,output_bytes=32<<20,log_bytes=8<<20)
    plan=dict(schema='c010_original_head_real_zero_protocol_v1',
        purpose='first real original-full-nine-term graph on fixed same-capacity head; one zero-update gradient read',
        source_identity={k:source[k] for k in ('clip','source_speaker_id','window_indices')},
        control_draw_seeds=list(selected.seeds),CE2_candidate_binding=file_binding(Path(p['protocol_file'])),
        CE2_protocol_sha256=protocol_sha(p),CE2_execution_enabled=False,
        original_candidate_binding=p['original_candidate_binding'],parent=p['parent'],
        derivative_layout_seed=241024,head_parameters=34392,field_cap=8,head_VJP_cap=1,
        optimizer_instances=0,optimizer_updates=0,new_generated_motion=0,new_quality_scores=0,
        limits=limits,old_ES_derivative_binding=grad,old_ES_protocol_binding=old_protocol,
        old_ES_handoff_binding=file_binding(previous_path),
        comparison_boundary='same parent/head/source; original C bridge seeds differ from archived ES pair seed251025; descriptive only, no quality or training-sufficiency inference',
        original_graph_handoff_binding=file_binding(graph_handoff),
        source_bindings=p['source_bindings']+[file_binding(Path(__file__)),
            file_binding(ROOT/'utils/c010_original_objective_control.py'),file_binding(ROOT/'utils/c010_original_source_adapter.py')],
        automatic_retry=False,training_admission=False,development_or_sealed_outputs_allowed=False,queued_actions=[])
    if OUT.exists():require(not (OUT/PROTOCOL_NAME).exists() and not (OUT/'owner_token_v1.json').exists(),'Exclusive new pre-execution revision only')
    else:OUT.mkdir(exist_ok=False)
    save(PROTOCOL_NAME,plan)
    print(json.dumps(dict(status='ORIGINAL_C_ZERO_UPDATE_PREPARED',field_cap=8,head_VJP_cap=1,optimizer_updates=0)))


def audit():
    p=read(OUT/PROTOCOL_NAME)
    for b in p['source_bindings']+[p['CE2_candidate_binding'],p['old_ES_protocol_binding'],p['old_ES_handoff_binding'],p['original_graph_handoff_binding']]:
        require(file_binding(b['path'])==b,'Diagnostic source/metadata changed')
    tree=ast.parse(Path(__file__).read_text('utf8'))
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
            require(n.func.attr not in ('step','backward','zero_grad','Adam','AdamW','SGD','run')
                    and (n.func.attr!='sample' or isinstance(n.func.value,ast.Name) and n.func.value.id=='guard'),
                    'No optimizer/update/sampler or executor-run API in diagnostic')
    require(p['field_cap']==8 and p['head_VJP_cap']==1 and p['optimizer_updates']==p['optimizer_instances']==0,'Exact zero-update bounds')
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),'Audit is metadata-only')
    save('cpu_audit_v1.json',dict(status='ZERO_UPDATE_ONLY_SOURCE_AUDIT_PASS',
        protocol_binding=file_binding(OUT/PROTOCOL_NAME),no_optimizer_or_sampling_API=True,
        prior_synthetic_graph_checks_reused=14,old_suites_rerun=False,checkpoint_or_bank_content_reads=0,
        actual_model_calls=0,actual_optimizer_updates=0))
    print('CPU source audit PASS; no payload/model read')


def worker(path,sha):
    token=await_release(path,sha,'worker');require(Path(token['output_dir']).resolve()==OUT.resolve(),'Owned diagnostic output root')
    p=read(OUT/PROTOCOL_NAME);require(token['protocol_sha256']==file_binding(OUT/PROTOCOL_NAME)['sha256'],'Diagnostic protocol identity')
    import numpy as np
    import psutil
    import torch
    from utils.c010_es_bound_inputs import load_original_parents,checked_bytes
    from utils.c010_original_source_adapter import load_joined_training
    from utils.c010_original_objective_control import OriginalArmField,build_control_graph,control_head_gradients
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job)
    executor=None;graphs=[];hooks=[];gradient=None;sources=None;field=None;calls=0;vjp_attempts=0;vjp_completed=0
    failure=None;result=None;head_ok=parents_ok=grad_buffers_ok=False;began=time.monotonic();last=[float('-inf')]
    stream=(OUT/'actual_fields_v1.jsonl').open('x',encoding='utf8',buffering=1)
    def check():
        require(time.monotonic()<token['worker_deadline'] and not (OUT/'STOP').exists(),'Original C diagnostic deadline / STOP')
        require(calls<=8 and vjp_attempts<=1,'Original C diagnostic call/VJP bounds')
        if time.monotonic()-last[0]>=.25:guard.sample('worker_deadline');last[0]=time.monotonic()
        if torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes']
                    and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Diagnostic GPU limits')
    def count(module,args):
        nonlocal calls
        check();require(calls<8,'No extra field/recompute/warmup or retry');calls+=1
        stream.write(json.dumps(dict(call=calls,elapsed_from_owner=time.monotonic()-token['start']))+'\n')
    try:
        check()
        for b in p['source_bindings']:require(file_binding(b['path'])==b,'Bound diagnostic source changed')
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Available host RAM')
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Available GPU RAM')
        torch.cuda.reset_peak_memory_stats()
        candidate=load_candidate();require(file_binding(candidate['protocol_file'])==p['CE2_candidate_binding'],'Unchanged disabled CE2 candidate')
        require(candidate['execution_enabled'] is candidate['training_authorized'] is False,'This is not CE2 training admission')
        raw=checked_bytes(p['original_candidate_binding'],cap=1<<20,check_budget=check)
        original=json.loads(raw);sources,join=load_joined_training(original,check_budget=check)
        source=sources[0];require({k:source.row[k] for k in p['source_identity']}==p['source_identity'],'Fixed original source')
        save('runtime_input_join_v1.json',join)
        executor=load_original_parents(dict(common=dict(parent=candidate['parent']),source_bindings=candidate['source_bindings']),check_budget=check)
        before=_tree_hash(dict(executor.residual.state_dict()))
        require(all(q.grad is None for q in executor.residual.parameters()),'Initially clean head .grad buffers')
        require(sum(q.numel() for q in executor.residual.parameters())==34392,'Exact same head capacity')
        hooks=[model.register_forward_pre_hook(count) for model in (executor.reference,executor.candidate)]
        field=OriginalArmField(executor,origin='prospective_control');rows=[]
        for slot,seed in enumerate(p['control_draw_seeds']):
            check();features,motion,semantic,statistics=source.original_arguments(slot//2,device=executor.device)
            unit=build_control_graph(field,features,motion,semantic,statistics,seed=seed,
                deadline=token['worker_deadline'],cancelled=lambda:(OUT/'STOP').exists())
            graphs.append(unit);rows.append(dict(slot=slot,window=slot//2,seed=seed,losses=unit.logs,receipt=unit.receipt))
        require(calls==field.calls==len(graphs)==8,'Eight complete original fields only')
        check();vjp_attempts+=1;gradient=control_head_gradients(tuple(graphs));vjp_completed+=1
        check();require(calls==8 and gradient['gradient_L2']>0,'Finite nonzero original head gradient, no field recompute')
        head_ok=before==_tree_hash(dict(executor.residual.state_dict()))
        grad_buffers_ok=all(q.grad is None for q in executor.residual.parameters())
        parents_ok=model_hash(executor.reference)==model_hash(executor.candidate)==p['parent']['expected_model_state_sha256_from_archive']
        require(head_ok and grad_buffers_ok and parents_ok,'No head/parent/.grad mutation permitted')
        values={n:g.detach().cpu().numpy().copy() for (n,_),g in zip(executor.residual.named_parameters(),gradient['gradients'])}
        with (OUT/'original_C_head_derivative_v1.npz').open('xb') as f:np.savez(f,**values)
        old_raw=checked_bytes(p['old_ES_derivative_binding'],cap=1<<20,check_budget=check)
        import io
        with np.load(io.BytesIO(old_raw),allow_pickle=False) as z:
            require(set(z.files)==set(values),'Same named head derivative coordinates')
            old={k:z[k] for k in z.files}
        for n,value in values.items():
            require(value.shape==old[n].shape and value.dtype==old[n].dtype==np.float32
                    and np.isfinite(value).all() and np.isfinite(old[n]).all(),'Finite same-shape FP32 derivative coordinates')
        names=list(values);a=np.concatenate([values[n].ravel() for n in names]).astype(np.float64)
        b=np.concatenate([old[n].ravel() for n in names]).astype(np.float64)
        require(a.size==b.size==34392 and np.linalg.norm(a)>0 and np.linalg.norm(b)>0,'Nonzero same-capacity head derivative vectors')
        cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        averages={k:float(sum(row['losses'][k] for row in rows)/8) for k in rows[0]['losses']}
        details=[dict(name=n,shape=list(values[n].shape),original_C_norm=float(np.linalg.norm(values[n].astype(np.float64))),
            archived_ES_norm=float(np.linalg.norm(old[n].astype(np.float64))),original_C_nonzero=int(np.count_nonzero(values[n]))) for n in names]
        old_protocol=read(p['old_ES_protocol_binding']['path'])
        require(old_protocol['source_identity']==p['source_identity'] and old_protocol['pair_seed']==251025,'Only fixed old same-source ES derivative')
        save('measurement_v1.json',dict(status='REAL_ORIGINAL_C_GRAPH_AND_HEAD_VJP_COMPLETE_ZERO_UPDATE',
            source_identity=p['source_identity'],original_control_draw_seeds=p['control_draw_seeds'],original_loss_averages=averages,
            draw_receipts=rows,original_C_gradient_L2=float(np.linalg.norm(a)),archived_ES_gradient_L2=float(np.linalg.norm(b)),
            descriptive_gradient_cosine=cosine,per_parameter=details,archived_ES_pair_seed=old_protocol['pair_seed'],
            same_parent_and_head_and_source=True,matched_random_draws=False,gradient_norm_units_comparable=False,
            comparison_is_single_source_descriptive_not_quality_or_root_cause=True,
            actual_field_calls=calls,head_VJP_attempts=vjp_attempts,head_VJP_completed=vjp_completed,
            parent_states_unchanged=parents_ok,head_state_unchanged=head_ok,all_head_grad_buffers_None=grad_buffers_ok,
            optimizer_instances=0,optimizer_updates=0,new_generated_motion=0,new_quality_scores=0,CE2_training_admission=False))
        result='REAL_ORIGINAL_C_ZERO_UPDATE_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        result='ORIGINAL_C_ZERO_UPDATE_RUNTIME_STOP_NO_RETRY'
    finally:
        for h in hooks:h.remove()
        stream.close()
        peak_alloc=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0
        peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0
        graphs.clear();gradient=field=executor=sources=None
        if 'unit' in locals():unit=None
        gc.collect()
        save('worker_result_v1.json',dict(status=result,failure=failure,actual_field_calls=calls,
            head_VJP_attempts=vjp_attempts,head_VJP_completed=vjp_completed,optimizer_instances=0,optimizer_updates=0,
            head_state_unchanged=head_ok,parent_states_unchanged=parents_ok,head_grad_buffers_None=grad_buffers_ok,
            peak_GPU_allocated_bytes=peak_alloc,peak_GPU_reserved_bytes=peak_reserved,
            worker_seconds=time.monotonic()-began,automatic_retry=False,CE2_training_admission=False))
        job.close()
    if failure:raise ValueError(failure['message'])


def run():
    p=read(OUT/PROTOCOL_NAME);a=read(OUT/'cpu_audit_v1.json')
    require(file_binding(OUT/PROTOCOL_NAME)==a['protocol_binding'],'CPU audit tied to this diagnostic only')
    require(not (OUT/'owner_token_v1.json').exists(),'One diagnostic attempt only; no retry')
    token=make_token(OUT,dict(protocol_sha256=file_binding(OUT/PROTOCOL_NAME)['sha256'],limits=p['limits']))
    tp=OUT/'owner_token_v1.json';bounded_json(tp,token);sha=file_binding(tp)['sha256']
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None
    def command(mode):return python_command(Path(__file__),['--'+mode,'--token',str(tp),'--token-sha',sha],venv_root=ROOT/'.venv')
    try:
        with (OUT/'watchdog_stdout.txt').open('x') as o,(OUT/'watchdog_stderr.txt').open('x') as e:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=o,stderr=e,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None,'Independent diagnostic watchdog exited early');return prior(kind)
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,tp,job,cwd=ROOT,guard=guard)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(OUT/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced watchdog cleanup')
        job.close()
        save('owner_receipt_v1.json',dict(status='OWNED_DIAGNOSTIC_CLOSED' if failure is None else 'OWNED_DIAGNOSTIC_STOP',
            failure=failure,remaining_job_PIDs=remaining,resources_closed=not remaining and watch is not None and watch.returncode==0,
            peak_tree_RSS_bytes=guard.peak_RSS,owner_seconds=time.monotonic()-token['start'],automatic_retry=False,queued_actions=[]))
    require(failure is None and not remaining and watch.returncode==0,'Diagnostic failed; do not retry automatically')
    result=read(OUT/'worker_result_v1.json')
    require(result['actual_field_calls']==8 and result['head_VJP_completed']==1 and result['optimizer_updates']==0,'Exact diagnostic completion')
    print(json.dumps(dict(status=result['status'],actual_field_calls=8,head_VJP_completed=1,optimizer_updates=0)),flush=True)


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','audit','run','worker','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--token',type=Path);q.add_argument('--token-sha');args=q.parse_args()
    if args.prepare:prepare()
    elif args.audit:audit()
    elif args.run:run()
    elif args.worker:worker(args.token,args.token_sha)
    else:save('watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
