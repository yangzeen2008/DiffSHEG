"""32 serial GPU case processes, original U/W quality, disabled by default.

The CPU owner never imports torch. Each case uses the verified graph process
exit boundary; all32 raw captures AND exact case exits precede label access.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_isolated_quality_contract_v1 as C
from utils import c010_x2_quality_contract_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard


def build_protocol(path):
    d=C.read(C.DESIGN);base=Q.load(d['original_quality_protocol_binding']['path']);Q.sources(base);Q.validate_bound_learning(base)
    p=copy.deepcopy(base);p.update(schema='c010_isolated_quality_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        isolation_design_binding=file_binding(C.DESIGN),validated_runtime_binding=file_binding(C.RUNTIME),case_worker_seconds=330,
        per_case_graph_caps=dict(captures=34,warmups=102,replays=27200),overall_graph_caps=dict(captures=1088,warmups=3264,replays=870400),
        coordinator_imports_torch=False,processes='serial_case_workers_then_CPU_scorer')
    paths=[__file__,ROOT/'utils/c010_isolated_quality_contract_v1.py',ROOT/'utils/c010_decoder_graph_inference_v1.py',ROOT/'utils/c010_whitened_inference_guard_v4.py',
        ROOT/'utils/c010_graph_owned_exit_v2.py',ROOT/'assets/run_c010_x2_quality_v1.py',C.DESIGN,C.RUNTIME]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+[file_binding(x) for x in paths]}.values())
    return p


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);p=build_protocol(C.DEFAULT);bounded_json(C.DEFAULT,p);C.load()
    print(dict(status='ISOLATED32_QUALITY_IMPLEMENTED_DISABLED',actual_fields=0,updates=0))


def case_worker(p,token,root,check):
    import torch
    from unittest.mock import patch
    from utils.c010_x2_quality_capture_v1 import restore_real_endpoint,capture
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_whitened_inference_guard_v4 import from_existing
    from utils.c010_decoder_graph_inference_v1 import DecoderGraphInference
    from utils.c010_graph_owned_exit_v2 import retain_until_owned_exit,exit_owned
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    import psutil
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original full-quality CUDA floor')
    require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Original host floor')
    torch.cuda.reset_peak_memory_stats();i=token['case_index'];task=p['cases'][i];manager=None;fields=0;failure=None;capture_row=None;elapsed=None
    forbidden=dict(AD=0,optimizer=0,labels=0)
    def deny(kind):
        def call(*a,**kw):forbidden[kind]+=1;raise ValueError('Forbidden isolated quality operation: '+kind)
        return call
    def tick():
        nonlocal fields
        check();require(fields<1600,'Exact case field cap');fields+=1
    try:
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(BoundInputs,'_label',deny('labels')):
            e,_=restore_real_endpoint(p,task['scheme'],check);e=from_existing(e);manager=DecoderGraphInference(e,check);manager.install()
            base_hash=_tree_hash(e.base_head.state_dict());adapter_hash=_tree_hash(e.adapter.state_dict())
            inputs=BoundInputs(p,check_budget=check,read_receipt=deny('labels'));features,_=inputs.conditions(p['data']['development'][task['case_index']//2],device=e._engine.device)
            noise=make_noise_schedule(1,task['identity']['seed'],device=e._engine.device)
            torch.cuda.synchronize();start=time.perf_counter()
            capture_row=capture(e,features,noise,task,p,Path(token['parent_token_binding']['path']).parent/f'case_{i:02d}',token['worker_deadline'],check,on_field=tick)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start;check();e._guard_fixed(values=True)
            require(fields==1600 and inputs.payload_reads==0 and not any(forbidden.values()) and _tree_hash(e.base_head.state_dict())==base_hash
                and _tree_hash(e.adapter.state_dict())==adapter_hash and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
                and all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()),'Frozen case models, new adapter, labels and counts')
            graph=retain_until_owned_exit(manager)
            require(graph['captures']==34 and graph['warmup_block_forwards']==102 and graph['graph_replay_requests']==27200 and all(x['replays']==800 for x in graph['block_rows']),'Actual fixed graph schedule')
            bounded_json(root/'decoder_graph_receipt_v1.json',dict(failure=None,manager=graph,queued_actions=[]))
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_isolated_quality_case_worker_v1',origin='prospective_quality',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
                global_attempt_nonce=token['global_attempt_nonce'],case_index=i,failure=None,fields=fields,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,all_states_unchanged=True,
                forbidden_attempts=forbidden,capture=capture_row,capture_seconds=elapsed,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
            torch.cuda.synchronize();check();C.sources(p)
            bounded_json(root/'worker_exit_ready_v2.json',dict(status='OWNED_GRAPH_WORKER_READY_TO_EXIT_NO_DESTRUCTOR_RELEASE',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
                worker_binding=file_binding(root/'worker_result_v1.json'),graph_receipt_binding=file_binding(root/'decoder_graph_receipt_v1.json'),all_work_synchronized=True,parent_hashes_verified=True,queued_actions=[]))
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc))
        if not (root/'worker_result_v1.json').exists():bounded_json(root/'worker_result_v1.json',dict(schema='c010_isolated_quality_case_failure_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
            global_attempt_nonce=token['global_attempt_nonce'],case_index=i,failure=failure,attempted_fields=fields,AD=0,updates=0,label_payload_reads=0,queued_actions=[]))
        bounded_json(root/'worker_exit_failure_v2.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,queued_actions=[]))
        exit_owned(token,root,2,read=C.read)
    exit_owned(token,root,0,read=C.read)


def child_stage(p,path,sha,kind):
    token=await_release(path,sha,'worker' if kind=='case' else 'scorer');C.admit(p,token['launch_scope']);C.sources(p)
    root=Path(token['output_dir']);global_token=token if kind=='scorer' else C.read(token['parent_token_binding']['path'])
    if kind=='case':C.check_case_token(p,token,global_token)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact child runtime')
    job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(global_token,job);last=[0.];started=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists() and not (Path(global_token['output_dir'])/'STOP').exists(),'Global/case deadline and STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Original CPU score cap')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Original quality GPU caps')
    try:
        if kind=='case':case_worker(p,token,root,check)
        else:
            require('torch' not in sys.modules,'CPU scorer before any label reader');C.label_barrier(p,token,root)
            original_score(p,token,root,check)
    finally:job.close()


def original_score(p,token,root,check):
    """Unchanged metric producer, with durable read counts even on failure."""
    from unittest.mock import patch
    from utils.c010_es_bound_inputs import BoundInputs
    from assets.run_c010_x2_quality_v1 import score
    original=BoundInputs.development_label;reads=0;attempts=0;failure=None
    def load_label(self,identity):
        nonlocal reads,attempts
        require(attempts<16,'Original unique label request cap');attempts+=1
        result=original(self,identity);reads+=1
        bounded_json(root/f'label_read_{reads:02d}.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=reads,identity=identity))
        return result
    try:
        with patch.object(BoundInputs,'development_label',load_label):score(p,token,root,check)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'scorer_status_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,
            development_label_read_attempts=attempts,completed_label_payload_reads=reads,development_label_payload_reads=reads if attempts==reads else None,queued_actions=[]))


def failed_field_accounting(root,accepted_cases):
    known=1600*accepted_cases
    if accepted_cases==32:return dict(attempted_fields_exact=51200,attempted_fields_lower_bound=51200,attempted_fields_upper_bound=51200)
    path=Path(root)/f'control_{accepted_cases:02d}'/'worker_result_v1.json'
    if path.is_file():
        w=C.read(path);count=w.get('fields',w.get('attempted_fields'))
        if type(count) is int and 0<=count<=1600:return dict(attempted_fields_exact=known+count,attempted_fields_lower_bound=known+count,attempted_fields_upper_bound=known+count)
    return dict(attempted_fields_exact=None,attempted_fields_lower_bound=known,attempted_fields_upper_bound=known+1600)


def preflight(p):
    import psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)
    available=psutil.virtual_memory().available;disk=psutil.disk_usage(str(ROOT)).free
    require(free>=p['limits']['minimum_free_GPU_bytes'] and available>=p['limits']['minimum_available_host_bytes']
        and disk>=p['limits']['minimum_free_output_disk_bytes'],'Original quality resources before consuming execution scope')
    return dict(free_GPU_bytes=free,available_host_bytes=available,free_disk_bytes=disk)


def run(p,output,scope):
    C.admit(p,scope);C.sources(p);require('torch' not in sys.modules,'CPU-only owner')
    resources=preflight(p)
    used=Path(scope['path']);bounded_json(used.with_name(used.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    root=Path(output).resolve();root.mkdir(exist_ok=False);bounded_json(root/'prelaunch_resources_v1.json',resources)
    token=make_token(root,dict(protocol_sha256=C.digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(mode,tpath,tsha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(tpath),'--token-sha',tsha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None;cases=[];proofs=[];gpu_peaks=[];cpu_started=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog',path,sha),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        def global_check():
            require(watch.poll() is None,'Owned watchdog must remain alive');guard.sample('worker_deadline')
            if cpu_started is not None:require(time.monotonic()-cpu_started<p['limits']['CPU_scoring_seconds'],'Global CPU scoring cap')
        for task in p['cases']:
            global_check();i=task['index'];control=root/f'control_{i:02d}';control.mkdir(exist_ok=False)
            ct=C.case_token(p,token,i,os.urandom(24).hex(),time.monotonic());cp=control/'owner_token_v1.json';bounded_json(cp,ct);C.check_case_token(p,ct,token)
            class CaseGuard:
                def sample(self,*a,**kw):global_check();require(time.monotonic()<ct['worker_deadline'],'Current case absolute deadline')
                @property
                def peak_RSS(self):return guard.peak_RSS
            supervise_stage(command('case-worker',cp,file_binding(cp)['sha256']),'worker',ct,cp,job,cwd=ROOT,guard=CaseGuard())
            capture,proof,w=C.check_case_exit(p,token,i);cases.append(capture);proofs.append(proof);gpu_peaks.append(w)
            bounded_json(root/f'case_progress_{i:02d}.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],completed_cases=len(cases),completed_fields=1600*len(cases),last_case=i,last_case_seconds=w['capture_seconds'],labels_read=0))
        global_check()
        generation=dict(schema='c010_split_quality_generation_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=None,completed_cases=32,fields=51200,updates=0,AD=0,label_payload_reads=0,
            all_states_unchanged=True,graph_captures=1088,warmup_block_forwards=3264,graph_replay_requests=870400,
            peak_GPU_allocated_bytes=max(w['peak_GPU_allocated_bytes'] for w in gpu_peaks),peak_GPU_reserved_bytes=max(w['peak_GPU_reserved_bytes'] for w in gpu_peaks),queued_actions=[])
        index=dict(schema='c010_split_quality_index_v1',origin='prospective_quality',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=cases)
        Q.index_check(p,index,generation,root,token['nonce'])
        bounded_json(root/'worker_result_v1.json',generation);bounded_json(root/'capture_index_v1.json',index)
        bounded_json(root/'case_exit_index_v1.json',dict(schema='c010_isolated_quality_exit_index_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=proofs))
        C.label_barrier(p,token,root);C.sources(p);cpu_started=time.monotonic()
        class ScoreGuard:
            def sample(self,*a,**kw):global_check()
            @property
            def peak_RSS(self):return guard.peak_RSS
        supervise_stage(command('scorer',path,sha),'scorer',token,path,job,cwd=ROOT,guard=ScoreGuard())
        C.label_barrier(p,token,root);global_check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        deadline=time.monotonic()+10
        while job.members() and time.monotonic()<deadline:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Owned watchdog did not finish')
        job.close()
        score_status=C.read(root/'scorer_status_v1.json') if (root/'scorer_status_v1.json').is_file() else None
        bounded_json(root/'lifecycle_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,completed_cases=len(cases),completed_fields=1600*len(cases),
            **failed_field_accounting(root,len(cases)),scorer_started=cpu_started is not None,development_label_payload_reads=score_status['development_label_payload_reads'] if score_status else 0 if cpu_started is None else None,
            resources_closed=not remaining and watch is not None and watch.returncode==0,remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and C.read(root/'lifecycle_v1.json')['resources_closed'],'Isolated quality stopped; no automatic retry')
    C.sources(p);C.label_barrier(p,token,root)
    metrics=C.read(root/'paired_metrics_v1.json');decision=C.read(root/'quality_decision_v1.json')
    score_status=C.read(root/'scorer_status_v1.json')
    require(score_status['failure'] is None and score_status['development_label_payload_reads']==16,'Exact successful scorer read count')
    require(metrics['protocol_sha256']==decision['protocol_sha256']==C.digest(p) and metrics['attempt_nonce']==decision['attempt_nonce']==token['nonce']
        and metrics['unique_opened_label_reads']==16 and len(metrics['cases'])==32,'Complete actual original CPU score')
    old={(x['clip'],x['seed']):x['candidate'] for x in C.read(p['cached_C32_metrics_binding']['path'])['cases']}
    expected=Q.evaluate(metrics['cases'],p['data']['development'],old,origin='prospective_quality');expected.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
    require(decision==expected,'Original quality decision independently recomputed')
    complete=dict(schema='c010_isolated_quality_completion_v1',status='ISOLATED_U_W32_QUALITY_COMPLETE',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],fields=51200,AD=0,updates=0,
        graph_captures=1088,warmup_block_forwards=3264,graph_replay_requests=870400,resources_closed=True,decision=decision['decision'],default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/f) for f in ('worker_result_v1.json','capture_index_v1.json','case_exit_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json','scorer_status_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Quality final publication budget')
    bounded_json(root/'completion_v1.json',complete);print(dict(status=complete['status'],decision=complete['decision']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','case-worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    for name in ('protocol','scope','out','token'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(C.DEFAULT if a.protocol is None else a.protocol)
        require(all(p[k] is True for k in Q.FLAGS),'Isolated quality template disabled')
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.case_worker or a.scorer:child_stage(p,a.token,a.token_sha,'case' if a.case_worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
