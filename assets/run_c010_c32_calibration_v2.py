"""Bounded C32 owner/worker. Default protocol is disabled; no fixture CLI.

Requires a separately bound, single-use C32 user-start scope. This entry never
creates authorization, enables protocols, retries or extends the32-step budget.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_c32_runtime_v2 import load,sources,admit,claim,digest,read,drive,classify,publication_fits
from utils.c010_es_owned_process import (bounded_json,file_binding,make_token,python_command,
    WindowsJob,await_release,supervise_stage,watchdog,Identity,output_sizes,require)
from utils.c010_ce_live_outputs import LiveResourceGuard


def worker(p,path,sha):
    token=await_release(path,sha,'worker');admit(p,token.get('launch_admission'));sources(p)
    require(token['protocol_sha256']==digest(p) and token['protocol_file']==p['protocol_file']
            and token['limits']==p['limits'],'Exact C32 owner token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True)
    guard=LiveResourceGuard(token,job);last=[float('-inf')]
    from utils.c010_c32_real_ports import RealPorts
    def check():
        now=time.monotonic()
        require(now<token['worker_deadline'] and not (root/'STOP').exists(),'C32 absolute deadline/STOP')
        if now-last[0]>=.25:guard.sample('worker_deadline');last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes']
                    and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'C32 GPU bounds')
    try:
        with (root/'field_update_events_v1.jsonl').open('x',encoding='utf-8',buffering=1) as stream:
            def event(row):stream.write(json.dumps(dict(row,elapsed_from_owner=time.monotonic()-token['start']),allow_nan=False)+'\n')
            drive(p,RealPorts(p,root,token,check),check,event)
    except BaseException as exc:
        bounded_json(root/'worker_exception_v1.json',dict(type=type(exc).__name__,message=str(exc),
            counters_must_be_read_from_worker_result_or_events=True,automatic_retry=False))
        raise
    finally:job.close()


def run(p,output,authorization):
    admit(p,authorization);sources(p);claim(p,authorization)
    root=Path(output).resolve();require(root.parent.exists(),'Existing output parent required');root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']))
    token.update(protocol_file=p['protocol_file'],launch_admission=authorization,comparison_namespace='c010_C32_calibration_v1')
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(mode):return python_command(Path(__file__),['--'+mode,'--protocol',p['protocol_file'],
        '--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None and time.monotonic()<token['worker_deadline'],'C32 watcher or absolute worker deadline')
                return prior('worker_deadline')
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced C32 watchdog cleanup')
        job.close()
        lifecycle=dict(schema='c010_C32_owner_lifecycle_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
            failure=failure,resources_closed=not remaining and watch is not None and watch.returncode==0,
            remaining_job_PIDs=remaining,peak_job_RSS_bytes=guard.peak_RSS,owned_stage_seconds=time.monotonic()-token['start'],
            automatic_retry=False,queued_actions=[])
        bounded_json(root/'owner_lifecycle_v1.json',lifecycle)
    require(failure is None and lifecycle['resources_closed'],'C32 stopped; never retry automatically')
    readback_start=time.monotonic()
    def check_readback():
        require(time.monotonic()<token['owner_deadline'] and time.monotonic()-readback_start<p['limits']['CPU_readback_seconds'],
                'C32 original owner/readback deadline')
        total,logs=output_sizes(root)
        require(total<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'C32 final output/log caps')
    try:
        result=read(root/'worker_result_v1.json')
        require(result['origin']=='prospective_run' and result['protocol_sha256']==digest(p)
                and result['attempt_nonce']==token['nonce'] and result['actual_model_calls']==result['fields']==384
                and result['actual_optimizer_updates']==result['updates']==32,'Actual C32 source/counters')
        child=read(root/'worker_owner_receipt_v1.json')
        require(child['failure'] is None and child['return_code']==0 and not Identity(**child['child']).alive(),
                'C32 exact child exited')
        decision=classify(p,result)
        from utils.c010_c32_real_ports import audit_saved
        artifacts=audit_saved(p,root,result,check_readback);sources(p);check_readback()
        bounded_json(root/'CPU_artifact_readback_v1.json',artifacts)
        bounded_json(root/'calibration_decision_v1.json',decision);check_readback()
        complete=dict(schema='c010_C32_completion_v1',status='CALIBRATION_COMPLETE_NOT_MOTION_QUALITY_ADMISSION',
            protocol_sha256=digest(p),attempt_nonce=token['nonce'],actual_model_calls=384,actual_updates=32,
            resources_closed=True,owner_seconds=time.monotonic()-token['start'],calibration_decision=decision['status'],
            quality_evaluated=False,producer_authenticated=False,automatic_extension=False,queued_actions=[],
            bindings=[file_binding(root/name) for name in ('owner_token_v1.json','owner_lifecycle_v1.json',
                'worker_result_v1.json','CPU_artifact_readback_v1.json','calibration_decision_v1.json')])
        total,logs=output_sizes(root);publication_fits(p,complete,total,logs);check_readback()
        bounded_json(root/'completion_v1.json',complete);print(json.dumps(complete),flush=True)
        return complete
    except BaseException as exc:
        bounded_json(root/'completion_failure_v1.json',dict(status='NOT_ADMITTED',type=type(exc).__name__,message=str(exc),queued_actions=[]));raise


def main():
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('describe','run','worker','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--authorization',type=Path)
    q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args();p=load(a.protocol)
    if a.describe:
        print(json.dumps(dict(status=p['status'],execution_enabled=p['execution_enabled'],updates=p['updates'],field_cap=p['field_cap'])));return
    require(p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is True,
            'C32 disabled before authorization/token/output/model access')
    if a.run:run(p,a.out,None if a.authorization is None else file_binding(a.authorization))
    elif a.worker:worker(p,a.token,a.token_sha)
    else:
        t=read(a.token);require(t['protocol_sha256']==digest(p) and t['protocol_file']==p['protocol_file'],'C32 watchdog protocol')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
