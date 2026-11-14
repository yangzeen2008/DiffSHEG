"""Independent E32 learning-only owner. Default disabled; no quality launcher."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_e32_runtime_v1 as C
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard


def stage(p,path,sha,kind):
    require(all(p[k] is True for k in C.FLAGS),'E32 stage disabled before token or model')
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact E32 owner token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True)
    guard=FastLiveResourceGuard(token,job);started=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'E32 absolute shared deadline/STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'E32 CPU readback bound')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'E32 GPU allocator caps')
    try:
        if kind=='worker':
            from utils.c010_e32_real_ports_v1 import RealPorts
            with (root/'progress_v1.jsonl').open('x',encoding='utf8',buffering=1) as stream:
                def event(row):stream.write(json.dumps(dict(row,elapsed=time.monotonic()-token['start']),allow_nan=False)+'\n')
                C.drive(p,RealPorts(p,token,root,check,event),check,event)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']='-1'
            child=C.read(root/'worker_owner_receipt_v1.json')
            require(child['return_code']==0 and child['failure'] is None and not Identity(**child['child']).alive(),'E32 worker exited before artifact readback')
            w=C.read(root/'worker_result_v1.json')
            require(w['schema']=='c010_E32_worker_v1' and w['origin']=='prospective_learning' and w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'],'Own new actual E32 worker')
            from utils.c010_e32_real_ports_v1 import audit_saved
            r=audit_saved(p,root,w,check);C.sources(p);check()
            r.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'))
            bounded_json(root/'CPU_readback_v1.json',r)
    finally:job.close()


def owned(p,output,scope):
    """Existing Job/handshake/watchdog primitives, explicit pinned census guard."""
    root=Path(output).resolve();require(root.parent.exists(),'Existing E32 output parent');root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=C.digest(p),limits=p['limits']))
    token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(mode):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=FastLiveResourceGuard(token,job);watch=None;failure=None;cpu=[None]
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None,'E32 watchdog ended before stages')
                if cpu[0] is not None:require(time.monotonic()-cpu[0]<p['limits']['CPU_scoring_seconds'],'E32 owner readback deadline')
                return prior(kind)
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
            worker_binding=file_binding(root/'worker_result_v1.json')
            cpu[0]=time.monotonic();supervise_stage(command('scorer'),'scorer',token,path,job,cwd=ROOT,guard=guard)
            require(file_binding(worker_binding['path'])==worker_binding,'E32 worker result changed during CPU readback')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced E32 watchdog cleanup')
        job.close()
        bounded_json(root/'lifecycle_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,
            resources_closed=not remaining and watch is not None and watch.returncode==0,remaining_job_PIDs=remaining,
            peak_job_RSS_bytes=guard.peak_RSS,owner_seconds=time.monotonic()-token['start'],automatic_retry=False,queued_actions=[]))
        if failure is not None:
            try:accounting=C.journal_accounting(root/'progress_v1.jsonl')
            except BaseException as exc:accounting=dict(status='JOURNAL_UNREADABLE_NO_PRECISE_COUNTS',error=type(exc).__name__+':'+str(exc))
            bounded_json(root/'failure_accounting_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],accounting=accounting,failure=failure,automatic_retry=False))
    require(failure is None and C.read(root/'lifecycle_v1.json')['resources_closed'],'E32 stopped;no automatic retry or extension')
    for kind in ('worker','scorer'):
        child=C.read(root/(kind+'_owner_receipt_v1.json'))
        require(child['return_code']==0 and child['failure'] is None and not Identity(**child['child']).alive(),'Exact E32 stage identity gone')
    return token


def run(p,output,scope):
    C.admit(p,scope);C.sources(p)
    # No start record is ever created by this entrypoint.
    auth=Path(scope['path']);bounded_json(auth.with_name(auth.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    token=owned(p,output,scope);root=Path(token['output_dir'])
    w=C.read(root/'worker_result_v1.json');r=C.read(root/'CPU_readback_v1.json');life=C.read(root/'lifecycle_v1.json')
    require(w['status']=='E32_LEARNING_COMPLETE_NOT_QUALITY' and w['origin']=='prospective_learning'
        and r['status']=='E32_HEAD_ADAM_GRADIENT_READBACK_PASS_NOT_QUALITY','Actual E32 learning/readback,not synthetic data')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,life)) and r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Complete E32 identity chain')
    C.sources(p)
    for b in [x['binding'] for x in w['snapshots']]+[x['binding'] for x in w['gradient_traces']]:require(file_binding(b['path'])==b,'E32 artifacts unchanged after CPU readback')
    complete=dict(schema='c010_E32_learning_completion_v1',status='E32_LEARNING_COMPLETE_NOT_QUALITY_OR_SUFFICIENCY',
        protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],fields=166432,AD=32,updates=32,
        resources_closed=True,quality_evaluated=False,training_sufficiency_established=False,automatic_extension=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('owner_token_v1.json','worker_result_v1.json','CPU_readback_v1.json','E8_replay_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root)
    require(time.monotonic()<token['owner_deadline'] and total+len(json.dumps(complete).encode('utf8'))+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Bounded E32 final publication')
    bounded_json(root/'completion_v1.json',complete)
    print(json.dumps(dict(status=complete['status'],quality_auto_start=False)))


def main():
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','describe','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    for name in ('protocol','out','scope','token'):q.add_argument('--'+name,type=Path)
    q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:
        C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build());C.load()
        print(json.dumps(dict(status='E32_RUNTIME_PREPARED_DISABLED',actual_fields=0,actual_updates=0)));return
    p=C.load(C.DEFAULT if a.protocol is None else a.protocol)
    if a.describe:
        print(json.dumps(dict(status=p['status'],execution_enabled=p['execution_enabled'],fields=p['field_cap'],updates=p['updates'])));return
    require(all(p[k] is True for k in C.FLAGS),'E32 disabled before scope,token,output or model')
    if a.run:run(p,a.out,file_binding(a.scope))
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=C.read(a.token);C.admit(p,t['launch_scope']);require(t['protocol_sha256']==C.digest(p),'Exact E32 watchdog scope')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
