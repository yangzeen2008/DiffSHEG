"""Independent E32 fixed16 quality. Template has no trained endpoint."""
from pathlib import Path
import argparse,json,math,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_E32_quality_contract_v2 as C
from utils import c010_E32_quality_preflight_v2 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,make_token,python_command,WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard


def stage(p,path,sha,kind):
    require(all(p[k] is True for k in C.FLAGS),'E32 quality disabled before stage release')
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact quality-only token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=FastLiveResourceGuard(token,job);started=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Quality shared deadline/STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Quality CPU deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Quality GPU cap')
    try:
        if kind=='worker':Q.generate(p,token,root,check)
        else:Q.score(p,token,root,check)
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
            worker_binding=file_binding(root/'generation_result_v1.json')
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
    auth=Path(scope['path']);bounded_json(auth.with_name(auth.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    token=owned(p,output,scope);root=Path(token['output_dir']);C.sources(p);C.label_barrier(p,token,root)
    metrics=C.read(root/'paired_metrics_v1.json');strength=C.read(root/'strength_v1.json');saved=C.read(root/'quality_decision_v1.json');status=C.read(root/'scorer_status_v1.json');life=C.read(root/'lifecycle_v1.json')
    preflight=C.read(root/'raw_preflight_v2.json')
    require(preflight['status']=='ALL16_RAW_CAPTURE_PREFLIGHT_PASS_NOT_METRICS' and preflight['origin']=='prospective_quality' and preflight['validated_cases']==16 and preflight['label_payload_reads']==0 and preflight['protocol_sha256']==C.digest(p) and preflight['attempt_nonce']==token['nonce'],'Actual full raw preflight before metrics')
    require([r['identity'] for r in preflight['cases']]==[t['identity'] for t in p['cases']],'Exact all16 preflight support')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (metrics,strength,saved,status,life)),'Common quality provenance')
    require(status['failure'] is None and status['label_requests']==status['label_returns']==metrics['label_reads']==16 and metrics['origin']=='prospective_quality' and metrics['AD']==metrics['updates']==0,'Complete actual zero-update CPU score')
    summary=Q.summarize_strength(strength['cases'],p['data']['development']);require(summary==strength['summary'],'Exact saved strength pooling')
    expected=Q.decide(metrics['cases'],C.read(p['C32_metrics_binding']['path'])['cases'],p['data']['development'],summary,origin='prospective_quality')
    expected.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce']);require(expected==saved,'Exact original quality and C32 comparison readback')
    for ordinal,t in enumerate(p['cases'],1):require(C.read(root/f'label_read_{ordinal:02d}.json')==dict(identity=t['identity'],ordinal=ordinal,protocol_sha256=C.digest(p),attempt_nonce=token['nonce']),'Ordered unique label receipts')
    complete=dict(schema='c010_E32_fixed16_quality_completion_v1',status='E32_FIXED16_QUALITY_COMPLETE_NOT_INDEPENDENT_CONFIRMATION',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],fields=25600,AD=0,updates=0,resources_closed=True,decision=saved['decision'],default_promotion=False,queued_actions=[],bindings=[file_binding(root/n) for n in ('owner_token_v1.json','generation_result_v1.json','capture_index_v1.json','paired_metrics_v1.json','strength_v1.json','quality_decision_v1.json','scorer_status_v1.json','lifecycle_v1.json','raw_preflight_v2.json')])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+len(json.dumps(complete).encode('utf8'))+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Quality completion bounds')
    bounded_json(root/'completion_v1.json',complete);print(json.dumps(dict(status=complete['status'],decision=saved['decision'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','bind','describe','run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','out','scope','token','learning-root'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:
        C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build());C.load();print(json.dumps(dict(status='E32_QUALITY_TEMPLATE_PREPARED_NO_ENDPOINT',new_fields=0)));return
    if a.bind:
        require(a.protocol is not None and a.protocol.resolve()!=C.DEFAULT.resolve(),'Exclusive separate bound quality protocol path')
        endpoint=C.bind_endpoint(a.learning_root);bounded_json(a.protocol,C.build(a.protocol,endpoint));C.load(a.protocol);print(json.dumps(dict(status='E32_QUALITY_BOUND_DISABLED',new_fields=0)));return
    p=C.load(C.DEFAULT if a.protocol is None else a.protocol)
    if a.describe:print(json.dumps(dict(status=p['status'],endpoint_bound=p['endpoint'] is not None,execution_enabled=p['execution_enabled'],fields=25600,AD=0,updates=0)));return
    require(all(p[k] is True for k in C.FLAGS),'E32 quality disabled before scope,token,output,model or labels')
    if a.run:run(p,a.out,file_binding(a.scope))
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=C.read(a.token);C.admit(p,t['launch_scope']);require(t['protocol_sha256']==C.digest(p),'Exact quality watchdog scope')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
