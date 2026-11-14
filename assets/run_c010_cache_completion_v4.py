"""One missing case plus immutable31 cache, original scoring; disabled default."""
import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_cache_completion_contract_v4 as C
from utils import c010_x2_quality_contract_v1 as Q
from assets import run_c010_isolated_quality_v1 as R
from utils.c010_ce_live_outputs import LiveResourceGuard
from utils.c010_es_owned_process import bounded_json,file_binding,require,make_token,WindowsJob,python_command,supervise_stage,watchdog,output_sizes


def build_protocol(path):
    d=C.read(C.DESIGN);base=C.SOURCE.load(d['source_attempt_binding']['path']);p=copy.deepcopy(base)
    limits=dict(base['limits']);limits.update(worker_seconds=480,watchdog_seconds=540,owner_seconds=600)
    p.update(schema='c010_cache_completion_protocol_v4',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        limits=limits,field_cap=1600,new_case_indices=[31],reused_case_indices=list(range(31)),combined_evidence_fields=51200,
        cache_design_binding=file_binding(C.DESIGN),old_protocol_binding=d['source_attempt_binding'],reuse_audit_binding=d['stopped_audit_binding'])
    additions=[file_binding(x) for x in (__file__,ROOT/'utils/c010_cache_completion_contract_v4.py',C.DESIGN)]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+additions}.values());return p


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,build_protocol(C.DEFAULT));p=C.load();C.cached(p)
    print(dict(status='CACHE31_PLUS1_IMPLEMENTED_DISABLED',new_fields=0,updates=0))


@contextmanager
def runtime_binding():
    contract,script=R.C,R.__file__
    try:
        R.C=C;R.__file__=__file__
        # Only the single-root provenance check changes. Physical metric and
        # Q.evaluate function bodies remain the original frozen implementation.
        with patch.object(Q,'index_check',C.index_check):yield
    finally:R.C=contract;R.__file__=script


def field_accounting(root):
    f=Path(root)/'control_31/worker_result_v1.json';w=C.read(f) if f.exists() else {}
    n=w.get('fields',w.get('attempted_fields'))
    known=type(n) is int and 0<=n<=1600
    return dict(new_attempted_fields_exact=n if known else None,new_attempted_fields_lower_bound=n if known else 0,new_attempted_fields_upper_bound=n if known else 1600)


def run(p,output,scope):
    C.admit(p,scope);C.sources(p);C.cached(p);require('torch' not in sys.modules,'CPU-only new owner')
    resources=R.preflight(p);used=Path(scope['path'])
    bounded_json(used.with_name(used.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    root=Path(output).resolve();root.mkdir(exist_ok=False);bounded_json(root/'prelaunch_resources_v4.json',resources)
    t=make_token(root,dict(protocol_sha256=C.digest(p),limits=p['limits']));t.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,t)
    def command(mode,tp):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(tp),'--token-sha',file_binding(tp)['sha256']],venv_root=ROOT/'.venv')
    job=WindowsJob(t['job_name']);guard=LiveResourceGuard(t,job);watch=None;failure=None;cpu_start=None;accepted=False
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog',path),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        def global_check():
            require(watch.poll() is None,'Owned watchdog alive');guard.sample('worker_deadline')
            if cpu_start is not None:require(time.monotonic()-cpu_start<p['limits']['CPU_scoring_seconds'],'Original120s CPU scoring cap')
        control=root/'control_31';control.mkdir();ct=C.case_token(p,t,31,__import__('os').urandom(24).hex(),time.monotonic());cp=control/'owner_token_v1.json';bounded_json(cp,ct)
        class CaseGuard:
            def sample(self,*a,**kw):global_check();require(time.monotonic()<ct['worker_deadline'],'Missing case absolute deadline')
            @property
            def peak_RSS(self):return guard.peak_RSS
        supervise_stage(command('case-worker',cp),'worker',ct,cp,job,cwd=ROOT,guard=CaseGuard())
        C.check_case_exit(p,t,31);accepted=True;index,generation=C.evidence(p,t,root)
        bounded_json(root/'capture_index_v1.json',index);bounded_json(root/'worker_result_v1.json',generation)
        C.label_barrier(p,t,root);C.sources(p);global_check();cpu_start=time.monotonic()
        class ScoreGuard:
            def sample(self,*a,**kw):global_check()
            @property
            def peak_RSS(self):return guard.peak_RSS
        supervise_stage(command('scorer',path),'scorer',t,path,job,cwd=ROOT,guard=ScoreGuard())
        C.label_barrier(p,t,root);global_check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        deadline=time.monotonic()+10
        while job.members() and time.monotonic()<deadline:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Watchdog did not finish')
        job.close();status=C.read(root/'scorer_status_v1.json') if (root/'scorer_status_v1.json').exists() else None
        bounded_json(root/'lifecycle_v4.json',dict(protocol_sha256=C.digest(p),attempt_nonce=t['nonce'],failure=failure,new_case_completed=accepted,
            **field_accounting(root),reused_cases=31,reused_fields=49600,scorer_started=cpu_start is not None,
            development_label_payload_reads=status['development_label_payload_reads'] if status else 0 if cpu_start is None else None,
            resources_closed=not remaining and watch is not None and watch.returncode==0,remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-t['start'],automatic_retry=False,queued_actions=[]))
    require(failure is None and C.read(root/'lifecycle_v4.json')['resources_closed'],'Cache completion stopped; no automatic retry')
    C.sources(p);C.label_barrier(p,t,root);metrics=C.read(root/'paired_metrics_v1.json');decision=C.read(root/'quality_decision_v1.json');status=C.read(root/'scorer_status_v1.json')
    require(status['failure'] is None and status['development_label_payload_reads']==16 and metrics['unique_opened_label_reads']==16
        and len(metrics['cases'])==32 and all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==t['nonce'] for x in (metrics,decision)),'Complete original32 score identity')
    old={(x['clip'],x['seed']):x['candidate'] for x in C.read(p['cached_C32_metrics_binding']['path'])['cases']}
    expected=Q.evaluate(metrics['cases'],p['data']['development'],old,origin='prospective_quality');expected.update(protocol_sha256=C.digest(p),attempt_nonce=t['nonce'])
    require(decision==expected,'Unchanged original quality decision independently recomputed')
    total,logs=output_sizes(root);require(time.monotonic()<t['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Completion publication budget')
    bounded_json(root/'completion_v4.json',dict(schema='c010_cache_completion_v4',status='CACHE31_PLUS1_ORIGINAL32_QUALITY_COMPLETE',protocol_sha256=C.digest(p),attempt_nonce=t['nonce'],
        new_fields=1600,reused_fields=49600,combined_evidence_fields=51200,AD=0,updates=0,resources_closed=True,decision=decision['decision'],default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','capture_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json','scorer_status_v1.json','lifecycle_v4.json')]))
    print(dict(status='CACHE31_PLUS1_ORIGINAL32_QUALITY_COMPLETE',decision=decision['decision']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','case-worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(C.DEFAULT if a.protocol is None else a.protocol);require(p['execution_enabled'] is p['execution_ready'] is True,'Disabled template')
        with runtime_binding():
            if a.run:run(p,a.out,file_binding(a.scope))
            elif a.case_worker or a.scorer:R.child_stage(p,a.token,a.token_sha,'case' if a.case_worker else 'scorer')
            else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
