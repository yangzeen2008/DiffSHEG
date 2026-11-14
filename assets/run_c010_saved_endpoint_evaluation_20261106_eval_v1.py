"""One explicitly confirmed fixed pair; an outer supervisor owns one owner.

No retries, smoke, resumes, extensions, extra research calls or import-time run.
This entry is scoped to the named plan, fresh output and exclusive claim.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_saved_endpoint_evaluation_runtime_20261106_eval_v1 as R
import psutil

RUN_ID='c010_saved_endpoint_evaluation_20261106_eval_v1'
PREP=ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v1'
OUT=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v1'
CLAIM=PREP/'exclusive_launch_claim_v1.json'


def save(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode()
    R.require(len(raw)<=1<<20,'Bounded supervisor metadata')
    with (PREP/name).open('xb') as stream:stream.write(raw)


def load_plan():
    plan=R.read_json(PREP/'active_plan_v1.json');permit=R.read_json(PREP/'single_attempt_permit_v1.json')
    R.closed_gate(plan,permit)
    R.require(plan['activation_id']==RUN_ID and Path(permit['output_root']).resolve()==OUT.resolve(),'Named pair')
    for row in plan['runtime_source_bindings']:R.checked(row)
    return plan,permit


def owner():
    plan,permit=load_plan()
    claim=R.read_json(CLAIM)
    supervisor=psutil.Process(claim['supervisor_pid'])
    R.require(claim['run_id']==RUN_ID and supervisor.create_time()==claim['supervisor_create_time']
        and supervisor.is_running() and supervisor.pid in [p.pid for p in psutil.Process().parents()],
        'Only the live exclusive supervisor may create the owner')
    R.owner_main(plan,permit)


def latest_event():
    path=OUT/'events.jsonl'
    if not path.is_file():return None
    with path.open('rb') as stream:
        size=path.stat().st_size;stream.seek(max(0,size-65536));raw=stream.read(65536)
    for line in reversed(raw.splitlines()):
        try:
            row=json.loads(line)
            return {key:row.get(key) for key in ('event','phase','elapsed_seconds','model_calls',
                'training_model_calls','generation_model_calls','update_attempts','completed_updates')}
        except (ValueError,UnicodeError):pass
    return None


def supervise():
    plan,permit=load_plan()
    R.require(not OUT.exists() and not CLAIM.exists(),'Single attempt only; no retry/resume')
    started=time.monotonic();me=psutil.Process()
    save(CLAIM.name,dict(run_id=RUN_ID,supervisor_pid=me.pid,supervisor_create_time=me.create_time(),
        started_monotonic=started,absolute_total_seconds=4800,protocol_sha256=R.digest(plan),
        actual_owner_launches_allowed=1,automatic_retry=False))
    child=None;sink=None;pump=None;known={};error=None;cleanup_errors=[];peak_rss=0;last_print=0.
    try:
        sink=R.BoundedBootstrapSink(PREP/'owner_console_v1.txt',1<<20)
        child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--owner'],
            cwd=ROOT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        pump=R.PipePump(child.stdout,sink);pump.start()
        while child.poll() is None:
            now=time.monotonic();R.require(now<started+4800,'Single fixed outer deadline')
            peak_rss=max(peak_rss,R.observe_tree(child,known))
            R.require(pump.error is None,'Owner console bounded pump failure')
            if now-last_print>=20:
                row=latest_event()
                print(json.dumps(dict(kind='PROGRESS',owner_elapsed_seconds=round(now-started,2),event=row)),flush=True)
                last_print=now
            time.sleep(.2)
        pump.close();R.require(child.returncode==0,'Owner stopped; no automatic retry')
        receipt=R.read_json(OUT/'owner_result_v1.json')
        R.require(receipt['status']=='OWNED_ATTEMPT_CLOSED_NOT_SCIENTIFIC_ADMISSION','Owner cleanup must complete')
        metrics=R.read_json(OUT/'metrics_result.json')
        R.require(metrics['status']=='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION',
            'Complete fixed pair, fixed risk and numerical quality')
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
        if OUT.is_dir() and not (OUT/'STOP_REQUESTED').exists():
            with (OUT/'STOP_REQUESTED').open('xb') as stream:
                stream.write(json.dumps(dict(reason=error,origin='exclusive_outer_supervisor')).encode())
    finally:
        if child is not None:
            for action in (lambda:R.observe_tree(child,known,enforce=False),
                           lambda:R.stop_known(known,min(started+4800,time.monotonic()+5)),
                           lambda:child.wait(timeout=5)):
                try:action()
                except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if pump is not None:
            try:pump.close()
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if sink is not None:
            try:sink.close()
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        exits=R._owned_exit_observation(known)
        receipt=dict(status='STOP_NO_AUTOMATIC_RETRY' if error or cleanup_errors else 'SAVED_ENDPOINT_EVALUATION_COMPLETE',
            run_id=RUN_ID,error=error,cleanup_errors=cleanup_errors,elapsed_seconds=time.monotonic()-started,
            owner_returncode=None if child is None else child.returncode,actual_owner_launches=int(child is not None),
            peak_sampled_owned_tree_RSS_bytes=peak_rss,owned_exit_observation=exits,
            final_observed_event=latest_event(),automatic_retry=False,automatic_resume=False,automatic_extension=False)
        save('supervisor_result_v1.json',receipt)
        print(json.dumps(dict(kind='FINAL',status=receipt['status'],elapsed_seconds=receipt['elapsed_seconds'],
            error=error,owned_identities_exited=exits['all_recorded_owned_identities_exited'])),flush=True)
    R.require(error is None and not cleanup_errors,'Fixed pair STOP; preserve evidence; do not relaunch')


if __name__=='__main__':
    if sys.argv[1:]==['--owner']:owner()
    else:
        R.require(sys.argv[1:]==['--start-single'],'Only the named single-attempt entry')
        supervise()
