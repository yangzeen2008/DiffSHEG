"""Prepared v2 synthetic control fixture; correct v1 observer race, never rerun v1.

Exercises unchanged runtime transport/identity/cleanup primitives with this
file's dummy children only. Does not invoke owner_main, child_main, Context,
RuntimeIO, the backend, any numerical library or a research payload.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_owned_runtime_control_v1 as R
import psutil

OUT=ROOT/'logs/c010_owned_control_fixture_CPU_20261103_v2'
CASES=('stdout_overflow','stall','stop_descendants')
TOTAL_SECONDS,CASE_SECONDS,RSS_CAP,OUTPUT_CAP=60,10,256<<20,1<<20
LOG_CAP=4096


def check(ok,message):
    if not ok:raise RuntimeError(message)


def source_binding(path):
    path=Path(path).resolve()
    check(path.suffix.lower() in ('.py','.json','.jsonl','.md','.txt') or path.name=='STOP_REQUESTED',
          'Only pinned source or metadata')
    check('sealed' not in str(path).lower(),'No sealed output')
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(binding):
    check(source_binding(binding['path'])=={k:binding[k] for k in ('path','bytes','sha256')},'Frozen source/metadata changed')


def save(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode()
    check(len(raw)<=256<<10,'Bounded fixture receipt')
    check(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())+len(raw)<=OUTPUT_CAP,'Fixture total output cap')
    with (OUT/name).open('xb') as stream:stream.write(raw)


def command(mode):
    return [sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),mode]


def emit(value):
    sys.stdout.buffer.write(R.PREFIX+json.dumps(value,separators=(',',':')).encode()+b'\n')
    sys.stdout.buffer.flush()


def dummy(mode):
    check(mode in CASES,'Only fixed dummy cases')
    identity=R.current_identity()
    emit(dict(kind='HELLO',**identity))
    raw=sys.stdin.buffer.readline(1025)
    check(len(raw)<=1024 and raw.endswith(b'\n'),'Bounded synthetic instruction')
    grant=json.loads(raw)
    check(grant['origin']=='SYNTHETIC_CONTROL_ONLY' and grant['mode']==mode,'No research grant accepted')
    check(not R.LIVE_OWNED_RUNTIME_ENABLED,'Real runtime must remain disabled')
    extra={}
    if mode=='stop_descendants':
        leaf=subprocess.Popen(command('--leaf'),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        line=leaf.stdout.readline(1025)
        check(len(line)<=1024 and line.endswith(b'\n'),'Bounded leaf identity')
        identity_leaf=json.loads(line)
        actual=R.verify_descendant(leaf,identity_leaf)
        extra=dict(leaf_pid=actual.pid,leaf_create_time=actual.create_time(),leaf_launcher_pid=leaf.pid)
    emit(dict(kind='PROGRESS',seq=0,nonce=grant['token'],pid=identity['pid'],phase='SYNTHETIC_'+mode,
              phase_deadline=None,counts=None,**extra))
    if mode=='stdout_overflow':
        sys.stdout.buffer.write(b'x'*16384+b'\n');sys.stdout.buffer.flush()
    elif mode=='handshake':
        sys.stdout.buffer.write(b'synthetic-control-handshake\n');sys.stdout.buffer.flush()
    if mode in ('stall','stop_descendants'):
        time.sleep(30)  # Deliberately ignores STOP and exceeds the scenario cap.
    else:
        check(sys.stdin.buffer.readline(16)==b'EXIT\n','Bounded dummy exit instruction')
    check(not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules),
          'No numerical or research imports in dummy')


def one_case(mode,whole_started):
    start=time.monotonic();deadline=min(start+CASE_SECONDS,whole_started+TOTAL_SECONDS-5)
    known={};child=None;pump=None;sink=None;peak=0;expected=None;error=None;cleanup_errors=[]
    identity_verified=False;wrong_time_rejected=False;wrong_time_cleanup_skipped=False;leaf_verified=False
    observed_stop=False;watchdog_stop=False;frame=None;observed_pump_error=None;PID_exit_observations=[]

    def poll():
        nonlocal peak
        check(time.monotonic()<deadline,'Scenario absolute deadline')
        check(time.monotonic()<whole_started+TOTAL_SECONDS-5,'Fixture active deadline')
        rss=psutil.Process().memory_info().rss+R.observe_tree(child,known,enforce=False)
        peak=max(peak,rss);check(rss<=RSS_CAP,'Fixture owner plus descendant RSS cap')
        check(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<=OUTPUT_CAP,'Fixture sampled output cap')

    try:
        sink=R.BoundedBootstrapSink(OUT/(mode+'.txt'),LOG_CAP)
        child=subprocess.Popen(command('--dummy='+mode),cwd=ROOT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        poll()
        token=secrets.token_hex(16)
        pump=R.PipePump(child.stdout,sink,token);pump.start()
        while pump.hello.empty():
            poll();check(child.poll() is None and pump.error is None,'Dummy handshake failure');time.sleep(.01)
        hello=pump.hello.get_nowait();subject=R.verify_descendant(child,hello)
        known[subject.pid]=subject.create_time();identity_verified=True
        # Same live child, no extra scenario or process: verify exact-time guard.
        if mode=='handshake':
            try:R.verify_descendant(child,dict(hello,create_time=hello['create_time']+1))
            except RuntimeError as exc:
                check(str(exc)=='Original live child','Expected identity rejection');wrong_time_rejected=True
            check(wrong_time_rejected,'Wrong creation time must be rejected')
            R.stop_known({subject.pid:subject.create_time()+1},deadline)
            check(subject.is_running(),'Mismatched creation-time entry must not be killed')
            wrong_time_cleanup_skipped=True
        raw=json.dumps(dict(origin='SYNTHETIC_CONTROL_ONLY',mode=mode,token=token)).encode()+b'\n'
        check(len(raw)<=1024,'Synthetic instruction cap')
        child.stdin.write(raw);child.stdin.flush()
        while True:
            poll()
            # Read the error first, then progress. The pump writes progress before
            # any later stdout failure; use this coherent observed ordering rather
            # than re-reading an asynchronous error in a stale while condition.
            pump_error=pump.error
            progress=pump.latest
            if progress is not None:
                check(pump_error is None or (mode=='stdout_overflow' and
                    pump_error=='RuntimeError: Bounded startup stdout'),'Unexpected pump error after progress')
                break
            check(child.poll() is None and pump_error is None,'Dummy progress failure')
            time.sleep(.01)
        frame={k:v for k,v in progress.items() if k!='nonce'}
        check(frame['pid']==subject.pid and frame['phase']=='SYNTHETIC_'+mode,'Bound dummy progress')
        if mode=='handshake':
            child.stdin.write(b'EXIT\n');child.stdin.flush();child.stdin.close()
            while child.poll() is None:poll();time.sleep(.01)
            check(child.returncode==0,'Normal dummy exit')
            pump.close(seconds=max(0,deadline-time.monotonic()))
            check((OUT/(mode+'.txt')).read_bytes()==b'synthetic-control-handshake\n','Control frames excluded from plain log')
            expected='NORMAL_HANDSHAKE_AND_CREATE_TIME_GUARDS'
        elif mode=='stdout_overflow':
            while pump.error is None:poll();time.sleep(.01)
            observed_pump_error=pump.error
            check(pump.error=='RuntimeError: Bounded startup stdout','Exact bounded sink rejection')
            check(sink.bytes<=LOG_CAP,'No persisted log overflow')
            watchdog_stop=True;expected='STDOUT_CAP_REJECTED_THEN_OWNED_CLEANUP'
        elif mode=='stall':
            # The dummy emits no heartbeat/exit. The CPU fixture supervisor is
            # independent of it and applies a shorter fixed deadline.
            stall_deadline=time.monotonic()+.6
            while time.monotonic()<stall_deadline:
                poll();check(child.poll() is None and pump.error is None,'Noncooperative dummy remains live');time.sleep(.02)
            watchdog_stop=True;expected='NONCOOPERATIVE_STALL_DEADLINE_THEN_OWNED_CLEANUP'
        else:
            leaf_pid=frame['leaf_pid'];leaf=psutil.Process(leaf_pid)
            check(leaf.create_time()==frame['leaf_create_time'] and subject.pid in [p.pid for p in leaf.parents()],
                  'Live owned grandchild before STOP')
            poll();check(known.get(leaf_pid)==leaf.create_time(),'Actual grandchild recorded before STOP')
            leaf_verified=True
            save('SYNTHETIC_STOP_REQUESTED.json',dict(origin='SYNTHETIC_CONTROL_ONLY',reason='Fixed STOP fixture',
                research_activation=False))
            check((OUT/'SYNTHETIC_STOP_REQUESTED.json').is_file(),'Fixture supervisor observes synthetic STOP')
            observed_stop=True;watchdog_stop=True;expected='STOP_WITH_LIVE_OWNED_DESCENDANTS_THEN_CLEANUP'
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
    finally:
        cleanup_started=time.monotonic()
        if child is not None:
            for action in (lambda:R.observe_tree(child,known,enforce=False),
                           lambda:R.stop_known(known,min(deadline,whole_started+TOTAL_SECONDS)),
                           lambda:child.wait(timeout=max(.01,min(1,deadline-time.monotonic())))):
                try:action()
                except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
            if child.stdin is not None and not child.stdin.closed:
                try:child.stdin.close()
                except OSError:pass
        if pump is not None:
            try:pump.close(seconds=max(0,min(1,deadline-time.monotonic())))
            except BaseException as exc:
                # Exactly this overflow was the expected signal; unrelated pump
                # errors remain failures. No second pump/start is attempted.
                if not (mode=='stdout_overflow' and expected is not None
                        and str(exc)=='Stdout pump stopped: RuntimeError: Bounded startup stdout'):
                    cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if sink is not None:
            try:sink.close()
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        for pid,created in known.items():
            try:
                p=psutil.Process(pid)
                matching_live=p.create_time()==created and p.is_running()
                PID_exit_observations.append(dict(pid=pid,create_time=created,matching_identity_alive=matching_live))
                check(not matching_live,'Owned fixture PID still alive')
            except psutil.NoSuchProcess:
                PID_exit_observations.append(dict(pid=pid,create_time=created,matching_identity_alive=False))
            except BaseException as exc:
                PID_exit_observations.append(dict(pid=pid,create_time=created,matching_identity_alive=None))
                cleanup_errors.append(type(exc).__name__+': '+str(exc))
    elapsed=time.monotonic()-start
    passed=error is None and not cleanup_errors and expected is not None and elapsed<CASE_SECONDS
    return dict(case=mode,status='EXPECTED_CONTROL_BEHAVIOR' if passed else 'UNEXPECTED_STOP_NO_RETRY',
        expected_outcome=expected,error=error,cleanup_errors=cleanup_errors,elapsed_seconds=elapsed,
        cleanup_seconds=time.monotonic()-cleanup_started,peak_sampled_owner_plus_tree_RSS_bytes=peak,
        identity_verified=identity_verified,wrong_create_time_rejected=wrong_time_rejected,
        mismatched_create_time_cleanup_skipped=wrong_time_cleanup_skipped,owned_grandchild_verified=leaf_verified,
        synthetic_STOP_observed=observed_stop,fixture_watchdog_triggered=watchdog_stop,
        stdout_pump_error=observed_pump_error,stdout_pump_finished=None if pump is None else pump.done.is_set(),
        persisted_stdout_bytes=0 if sink is None else sink.bytes,stdout_cap_bytes=LOG_CAP,
        launcher_PID=None if child is None else child.pid,actual_dummy_PID=None if frame is None else frame['pid'],
        returncode=None if child is None else child.returncode,owned_PID_create_times=known,
        all_recorded_owned_PIDs_exited=bool(PID_exit_observations) and all(v['matching_identity_alive'] is False for v in PID_exit_observations),
        PID_exit_observations=PID_exit_observations,progress_without_token=frame,
        retry_count=0)


def main():
    started=time.monotonic()
    check(not OUT.exists(),'One exclusive fixture attempt; no automatic rerun')
    prior_path=ROOT/'logs/c010_owned_runtime_CPU_20261102_v2/final_handoff_v1.json'
    prior=json.loads(prior_path.read_text('utf-8'))
    check(prior['status']=='OWNED_RUNTIME_SOURCE_STATIC_ONLY_NOT_RUNTIME_VALIDATED','Expected latest source handoff')
    frozen=prior['immutable_bindings_verified']+prior['sources']+prior['artifacts']+[prior['record'],source_binding(prior_path)]
    frozen=list({row['path']:row for row in frozen}.values())
    earlier=ROOT/'logs/c010_owned_control_fixture_CPU_20261103'
    prior_fixture=json.loads((earlier/'fixture_result_v1.json').read_text('utf-8'))
    check(prior_fixture['status']=='UNEXPECTED_STOP_NO_AUTOMATIC_RETRY','Preserve original fixture STOP')
    handshake=json.loads((earlier/'handshake_result_v1.json').read_text('utf-8'))
    check(handshake['status']=='EXPECTED_CONTROL_BEHAVIOR','Reuse the already completed normal handshake; do not repeat it')
    frozen += [source_binding(ROOT/'assets/c010_owned_control_fixture_v1.py')]
    frozen += [source_binding(p) for p in earlier.iterdir() if p.is_file()]
    for row in frozen:verify(row)
    check(R.LIVE_OWNED_RUNTIME_ENABLED is False,'Research runtime remains closed')
    source=Path(__file__);compile(ast.parse(source.read_text('utf-8')),str(source),'exec')
    check(not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules),'Fresh CPU control only')
    OUT.mkdir()
    save('fixture_plan_v1.json',dict(origin='SYNTHETIC_CONTROL_ONLY',cases=list(CASES),single_attempt=True,
        owner_total_seconds=TOTAL_SECONDS,per_case_seconds=CASE_SECONDS,owner_plus_tree_RSS_cap_bytes=RSS_CAP,
        output_cap_bytes=OUTPUT_CAP,per_log_cap_bytes=LOG_CAP,real_runtime_enabled=False,
        source=source_binding(source),tested_runtime_source=source_binding(Path(R.__file__)),
        no_research_actor_spec_permit_or_payload=True))
    rows=[];failure=None
    try:
        for mode in CASES:
            row=one_case(mode,started);rows.append(row);save(mode+'_result_v1.json',row)
            check(row['status']=='EXPECTED_CONTROL_BEHAVIOR','Unexpected fixture result; stop without retry')
            check(time.monotonic()-started<TOTAL_SECONDS-5,'Fixture active budget')
        for row in frozen:verify(row)
        check(R.LIVE_OWNED_RUNTIME_ENABLED is False,'Research gate unchanged after fixture')
        check(not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules),'No numerical imports')
    except BaseException as exc:failure=type(exc).__name__+': '+str(exc)
    elapsed=time.monotonic()-started
    result=dict(status='PASS_SYNTHETIC_CONTROL_PRIMITIVES_ONLY' if failure is None and elapsed<TOTAL_SECONDS
                else 'UNEXPECTED_STOP_NO_AUTOMATIC_RETRY',origin='SYNTHETIC_CONTROL_ONLY',error=failure,
        elapsed_seconds=elapsed,expected_cases=len(CASES),completed_cases=len(rows),case_results=rows,
        frozen_bindings_verified=frozen,sources=[source_binding(source),source_binding(Path(R.__file__))],
        actual=dict(synthetic_dummy_roots=len(rows),synthetic_leaf_roots=sum(r['owned_grandchild_verified'] for r in rows),
            research_owner_or_worker_launches=0,real_owner_main_calls=0,real_child_main_calls=0,
            IO_install_calls=0,research_payload_reads=0,research_payload_writes=0,model_calls=0,backward_or_VJP=0,
            optimizer_updates=0,sampling_calls=0,physical_or_quality_or_risk_scores=0,old_tests_repeated=0),
        real_runtime_enabled=False,training_authorized=False,queue_created=False,automatic_retry=False,
        complete_production_owner_or_IO_integration_validated=False,scientific_quality_evaluated=False,
        unknowns=['full production owner/worker assembly','real early IO/dependency integration',
            'real stage/count/whole-run resource budgets','checkpoint replay and gradient connection',
            'real scoring subprocess chain and numerical quality'])
    save('fixture_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],completed_cases=len(rows),elapsed_seconds=elapsed,error=failure)))
    check(result['status']=='PASS_SYNTHETIC_CONTROL_PRIMITIVES_ONLY','Fixture stopped; inspect saved evidence; no retry')


if __name__=='__main__':
    args=sys.argv[1:]
    if len(args)==1 and args[0].startswith('--dummy='):dummy(args[0].split('=',1)[1])
    elif args==['--leaf']:
        sys.stdout.buffer.write(json.dumps(R.current_identity()).encode()+b'\n');sys.stdout.buffer.flush();time.sleep(30)
    else:
        check(args==['--run-fixture'],'Only the named bounded synthetic fixture entry')
        main()
