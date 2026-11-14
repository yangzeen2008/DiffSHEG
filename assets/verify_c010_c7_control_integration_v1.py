"""C7-only CPU control integration; research gates stay closed.

Uses real C7 Context methods, installed RuntimeIO, PipePump and CPU-role
transport with fixture-only children. No research owner_main/child dispatch,
backend, evaluator, model, update or numerical payload is executed.
"""
import copy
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
OUT=ROOT/'logs/c010_C7_control_integration_CPU_20261107_v1'
PLAN=ROOT/'logs/c010_C7_namespace_revision_CPU_20261107_v2/disabled_blueprint_v2.json'
ORIGIN='C7_SYNTHETIC_CONTROL_ONLY_NOT_RESEARCH_EXECUTION'
CASES=('cooperative_STOP_after_consumer','independent_C7_phase_timeout','STOP_with_live_descendant')
COUNTS=dict(model_calls=0,training_model_calls=0,generation_model_calls=0,update_attempts=0,completed_updates=0)
PREFIX=b'\x1eC010:'
RESULT=b'C7_FIXTURE_RESULT:'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def bind(path):
    raw=Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(path,value):
    raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode()
    require(len(raw)<=256 << 10,'Bounded control metadata')
    with Path(path).open('xb') as stream:stream.write(raw)


def emit(value):
    sys.stdout.buffer.write(PREFIX+json.dumps(value,separators=(',',':')).encode()+b'\n');sys.stdout.buffer.flush()


def numerical_guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in ('torch','numpy','models','trainers','datasets'):
        raise RuntimeError('C7_CONTROL_FIXTURE_FORBIDS_NUMERICAL_IMPORT')


def command(mode):return [sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),mode]


def leaf():
    sys.addaudithook(numerical_guard)
    import psutil
    p=psutil.Process()
    sys.stdout.write(json.dumps(dict(pid=p.pid,create_time=p.create_time()))+'\n');sys.stdout.flush()
    time.sleep(30)  # Deliberately noncooperative, independent fixture owner kills it.


def actor():
    sys.addaudithook(numerical_guard)
    from assets import c010_c7_runtime_v2 as runtime
    base=runtime.Previous.R
    identity=base.current_identity();emit(dict(kind='HELLO',**identity))
    raw=sys.stdin.buffer.readline((1 << 20)+1)
    require(len(raw)<=1 << 20 and raw.endswith(b'\n'),'Bounded fixture instruction')
    grant=json.loads(raw)
    require(grant['fixture_origin']==ORIGIN and grant['permit'] is None,'Fixture-only instruction, never a research permit')
    require(not grant['protocol']['execution_enabled'] and not grant['protocol']['training_authorized'],
            'Real protocol gates remain disabled')
    ns,_=runtime.runtime_namespace(grant['protocol'])
    require(not runtime.LIVE_C7_RUNTIME_ENABLED and not ns['LIVE_OWNED_RUNTIME_ENABLED'],'Runtime literals remain false')
    context=ns['Context'](grant)
    try:context.authorize()
    except RuntimeError as exc:require(str(exc)=='C7_RUNTIME_SOURCE_ONLY_NO_NEW_ACTIVATION','Original closed Context gate')
    else:raise RuntimeError('Research Context unexpectedly authorized')
    # Explicit fixture-only attestation installs IO directly. The research
    # Context authorization/installation path is not bypassed or enabled.
    context.io=ns['RuntimeIO'](context.root,grant['io_manifest'],role=context.role,
                             assigned_metric=grant.get('assigned_metric'))
    context.io.install(grant['attestation'])

    def process_guard(event,args):
        if event.startswith('subprocess.'):
            permitted=(command('--child'),command('--leaf'))
            require(event=='subprocess.Popen' and
                    any(args[1]==cmd or args[1]==subprocess.list2cmdline(cmd) for cmd in permitted),
                    'Only this fixture consumer or leaf may be created')
        if event=='os.system':raise RuntimeError('No shell in control fixture')
    sys.addaudithook(process_guard)

    def report(**fields):
        context.seq+=1
        emit(dict(kind='PROGRESS',nonce=grant['attestation']['nonce'],pid=identity['pid'],seq=context.seq,
            phase=context.phase,phase_deadline=context.phase_deadline,counts=COUNTS,
            fixture_origin=ORIGIN,**fields))

    if context.role=='decision_consumer':
        require(context.io.generation_unlocked,'Consumer attaches only after current fixture capture commit')
        context.observe_resources(force=True);context.check(COUNTS,force=True)
        time.sleep(.15)  # Keep identity observable by the independent owner.
        print(RESULT.decode()+json.dumps(dict(origin=ORIGIN,role=context.role,IO_installed=True,
            fixture_generation_barrier=True,quality_evaluator_calls=0,model_calls=0,updates=0)),flush=True)
        return

    require(context.role=='worker','Only fixture worker and consumer roles')
    context.observe_resources(force=True);context.enter_phase('SETUP')
    context.enter_phase('TRAIN_C7_group')
    entered=context.phase_deadline
    require(context.enter_phase('TRAIN_C7_group')==entered,'Same C7 phase must not renew deadline')
    if grant['fixture_case']=='independent_C7_phase_timeout':
        report(fixture_event='ignoring_C7_phase_deadline')
        time.sleep(30)
        raise RuntimeError('Independent deadline failed to stop fixture')
    if grant['fixture_case']=='STOP_with_live_descendant':
        child=subprocess.Popen(command('--leaf'),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
            stdout=subprocess.PIPE,stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        # Owner monitors this creation from before the read, including a stalled leaf.
        raw=child.stdout.readline(1025)
        require(len(raw)<=1024 and raw.endswith(b'\n'),'Bounded leaf identity')
        subject=ns['verify_descendant'](child,json.loads(raw))
        report(fixture_event='leaf_live_ignoring_STOP',leaf_pid=subject.pid,leaf_create_time=subject.create_time())
        time.sleep(30)
        raise RuntimeError('Independent STOP failed to clean descendants')

    rejections=[]
    try:context.enter_phase('FIXED_RISK_C7')
    except RuntimeError as exc:
        require(str(exc)=='No phase skip/reorder/retry','C7 phase skip rejection');rejections.append('C7_phase_skip')
    else:raise RuntimeError('C7 phase skipped')
    for field,value in (('model_calls',9762),('completed_updates',756)):
        probe=dict(COUNTS);probe[field]=value
        try:context.check(probe)
        except RuntimeError as exc:
            require(str(exc)=='Whole fixed invocation/update caps','C7 cap rejection');rejections.append('synthetic_cap_probe_'+field)
        else:raise RuntimeError('C7 cap not enforced')
    context.enter_phase('GENERATE_C7_ALL10')
    from assets.verify_c010_c7_installed_io_v1 import fixture_receipts
    hand=json.loads(Path(grant['protocol']['reference_handoff_binding']['path']).read_text(encoding='utf-8'))
    pairs=fixture_receipts(hand['generation_receipts'],context.root)
    (context.root/'captures').mkdir()
    for row,data in pairs:
        with context.io.open_bounded(row['file']['path'],'xb') as stream:stream.write(data)
    rows=[row for row,data in pairs]
    with context.io.open_bounded(context.root/'generation_complete.json','xb') as stream:
        stream.write(json.dumps(dict(origin=ORIGIN,receipts=rows)).encode())
    context.io.unlock_generation_inputs(rows)
    context.enter_phase('FIXED_RISK_C7');context.enter_phase('PREPARE_CPU_SCORE_INPUTS')
    context.enter_phase('CPU_SCORE_ONLY')
    score_deadline=context.phase_deadline
    require(context.child_deadline is None,'No stale CPU child deadline before transport')
    context.spawn_role('decision_consumer')  # Unmodified C7 private CPU transport.
    require(context.child_deadline is None and context.phase_deadline==score_deadline,
            'Consumer cleanup restores prior child deadline without renewing score phase')
    consumer_log=(context.root/'quality_consumer_output.txt').read_text(encoding='utf-8')
    lines=[line for line in consumer_log.splitlines() if line.startswith(RESULT.decode())]
    require(len(lines)==1 and json.loads(lines[0][len(RESULT):])['quality_evaluator_calls']==0,
            'Fixture consumer only, no evaluator result')
    context.enter_phase('FINAL_EVIDENCE_AUDIT')
    report(fixture_event='ready_for_cooperative_STOP')
    observed=False
    while not observed:
        try:context.check(COUNTS)
        except RuntimeError as exc:
            require(str(exc)=='Owner/manual STOP','Cooperative STOP through actual Context.check');observed=True
        time.sleep(.02)
    context.begin_cleanup()
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),
            'No numerical imports in control actor')
    print(RESULT.decode()+json.dumps(dict(origin=ORIGIN,role='worker',normal_consumer_transport=True,
        installed_IO=True,cooperative_STOP=observed,phase_deadline_not_renewed=True,
        child_deadline_restored=True,expected_rejections=rejections,actual_counts=COUNTS,
        research_Context_authorization=False)),flush=True)


def one_case(case,source_plan,whole_started):
    import psutil
    from assets import c010_c7_runtime_v2 as runtime
    R=runtime.Previous.R
    root=ROOT/'logs'/('c010_C7_control_fixture_20261107_v1_'+case)
    root.mkdir(exist_ok=False)
    protocol={k:copy.deepcopy(source_plan[k]) for k in ('training_arms','proposed_expected_new_counts','reference_handoff_binding','proposed_budget')}
    protocol.update(fixture_origin=ORIGIN,execution_enabled=False,training_authorized=False,execution_ready=False)
    for stage in protocol['proposed_budget']['stages']:
        stage['seconds']=.4 if case=='independent_C7_phase_timeout' and stage['name']=='TRAIN_C7_group' else 5
    identity=R.current_identity();nonce=secrets.token_hex(24)
    save(root/'owner_token_v1.json',dict(origin=ORIGIN,owner=identity))
    save(root/'runtime_spec_v1.json',dict(origin=ORIGIN,fixture_protocol=protocol,research_activation=False))
    start=time.monotonic();deadline=min(start+15,whole_started+55)
    known={};child=None;pump=None;sink=None;error=None;cleanup_errors=[];outcome=None
    grant=None;stop_written=False;peak=0;last=None;leaf_verified=False;worker_result=None
    def poll():
        nonlocal peak
        require(time.monotonic()<deadline,'Fixture absolute case deadline')
        rss=psutil.Process().memory_info().rss+R.observe_tree(child,known,enforce=False)
        peak=max(peak,rss);require(rss<=512 << 20,'Fixture owner plus descendant RSS cap')
    try:
        sink=R.BoundedBootstrapSink(root/'worker_output_v1.txt',1 << 20)
        child=subprocess.Popen(command('--child'),cwd=ROOT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',C010_TRAINING_NONCE=nonce,PYTHONDONTWRITEBYTECODE='1'),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        pump=R.PipePump(child.stdout,sink,nonce);pump.start()
        while pump.hello.empty():
            poll();require(child.poll() is None and pump.error is None,'C7 fixture worker handshake');time.sleep(.01)
        hello=pump.hello.get_nowait();subject=R.verify_descendant(child,hello)
        known[subject.pid]=subject.create_time()
        protocol_hash=R.digest(protocol)
        io=dict(execution_enabled=True,output_root=str(root),writer_pid=subject.pid,protocol_sha256=protocol_hash,
            archived_source_names=[],read_only_files=[],read_only_trees=[],generation_gated_files=[])
        grant=dict(fixture_origin=ORIGIN,fixture_case=case,role='worker',root=str(root),protocol=protocol,permit=None,
            io_manifest=io,backend_spec={},entry_source=bind(Path(__file__)),worker_active_started=start,
            worker_active_deadline=start+10,worker_cleanup_deadline=start+13,
            attestation=R.attest(identity,dict(pid=subject.pid,create_time=subject.create_time()),
                'worker',nonce,protocol_hash,'creator'))
        raw=json.dumps(grant).encode()+b'\n';require(len(raw)<=1 << 20,'Bounded fixture grant')
        child.stdin.write(raw);child.stdin.flush();child.stdin.close()
        while True:
            poll();require(pump.error is None,'C7 fixture pipe error: '+str(pump.error))
            last=pump.latest
            if case=='cooperative_STOP_after_consumer' and last and last.get('fixture_event')=='ready_for_cooperative_STOP' and not stop_written:
                save(root/'STOP_REQUESTED',dict(origin=ORIGIN,reason='Fixture cooperative STOP'));stop_written=True
            if case=='STOP_with_live_descendant' and last and last.get('fixture_event')=='leaf_live_ignoring_STOP':
                leaf_process=psutil.Process(last['leaf_pid'])
                require(leaf_process.create_time()==last['leaf_create_time'] and subject.pid in [p.pid for p in leaf_process.parents()],
                        'Owned live leaf identity and ancestry')
                R.observe_tree(child,known,enforce=False)
                require(known.get(leaf_process.pid)==leaf_process.create_time(),'Leaf recorded before STOP')
                leaf_verified=True
                save(root/'STOP_REQUESTED',dict(origin=ORIGIN,reason='Fixture noncooperative descendant STOP'))
                stop_written=True
                require((root/'STOP_REQUESTED').exists(),'Independent STOP file observation')
                outcome='STOP_LIVE_C7_FIXTURE_TREE_REQUIRES_OWNED_CLEANUP';break
            if case=='independent_C7_phase_timeout' and last and last.get('phase')=='TRAIN_C7_group':
                if time.monotonic()>=last['phase_deadline']:
                    require(child.poll() is None,'Noncooperative C7 fixture still live at expiry')
                    outcome='C7_PHASE_DEADLINE_OBSERVED_INDEPENDENTLY';break
            if child.poll() is not None:
                require(case=='cooperative_STOP_after_consumer' and child.returncode==0 and stop_written,
                        'Unexpected C7 fixture actor exit')
                pump.close()
                lines=[line for line in (root/'worker_output_v1.txt').read_text(encoding='utf-8').splitlines()
                       if line.startswith(RESULT.decode())]
                require(len(lines)==1,'One fixture worker result')
                worker_result=json.loads(lines[0][len(RESULT):])
                require(worker_result['cooperative_STOP'] and worker_result['normal_consumer_transport'] and
                        worker_result['actual_counts']==COUNTS,'Complete zero-work C7 fixture path')
                outcome='C7_CONTEXT_IO_CONSUMER_TRANSPORT_AND_COOPERATIVE_STOP_PASS';break
            require(time.monotonic()<grant['worker_active_deadline'] or last and last.get('phase')=='CLEANUP',
                    'Independent worker active deadline')
            time.sleep(.02)
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            for action in (lambda:R.observe_tree(child,known,enforce=False),
                           lambda:R.stop_known(known,min(time.monotonic()+3,whole_started+60)),
                           lambda:child.wait(timeout=3)):
                try:action()
                except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if pump is not None:
            try:pump.close(seconds=2)
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if sink is not None:sink.close()
    exits=R._owned_exit_observation(known)
    passed=error is None and not cleanup_errors and outcome is not None and exits['all_recorded_owned_identities_exited']
    return dict(origin=ORIGIN,case=case,status='PASS_C7_CONTROL_FIXTURE_ONLY' if passed else 'CONTROL_FIXTURE_STOP_NO_RETRY',
        outcome=outcome,error=error,cleanup_errors=cleanup_errors,elapsed_seconds=time.monotonic()-start,
        root=str(root),STOP_written=stop_written,owned_leaf_verified=leaf_verified,
        worker_result=worker_result,peak_sampled_owner_plus_tree_RSS_bytes=peak,
        all_recorded_processes_exited=exits['all_recorded_owned_identities_exited'],exit_observation=exits,
        last_phase=None if last is None else last['phase'],worker_returncode=None if child is None else child.returncode,
        actual_model_calls=0,VJPs=0,updates=0,new_quality_scores=0,
        research_owner_main_calls=0,production_child_dispatch_calls=0,research_Context_authorization=False)


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=False)
    from assets import c010_c7_runtime_v2 as runtime
    p=json.loads(PLAN.read_text(encoding='utf-8'))
    legacy=ROOT/'logs/c010_owned_control_fixture_CPU_20261103_v2/fixture_result_v1.json'
    prior=json.loads(legacy.read_text(encoding='utf-8'))
    require(prior['status']=='PASS_SYNTHETIC_CONTROL_PRIMITIVES_ONLY','Reuse legacy primitive evidence')
    paths=[Path(__file__),PLAN,legacy,Path(runtime.__file__),Path(runtime.Previous.__file__),
        Path(runtime.Previous.R.__file__),Path(runtime.Previous.I.__file__),
        ROOT/'assets/verify_c010_c7_installed_io_v1.py']
    frozen=[bind(path) for path in paths]
    save(OUT/'scope_v1.json',dict(origin=ORIGIN,cases=list(CASES),total_seconds=60,case_seconds=15,
        fixture_stage_seconds=5,timeout_case_C7_stage_seconds=.4,owner_plus_tree_RSS_cap_bytes=512 << 20,
        log_cap_bytes=1 << 20,input_bindings=frozen,model_calls=0,VJPs=0,updates=0,
        old_primitive_tests_repeated=False,synthetic_counts_probes_are_not_actual_calls=True,
        production_gates_changed=False,research_owner_invoked=False,
        scope='C7 Context/installed IO/CPU role transport under a separate synthetic supervisor; not production owner admission'))
    rows=[];error=None
    try:
        for case in CASES:
            row=one_case(case,p,started);rows.append(row);save(OUT/(case+'_result_v1.json'),row)
            require(row['status']=='PASS_C7_CONTROL_FIXTURE_ONLY','Unexpected fixture result; stop without retry')
        require(all(bind(Path(row['path']))==row for row in frozen),'Bound sources and legacy evidence unchanged')
        require(not runtime.LIVE_C7_RUNTIME_ENABLED and not runtime.Previous.LIVE_C7_RUNTIME_ENABLED,
                'Research runtime gates unchanged')
        require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),
                'No numerical imports in fixture supervisor')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)
    result=dict(status='C7_CONTEXT_IO_TRANSPORT_STOP_FIXTURES_PASS_NOT_PRODUCTION_OWNER_ADMISSION' if error is None
                else 'C7_CONTROL_FIXTURE_STOP_NO_AUTOMATIC_RETRY',origin=ORIGIN,error=error,
        completed_cases=len(rows),case_results=rows,elapsed_seconds=time.monotonic()-started,
        input_bindings_unchanged=all(bind(Path(row['path']))==row for row in frozen),
        actual_model_calls=0,VJPs=0,updates=0,new_generation=0,new_quality_scores=0,
        no_legacy_primitive_or_real_graph_tests_repeated=True,production_gates_changed=False,
        complete_production_owner_or_role_authorization_admission=False,execution_ready=False,queue=[],automatic_retry=False)
    save(OUT/'completion_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='case_results'}))
    require(error is None,'C7 control fixture stopped; evidence retained')


if __name__=='__main__':
    if sys.argv[1:]==['--child']:actor()
    elif sys.argv[1:]==['--leaf']:leaf()
    else:
        require(not sys.argv[1:],'Only fixed fixture roles');main()
