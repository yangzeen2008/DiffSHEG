"""One E199 noncooperative CPU worker, original Job termination and archive.

Only the explicit, reviewed, once-consumed entry launches a native diagnostic.
No resource token, metadata dictionary or saved PASS grants model authority.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e199_native_forced_stop_20261011'
PREVIOUS = ROOT / 'logs/e198_native_owned_stop_20261011'
NEW = [
    'assets/development_sampling_native_forced_stop_bootstrap_v1.py',
    'assets/development_sampling_native_forced_stop_parent_v1.py',
    'assets/development_sampling_native_forced_stop_worker_v1.py',
    'assets/probe_development_sampling_native_forced_stop_v1.py',
    'tests/regression/development_sampling_native_forced_stop_v1_checks.py']
DOCS = ['paper-workbench/' + name for name in ('tasks.md','claims.md','figures.md',
    'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
TEST_MODULE = 'tests.regression.development_sampling_native_forced_stop_v1_checks'


def helpers():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_live_native_stop_v1 as previous
    from assets import development_sampling_native_reference_support_v2 as support
    return previous, support


def binding(path):
    return helpers()[0].binding(path)


def load(name):
    return helpers()[1].read_json(OUT / name, max_bytes=4 << 20)


def publish(name, value):
    support = helpers()[1]
    raw = (support.canonical(value)+'\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and support.export_bytes(OUT)+len(raw)+support.SEAL_RESERVE
        <= support.CAPS['raw_export_bytes'], 'Original recursive export cap')
    with (OUT/name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def check_sources():
    previous, support = helpers()
    protocol = load('protocol_v1.json')
    support.recheck_sources(protocol['sources'])
    previous.check_sources()
    support.require(binding(ROOT/'.venv/Scripts/python.exe') == protocol['control_interpreter'], 'Original control interpreter')
    return protocol


def check_history():
    support = helpers()[1]
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support.require(binding(ROOT/row['path']) == row, 'Protected raw drift: '+row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
        raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def checked_cleanup(facts):
    support = helpers()[1]
    support.require(type(facts) is dict and facts['job_empty'] is True
        and facts['failure_facts'] == facts['ledger_failure_facts'] == []
        and type(facts['job_close']) is dict and facts['job_close'].get('closed') is True
        and facts['job_close'].get('close_handle_checked') is True
        and type(facts['popen_close']) is dict
        and facts['popen_close'].get('physical_handle_closed') is True
        and facts['popen_close'].get('primary_failure') is None
        and facts['popen_close'].get('secondary_failures') == [],
        'Complete original Job and Popen physical cleanup facts')


def current_metadata(name):
    support = helpers()[1]
    from assets import development_sampling_native_forced_stop_bootstrap_v1 as bootstrap
    support.require(name in ('STOP.json', 'worker_ready_v1.json', 'request_v1.json'),
                    'Only exact original forced STOP-handshake artifacts')
    path = OUT / name
    before = support.identity(support.plain(path))
    support.require(0 < before['size'] <= 2 << 20, 'Bounded original handshake metadata')
    with path.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Original handshake open inode')
        raw = stream.read(before['size'] + 1)
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Original handshake handle unchanged')
    support.require(support.identity(support.plain(path)) == before and len(raw) == before['size'],
                    'Original handshake path unchanged')
    return dict(value=bootstrap.strict_json(raw),
        binding=dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
        identity=before)


def verify_parent_completion(parent):
    support = helpers()[1]
    from assets import development_sampling_native_forced_stop_parent_v1 as actor
    support.require(parent['status'] == 'PASS_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT'
        and parent['errors'] == []
        and parent['execution_outcome'] == 'FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT'
        and parent['scientific_completion'] is False,
        'Original parent completed only the expected noncooperative STOP diagnostic')
    checked_cleanup(parent['cleanup'])
    review = actor.validate_forced_stop_completion(parent)
    stop, ready, request = (current_metadata(name) for name in
        ('STOP.json', 'worker_ready_v1.json', 'request_v1.json'))
    publication = parent['stop_publication']
    descriptor = parent['descriptor']
    support.require(publication['accepted'] is True and publication['publication_attempts'] == 1
        and publication['automatic_retries'] == 0 and publication['final_capture'] == stop
        and publication['payload'] == stop['value']
        and parent['worker_ready_capture'] == ready,
        'Original actual ready and published STOP raw bytes and inode joined')
    protocol = load('protocol_v1.json')
    support.require(parent['source_snapshot'] == protocol['sources']
        and parent['source_bindings'] == [row['binding'] for row in protocol['sources']],
                    'Original frozen source rows and bindings retained by actual parent')
    # Forced termination does not allow the worker to publish its finally facts.
    support.require(not (OUT/'worker_done_v1.json').exists()
        and parent['worker_done'] == parent['worker_query_finally'] == parent['worker_query_close'] == 'UNOBSERVED',
        'No invented worker completion or explicit QUERY CloseHandle observation')
    deadline = actor.cooperative_deadline(publication['before_sample'], min(
        descriptor['owner_deadline_tick'], descriptor['owner_start_tick'] + 60 * descriptor['frequency_hz']))
    support.require(publication['cooperative_deadline_tick'] == deadline,
        'Original publication-before fixed response deadline unchanged')
    from assets import development_sampling_native_forced_stop_bootstrap_v1 as bootstrap
    bootstrap.validate_context(request['value'], protocol)
    support.require(request['value'] == parent['context'] == ready['value']['context']
        and request['value']['descriptor'] == descriptor,
                    'Original raw request and ready retain the original complete owner context')
    from assets import development_sampling_qpc_contract_v1 as qpc
    ready_tick = qpc.require_domain(descriptor, ready['value']['ready_sample'])
    support.require(descriptor['owner_start_tick'] <= ready_tick
        <= publication['before_sample']['tick'], 'Readiness precedes the original STOP publication')
    support.require(parent['completion_review'] == review,
                    'Original saved terminal review still matches the independently read facts')
    return review


def prepare():
    previous, support = helpers()
    support.require(not OUT.exists(), 'Fresh E199 namespace only')
    old_final = previous.load('final_receipt_v1.json')
    support.require(binding(PREVIOUS/'final_receipt_v1.json')['sha256'] ==
        '6fd2f4d1f7a554395065ae9f3dd318f3c11132115aa463445814a6b8ff93ca14'
        and old_final['status'] == 'COMPLETE_NATIVE_OWNED_STOP_AND_DOCUMENTATION_ARCHIVE',
        'Original completed E198 cooperative STOP archive')
    old_protocol = previous.check_sources()
    previous.check_history()
    for row in old_final['artifact_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Original E198 archive artifact')
    protected = {row['path']:row for row in previous.load('preservation_baseline_v1.json')['protected_files']}
    for row in old_final['documentation_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Original E198 sealed documents')
        if row['path'] not in DOCS:
            protected[row['path']] = row
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in old_protocol['sources']:
        protected[row['binding']['path']] = row['binding']
    for row in protected.values():
        support.require(binding(ROOT/row['path']) == row, 'Original protected raw file')
    sources = support.capture_sources(sorted(set(NEW+[row['binding']['path'] for row in old_protocol['sources']])))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    profile = old_protocol['runtime_profile']
    runtime_snapshot = runtime.capture_runtime(profile)
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_files=sorted(protected.values(), key=lambda row:row['path']),
        mutable_workbench_before=[binding(ROOT/path) for path in DOCS], formal_thesis_body=old_final['formal_thesis_body']))
    publish('protocol_v1.json', dict(schema='e199_native_forced_stop_protocol_v1', sources=sources,
        caps=support.CAPS, diagnostic_caps=dict(wall_seconds=60, host_rss_bytes=512 << 20),
        outer_watchdog=dict(wall_seconds=90, host_rss_bytes=512 << 20, poll_seconds=.01, cleanup_seconds=2),
        forced_stop=dict(ready_required=True, requests_allowed=1, cooperative_grace_seconds=5,
            deadline_anchor='original_publish_before_qpc_tick', termination_exit_code=2,
            worker_behavior='IGNORE_STOP_AFTER_READY', cleanup_seconds=2, atomic_publication=True),
        runtime_profile=profile, runtime_snapshot=runtime_snapshot,
        cpu_runtime_profile_retains_fixture_label=True, runtime_is_not_gpu_authority=True,
        prior_e198_final_binding=binding(PREVIOUS/'final_receipt_v1.json'),
        prior_e198_native_repeated=False, old_failures_preserved=True,
        source_peer_review_required=True, control_interpreter=binding(ROOT/'.venv/Scripts/python.exe'),
        fresh_cpu_controls=10, control_attempts_allowed=1, native_parent_attempts_allowed=1, native_worker_attempts_allowed=1,
        original_parent_seal_reservation_bytes=support.SEAL_RESERVE, native_resource_observation_only=True,
        actual_gpu_launches=0, model_calls=0, arrays_decoded=False, optimizer_updates=0,
        gpu_capability_issued=False, quality='NOT_EVALUATED', training_admission='NO_GO'))
    return dict(status='PREPARED_NATIVE_FORCED_STOP', sources=len(sources), protected_files=len(protected))


def controls():
    support = helpers()[1]
    protocol = check_sources()
    peer = load('source_peer_review_v1.json')
    support.require(peer['status'] == 'PASS' and peer['sources'] == protocol['sources']
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and not peer['blocking_findings'], 'Exact independent source review required')
    protocol_binding = binding(OUT/'protocol_v1.json')
    marker_binding = publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0,
                                                            protocol_binding=protocol_binding))
    before = check_history()
    script = """import json,time,unittest
start=time.perf_counter()
suite=unittest.defaultTestLoader.loadTestsFromName(%r)
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
 failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped), elapsed_seconds=time.perf_counter()-start)))
raise SystemExit(0 if result.wasSuccessful() else 2)
""" % TEST_MODULE
    env = {key:os.environ[key] for key in ('SystemRoot','WINDIR','PATH','TEMP','TMP') if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    result = dict(status='FAIL', tests=0, failures=0, errors=1, skipped=0)
    try:
        with (OUT/'controls_stdout_v1.txt').open('xb') as stdout, (OUT/'controls_stderr_v1.txt').open('xb') as stderr:
            child = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-c',script], cwd=str(ROOT),
                env=env, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, timeout=120, shell=False)
        result = support.read_json(OUT/'controls_stdout_v1.txt')
        support.require(child.returncode == 0 and result['status'] == 'PASS' and result['tests'] == 10
            and result['failures'] == result['errors'] == result['skipped'] == 0
            and all(type(result[key]) is int for key in ('tests','failures','errors','skipped')),
            'Original complete 10 control run')
        check_sources()
    except BaseException as error:
        result.update(status='FAIL', failure_type=type(error).__name__, failure_message=str(error))
    result.update(history_before=before, history_after=check_history(), control_attempts=1, ordinary_python_control_processes=1,
        actual_native_jobs=0, actual_gpu_launches=0, model_calls=0, scientific_arrays_decoded=False, optimizer_updates=0)
    result.update(protocol_binding=protocol_binding, control_marker_binding=marker_binding, sources=protocol['sources'])
    publish('control_receipt_v1.json', result)
    return result


def run():
    support = helpers()[1]
    protocol = check_sources()
    protocol_binding = binding(OUT/'protocol_v1.json')
    peer, control, marker = (load(name) for name in ('source_peer_review_v1.json',
                            'control_receipt_v1.json','controls_consumed_v1.json'))
    support.require(peer['status'] == 'PASS' and not peer['blocking_findings']
        and peer['sources'] == protocol['sources'] and peer['protocol_binding'] == protocol_binding,
        'Original exact source review before outer native Job')
    support.require(marker == dict(attempt=1,automatic_retries=0,protocol_binding=protocol_binding)
        and type(marker['attempt']) is int and type(marker['automatic_retries']) is int
        and control['status'] == 'PASS' and control['tests'] == 10
        and control['failures'] == control['errors'] == control['skipped'] == 0
        and all(type(control[key]) is int for key in ('tests','failures','errors','skipped'))
        and control['protocol_binding'] == protocol_binding and control['sources'] == protocol['sources']
        and control['control_marker_binding'] == binding(OUT/'controls_consumed_v1.json'),
        'Original one exact 10 controls PASS before outer native Job')
    before = check_history()
    publish('native_parent_attempt_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_popen_close_v1 as closer
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']),
                    'Original complete runtime before outer native Job/Popen')
    clock = qpc.clock_module().NativeQPC()
    first = clock.sample(); frequency = first['frequency_hz']
    last_tick = first['tick']; deadline = first['tick']+protocol['outer_watchdog']['wall_seconds']*frequency
    job = process = cleanup = None
    peak_rss = 0
    errors, error_objects = [], []
    trace = [dict(stage='outer_watchdog_start', sample=first, receipt=clock.last_receipt)]
    def remember(stage, error):
        if not any(error is item for item in error_objects):
            error_objects.append(error); errors.append(support.failure(stage,error))
    def check(stage=None):
        nonlocal last_tick, peak_rss
        sample = clock.sample()
        support.require(all(sample[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= sample['tick'] < deadline, 'Original independent outer watchdog deadline')
        last_tick = sample['tick']
        if stage is not None:
            support.require(len(trace)<32, 'Bounded outer clock trace')
            trace.append(dict(stage=stage, sample=sample, receipt=clock.last_receipt))
        if job is not None:
            members = job.members(); rss=sum(row['rss_bytes'] for row in members.values())
            peak_rss=max(peak_rss,rss)
            support.require(rss<=protocol['outer_watchdog']['host_rss_bytes'], 'Outer owned tree RSS limit')
        support.require(support.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'], 'Outer aggregate export cap')
    profile = protocol['runtime_profile']
    command = [profile['base_executable'],'-I','-S','-B',str(ROOT/'assets/development_sampling_native_forced_stop_parent_v1.py'), '--native-forced-stop-parent']
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
    env.update(E199_NATIVE_FORCED_STOP_ONLY='1',CUDA_VISIBLE_DEVICES='')
    try:
        module = qpc.load_bound_module(dict(path='utils/rollout_process_supervisor.py', bytes=34068,
            sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'))
        class CheckedOuterJob(module._WindowsJob):
            def close(self):
                original=int(self.handle)
                if not self.kernel.CloseHandle(self.w.HANDLE(original)):
                    raise self.ctypes.WinError(self.ctypes.get_last_error())
                self.handle=None
                return dict(original_handle=original,closed=True,close_handle_checked=True)
        job=CheckedOuterJob()
        with (OUT/'parent_stdout_v1.txt').open('xb',buffering=0) as stdout, (OUT/'parent_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check()
            process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,shell=False,creationflags=profile['worker_creation_flags'])
            job.attach_and_resume(process); check('outer_original_parent_resumed')
            while process.poll() is None:
                check(); time.sleep(protocol['outer_watchdog']['poll_seconds'])
            check('outer_original_parent_exited')
            support.require(process.returncode==0,'Original parent failed: '+str(process.returncode))
    except BaseException as error:
        remember('outer_execution',error)
    finally:
        if job is not None:
            cleanup=support.cleanup_original(process,job,closer.close_original_popen_handle,remember)
    terminal = parent_binding = parent = history_after = None
    try:
        terminal=clock.sample()
        support.require(all(terminal[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= terminal['tick'], 'Original terminal outer clock domain and floor')
    except BaseException as error:
        remember('outer_terminal_clock',error)
    try:
        check_sources()
        history_after = check_history()
    except BaseException as error:
        remember('outer_terminal_source_history',error)
    try:
        parent_binding = binding(OUT/'parent_receipt_v1.json') if (OUT/'parent_receipt_v1.json').exists() else None
        parent = load('parent_receipt_v1.json') if parent_binding is not None else None
    except BaseException as error:
        remember('outer_parent_receipt_read',error)
    completion_review = None
    try:
        support.require(parent is not None, 'Original STOP parent completion is required')
        completion_review = verify_parent_completion(parent)
    except BaseException as error:
        remember('parent_terminal', error)
    try:
        checked_cleanup(cleanup)
    except BaseException as error:
        remember('outer_cleanup_terminal', error)
    value=dict(status='PASS_NATIVE_FORCED_STOP_DIAGNOSTIC' if not errors else 'FAIL_ORIGINAL_NATIVE_FORCED_STOP_ATTEMPT',
        native_parent_attempts=1, native_worker_attempts=1 if (OUT/'worker_attempt_consumed_v1.json').exists() else 0,
        outer_watchdog_job_attempts=1, inner_native_job_attempts=1 if type(parent) is dict and parent.get('descriptor') else 0,
        outer_clock_traces=trace, outer_terminal_sample=terminal,
        outer_elapsed_seconds=(terminal['tick']-first['tick'])/frequency if terminal is not None else None, outer_peak_tree_rss_bytes=peak_rss,
        outer_watchdog_caps=protocol['outer_watchdog'], outer_cleanup=cleanup,
        parent_receipt_binding=parent_binding, errors=errors, history_before=before, history_after=history_after,
        original_stop_completion_review=completion_review,
        actual_gpu_launches=0, model_calls=0, optimizer_updates=0, scientific_arrays_decoded=False,
        actual_resource_monitor_connected=False,
        execution_outcome='FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT' if not errors else 'FAILED_NATIVE_DIAGNOSTIC',
        scientific_completion=False, typed_stop_requests=1 if (OUT/'STOP.json').exists() else 0,
        cooperative_stop_diagnostic=False, physical_forced_stop_claimed=not errors,
        physical_forced_termination_case_executed=bool(type(parent) is dict
            and parent.get('termination_observation')),
        worker_done='UNOBSERVED', worker_query_finally='UNOBSERVED', worker_query_close='UNOBSERVED',
        gpu_model_monitor_admission_connected=False, real_reference_issuer_connected=False,
        native_resource_observation_only=True, cuda_observed=False, automatic_retries=0, budget_extension=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2', training_admission='NO_GO')
    try:
        publish('actual_outcome_v1.json',value)
    except BaseException as error:
        remember('outer_outcome_publication',error)
        value['status']='FAIL_ORIGINAL_NATIVE_FORCED_STOP_ATTEMPT'
        try:
            publish('actual_outcome_publication_failure_v1.json',value)
        except BaseException as error:
            remember('outer_failure_evidence_publication',error)
            print(support.canonical(value),file=sys.stderr,flush=True)
    return {key:value[key] for key in ('status','outer_elapsed_seconds','errors','native_parent_attempts','native_worker_attempts','history_after')}


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_FORCED_STOP',actual_gpu_launches=0,
            model_calls=0,process_launches=0,execution_ready=False))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--run':run}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result=actions[args[0]]()
    print(json.dumps(result,sort_keys=True))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__=='__main__':
    raise SystemExit(main())
