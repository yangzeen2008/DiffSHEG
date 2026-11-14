"""One E197 native-resource-only execution, with an independent outer watchdog."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e197_actual_native_monitor_20261011_v3'
PREVIOUS = ROOT / 'logs/e196_inference_source_loader_20261011'
FAILED = ROOT / 'logs/e197_actual_native_monitor_20261011'
FAILED_NATIVE = ROOT / 'logs/e197_actual_native_monitor_20261011_v2'
NEW = [
    'assets/development_sampling_live_native_session_v3.py',
    'assets/development_sampling_live_monitor_v6.py',
    'assets/development_sampling_live_journal_v3.py',
    'assets/development_sampling_live_native_monitor_bootstrap_v3.py',
    'assets/development_sampling_live_native_monitor_parent_v3.py',
    'assets/development_sampling_live_native_monitor_worker_v3.py',
    'assets/probe_development_sampling_live_native_monitor_v3.py',
    'tests/regression/development_sampling_live_native_monitor_v3_checks.py']
FROZEN = [
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_native_reference_support_v2.py',
    'assets/probe_development_sampling_native_reference_v2.py',
    'assets/probe_development_sampling_inference_loader_v1.py',
    'assets/probe_development_sampling_live_native_monitor_v1.py',
    'assets/probe_development_sampling_live_native_monitor_v2.py',
    'utils/rollout_process_supervisor.py']
DOCS = ['paper-workbench/' + name for name in ('tasks.md','claims.md','figures.md',
    'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
TEST_MODULE = 'tests.regression.development_sampling_live_native_monitor_v3_checks'


def helpers():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_inference_loader_v1 as previous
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
    previous.check_sources()  # Preserve all 28 previous original snapshots, including the empty init.
    from assets import probe_development_sampling_live_native_monitor_v1 as failed
    failed.check_sources()  # Keep the 21 failed v1 snapshots without replay.
    from assets import probe_development_sampling_live_native_monitor_v2 as failed_native
    failed_native.check_sources()  # Preserve original 22-source native FAIL.
    support.require(binding(ROOT/'.venv/Scripts/python.exe') == protocol['control_interpreter'], 'Original control interpreter')
    return protocol


def check_history():
    support = helpers()[1]
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support.require(binding(ROOT/row['path']) == row, 'Protected raw drift: '+row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
        raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def prepare():
    previous, support = helpers()
    support.require(not OUT.exists(), 'Fresh E197 namespace only')
    old_final = previous.load('final_receipt_v1.json')
    support.require(binding(PREVIOUS/'final_receipt_v1.json')['sha256'] ==
        'b9a454dbd3b1bab99461ff5b167b50308dfe9b1d6a67bc446898d398d97321db', 'Original E196 final archive')
    previous.check_sources()
    from assets import probe_development_sampling_live_native_monitor_v1 as failed
    failed_protocol = failed.check_sources()
    failure = failed.load('control_receipt_v1.json')
    support.require(failure['status'] == 'FAIL' and failure['tests'] == 18
        and failure['failures'] == 0 and failure['errors'] == 1 and failure['skipped'] == 0
        and not (FAILED/'native_parent_attempt_consumed_v1.json').exists(),
        'Original 17 PASS / one AST-test ERROR and zero native attempts remain')
    from assets import probe_development_sampling_live_native_monitor_v2 as failed_native
    native_protocol = failed_native.check_sources()
    native_failure = failed_native.load('actual_outcome_v1.json')
    failure_review = failed_native.load('actual_independent_review_v1.json')
    support.require(failure_review['status'] == 'PASS' and not failure_review['blocking_findings']
        and failure_review['sources'] == native_protocol['sources']
        and failure_review['protocol_binding'] == binding(FAILED_NATIVE/'protocol_v1.json'),
        'Original failed native attempt and cleanup independently reviewed first')
    support.require(native_failure['status'] == 'FAIL_ORIGINAL_ACTUAL_MONITOR_ATTEMPT'
        and native_failure['native_parent_attempts'] == native_failure['native_worker_attempts'] == 1
        and native_failure['actual_gpu_launches'] == native_failure['model_calls'] == 0,
        'Original native bounded-JSON publication failure stays failed')
    protected = {row['path']:row for row in previous.load('preservation_baseline_v1.json')['protected_files']}
    for row in old_final['documentation_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Original E196 sealed documents')
        if row['path'] not in DOCS:
            protected[row['path']] = row
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in old_final['source_bindings']:
        protected[row['binding']['path']] = row['binding']
    empty = old_final['empty_initializer_source']['binding']
    protected[empty['path']] = empty
    for path in FAILED.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in failed_protocol['sources']:
        protected[row['binding']['path']] = row['binding']
    for path in FAILED_NATIVE.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in native_protocol['sources']:
        protected[row['binding']['path']] = row['binding']
    for row in protected.values():
        support.require(binding(ROOT/row['path']) == row, 'Original protected raw file')
    sources = support.capture_sources(sorted(set(NEW+FROZEN)))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    profile = support.read_json(ROOT/'logs/e195_native_cpu_reference_20261011_v2/protocol_v1.json')['runtime_profile']
    runtime_snapshot = runtime.capture_runtime(profile)
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_files=sorted(protected.values(), key=lambda row:row['path']),
        mutable_workbench_before=[binding(ROOT/path) for path in DOCS], formal_thesis_body=old_final['formal_thesis_body']))
    publish('protocol_v1.json', dict(schema='e197_actual_native_monitor_protocol_v3', sources=sources,
        caps=support.CAPS, diagnostic_caps=dict(wall_seconds=60, host_rss_bytes=512 << 20),
        outer_watchdog=dict(wall_seconds=90, host_rss_bytes=512 << 20, poll_seconds=.01, cleanup_seconds=2),
        runtime_profile=profile, runtime_snapshot=runtime_snapshot,
        cpu_runtime_profile_retains_fixture_label=True, runtime_is_not_gpu_authority=True,
        original_v1_control_failure_binding=binding(FAILED/'control_receipt_v1.json'),
        original_v1_status='FAIL_17_PASS_ONE_AST_TEST_ERROR_NO_NATIVE',
        original_v1_control_and_native_repeated=False,
        original_v2_native_failure_binding=binding(FAILED_NATIVE/'actual_outcome_v1.json'),
        original_v2_status='FAIL_BOUNDED_NATIVE_JOURNAL_JSON_PUBLICATION',
        original_v2_control_and_native_repeated=False,
        source_peer_review_required=True, control_interpreter=binding(ROOT/'.venv/Scripts/python.exe'),
        control_attempts_allowed=1, native_parent_attempts_allowed=1, native_worker_attempts_allowed=1,
        original_parent_seal_reservation_bytes=support.SEAL_RESERVE, native_resource_observation_only=True,
        actual_gpu_launches=0, model_calls=0, arrays_decoded=False, optimizer_updates=0,
        gpu_capability_issued=False, quality='NOT_EVALUATED', training_admission='NO_GO'))
    return dict(status='PREPARED_ACTUAL_NATIVE_MONITOR', sources=len(sources), protected_files=len(protected))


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
        support.require(child.returncode == 0 and result['status'] == 'PASS' and result['tests'] == 21
            and result['failures'] == result['errors'] == result['skipped'] == 0
            and all(type(result[key]) is int for key in ('tests','failures','errors','skipped')),
            'Original complete 21 control run')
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
        and control['status'] == 'PASS' and control['tests'] == 21
        and control['failures'] == control['errors'] == control['skipped'] == 0
        and all(type(control[key]) is int for key in ('tests','failures','errors','skipped'))
        and control['protocol_binding'] == protocol_binding and control['sources'] == protocol['sources']
        and control['control_marker_binding'] == binding(OUT/'controls_consumed_v1.json'),
        'Original one exact 21 controls PASS before outer native Job')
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
    command = [profile['base_executable'],'-I','-S','-B',str(ROOT/'assets/development_sampling_live_native_monitor_parent_v3.py'), '--native-resource-parent']
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
    env.update(E197_NATIVE_RESOURCE_ONLY='1',CUDA_VISIBLE_DEVICES='')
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
    if parent is None or parent['status'] != 'PASS_ACTUAL_NATIVE_RESOURCE_MONITOR_PARENT':
        if not errors:
            remember('parent_terminal', RuntimeError('Original actual-resource parent did not complete'))
    if cleanup is None or cleanup['failure_facts'] or not cleanup['job_empty']:
        if not errors:
            remember('outer_cleanup_terminal',RuntimeError('Original outer watchdog cleanup incomplete'))
    value=dict(status='PASS_ACTUAL_NATIVE_RESOURCE_MONITOR' if not errors else 'FAIL_ORIGINAL_ACTUAL_MONITOR_ATTEMPT',
        native_parent_attempts=1, native_worker_attempts=1 if (OUT/'worker_attempt_consumed_v1.json').exists() else 0,
        outer_watchdog_job_attempts=1, inner_native_job_attempts=1 if parent is not None and parent['descriptor'] else 0,
        outer_clock_traces=trace, outer_terminal_sample=terminal,
        outer_elapsed_seconds=(terminal['tick']-first['tick'])/frequency if terminal is not None else None, outer_peak_tree_rss_bytes=peak_rss,
        outer_watchdog_caps=protocol['outer_watchdog'], outer_cleanup=cleanup,
        parent_receipt_binding=parent_binding, errors=errors, history_before=before, history_after=history_after,
        actual_gpu_launches=0, model_calls=0, optimizer_updates=0, scientific_arrays_decoded=False,
        actual_resource_monitor_connected=bool(parent and parent['status']=='PASS_ACTUAL_NATIVE_RESOURCE_MONITOR_PARENT'),
        gpu_model_monitor_admission_connected=False, real_reference_issuer_connected=False,
        native_resource_observation_only=True, cuda_observed=False, automatic_retries=0, budget_extension=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2', training_admission='NO_GO')
    try:
        publish('actual_outcome_v1.json',value)
    except BaseException as error:
        remember('outer_outcome_publication',error)
        value['status']='FAIL_ORIGINAL_ACTUAL_MONITOR_ATTEMPT'
        try:
            publish('actual_outcome_publication_failure_v1.json',value)
        except BaseException as error:
            remember('outer_failure_evidence_publication',error)
            print(support.canonical(value),file=sys.stderr,flush=True)
    return {key:value[key] for key in ('status','outer_elapsed_seconds','errors','native_parent_attempts','native_worker_attempts','history_after')}


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_RESOURCE_MONITOR',actual_gpu_launches=0,
            model_calls=0,process_launches=0,execution_ready=False))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--run':run}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result=actions[args[0]]()
    print(json.dumps(result,sort_keys=True))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__=='__main__':
    raise SystemExit(main())
