"""E195 correction namespace: original 68 PASS + two fresh controls; no retry."""
from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e195_native_cpu_reference_20261011_v2'
OLD = ROOT / 'logs/e195_native_cpu_reference_20261011'
PREVIOUS = ROOT / 'logs/e194_owned_backend_cleanup_20261011_v2'
NEW = ['assets/development_sampling_native_reference_support_v2.py',
    'assets/development_sampling_native_reference_parent_v2.py',
    'assets/development_sampling_native_reference_worker_v2.py',
    'assets/development_sampling_numpy_runtime_v1.py',
    'assets/probe_development_sampling_native_reference_v2.py',
    'tests/regression/development_sampling_native_reference_parent_v1_checks.py',
    'tests/regression/development_sampling_numpy_runtime_v1_checks.py',
    'tests/regression/development_sampling_native_reference_worker_v1_checks.py',
    'tests/regression/development_sampling_native_reference_parent_v2_checks.py']
FROZEN = ['assets/development_sampling_native_reference_support_v1.py',
    'assets/development_sampling_native_reference_parent_v1.py',
    'assets/development_sampling_native_reference_worker_v1.py',
    'assets/probe_development_sampling_native_reference_v1.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_cpu_hook_backend_v1.py',
    'assets/development_sampling_job_coordinator_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_job_admission_v1.py',
    'assets/development_sampling_job_admission_v3.py',
    'utils/rollout_process_supervisor.py']
DOCS = ['paper-workbench/' + path for path in ('tasks.md', 'claims.md', 'figures.md',
    'experiments.md', 'decisions.md', 'records/README.md', 'DASHBOARD.md')]


def _support():
    from assets import development_sampling_native_reference_support_v2 as support
    return support


def binding(path):
    path = Path(path).absolute()
    support = _support()
    before = support.plain(path)
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == support.identity(before), 'Original raw handle')
        while True:
            chunk = stream.read(1 << 17)
            if not chunk:
                break
            count += len(chunk)
            digest.update(chunk)
        support.require(support.identity(os.fstat(stream.fileno())) == support.identity(before), 'Stable raw handle')
    support.require(support.identity(support.plain(path)) == support.identity(before) and count == before.st_size,
                    'Stable raw binding')
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return dict(path=name, bytes=count, sha256=digest.hexdigest())


def load(name):
    return _support().read_json(OUT / name, max_bytes=4 << 20)


def publish(name, value):
    support = _support()
    raw = (support.canonical(value) + '\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and support.export_bytes(OUT) + len(raw)
                    + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'], 'Bounded diagnostic publication')
    with (OUT / name).open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return binding(OUT / name)


def check_history():
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        _support().require(binding(ROOT / row['path']) == row, 'Protected raw evidence drift: ' + row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows), raw_sha256_unchanged=True,
                scientific_arrays_decoded=False)


def check_sources():
    support = _support()
    protocol = load('protocol_v1.json')
    support.recheck_sources(protocol['sources'])
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_numpy_runtime_v1 as numpy_runtime
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']), 'Original runtime snapshot')
    support.require(numpy_runtime.recheck(protocol['numpy_snapshot']), 'Original NumPy/DLL snapshot')
    return protocol



def original_controls():
    support = _support()
    value = support.read_json(OLD/'control_receipt_v1.json')
    support.require(value['status'] == 'FAIL' and value['tests'] == 69
        and value['failures'] == 0 and value['errors'] == 1 and value['skipped'] == 0,
        'Original 68 PASS and one harness ERROR preserved')
    expected = ('test_export_reparse_directory_is_rejected_before_traversal '
        '(tests.regression.development_sampling_native_reference_parent_v1_checks.NativeReferenceParentChecks)')
    lines = value['stdout'].splitlines()
    passed = [line[:-7] for line in lines if line.startswith('test_') and line.endswith(' ... ok')]
    errors = [line[:-10] for line in lines if line.startswith('test_') and line.endswith(' ... ERROR')]
    support.require(len(passed) == len(set(passed)) == 68 and errors == [expected]
        and "AttributeError: 'types.SimpleNamespace' object has no attribute 'st_mode'" in value['stdout'],
        'Exact original harness defect and unique successful controls')
    support.require(not (OLD/'native_parent_consumed_v1.json').exists()
        and not (OLD/'request_v1.json').exists(), 'Zero original native attempts')
    return value, passed

def prepare():
    support = _support()
    support.require(not OUT.exists(), 'Fresh namespace only; consumed tasks are never retried')
    previous_final = PREVIOUS / 'final_receipt_v1.json'
    support.require(binding(previous_final)['sha256'] ==
        '6ad763459c6cee360be083b32ea4fc9104e2a800f1d944d3d7f03c37647a4344', 'Original E194 final seal')
    final = support.read_json(previous_final)
    previous = support.read_json(PREVIOUS / 'preservation_baseline_v1.json', max_bytes=4 << 20)
    protected = {row['path']: row for row in previous['protected_files'] if row['path'] not in DOCS}
    for row in final['documentation_bindings']:
        support.require(binding(ROOT / row['path']) == row, 'Current latest documentation binding')
        if row['path'] not in DOCS:
            protected[row['path']] = row
    for directory in (PREVIOUS, ROOT / 'logs/e194_owned_backend_cleanup_20261011'):
        for path in directory.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                row = binding(path)
                protected[row['path']] = row
    previous_protocol = support.read_json(PREVIOUS / 'protocol_v1.json')
    for row in previous_protocol['source_bindings']:
        support.require(binding(ROOT / row['path']) == row, 'E194 original production source')
        protected[row['path']] = row
    original, passed = original_controls()
    for row in _support().read_json(OLD/'protocol_v1.json')['sources']:
        protected[row['binding']['path']] = binding(ROOT/row['binding']['path'])
    for path in OLD.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in protected.values():
        support.require(binding(ROOT / row['path']) == row, 'Prior history raw SHA changed')
    sources = support.capture_sources(NEW + FROZEN)
    from assets import development_sampling_cpu_runtime_v1 as runtime
    profile = support.read_json(ROOT / 'logs/e192_live_monitor_stop_20261011_v3/protocol_v1.json')['runtime_profile']
    runtime_snapshot = runtime.capture_runtime(profile)
    from assets import development_sampling_numpy_runtime_v1 as numpy_runtime
    numpy_snapshot = numpy_runtime.capture()
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(schema='e195_native_reference_preservation_v1',
        protected_files=sorted(protected.values(), key=lambda row: row['path']),
        mutable_workbench_before=[binding(ROOT / path) for path in DOCS],
        formal_thesis_body=final['formal_thesis_body']))
    publish('protocol_v1.json', dict(schema='e195_native_cpu_reference_protocol_v1',
        sources=sources, caps=support.CAPS, diagnostic_caps=support.DIAGNOSTIC_CAPS,
        runtime_profile=profile, runtime_snapshot=runtime_snapshot, numpy_snapshot=numpy_snapshot,
        source_peer_review_required=True, one_native_parent_attempt=True, one_worker_attempt=True,
        original_overall_controls='FAIL', original_passed_controls=passed, original_passed_count=68,
        fresh_controls_to_run=2, original_68_rerun=False, original_native_attempts=0,
        complete_synthetic_schedule=dict(field_calls=6600, windows=33, chains=2),
        parent_seal_reservation_bytes=support.SEAL_RESERVE, actual_gpu_launches=0,
        scientific_arrays_decoded=False, training_admission='NO_GO', quality='NOT_EVALUATED',
        physical_cuda_reclamation_verified=False, real_reference_issued=False))
    return dict(status='PREPARED', sources=len(sources), protected_files=len(protected),
                numpy_modules=len(numpy_snapshot['profile']['module_bindings']))


def controls():
    protocol = check_sources()
    support = _support()
    review = load('source_peer_review_v1.json')
    support.require(review['status'] == 'PASS' and review['sources'] == protocol['sources']
                    and review['blocking_findings'] == [], 'Original source peer PASS')
    publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    tests = ['tests.regression.development_sampling_native_reference_parent_v2_checks']
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in tests)
    output = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    value = dict(status='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        elapsed_seconds=time.perf_counter()-started, stdout=output.getvalue(), once_only=True,
        actual_gpu_launches=0, native_launches=0, scientific_arrays_decoded=False)
    publish('control_receipt_v1.json', value)
    if value['status'] == 'PASS':
        original, passed = original_controls()
        support.require(value['tests'] == 2, 'Exactly correction and namespace equivalence controls')
        publish('control_union_receipt_v1.json', dict(status='PASS_EFFECTIVE_70_DISTINCT_CONTROLS',
            original_overall_status='FAIL', original_passed=68, fresh_passed=2, effective_distinct_passed=70,
            original_controls_binding=binding(OLD/'control_receipt_v1.json'),
            fresh_controls_binding=binding(OUT/'control_receipt_v1.json'), original_passed_controls=passed,
            original_68_rerun=False, original_native_attempts=0, production_algorithm_changed=False))
    check_sources()
    support.require(value['status'] == 'PASS', 'Original controls failed; no native dispatch admitted')
    return {key: value for key, value in value.items() if key != 'stdout'}


def run():
    support = _support()
    protocol = check_sources()
    support.require(load('control_receipt_v1.json')['status'] == 'PASS'
        and load('control_union_receipt_v1.json')['status'] == 'PASS_EFFECTIVE_70_DISTINCT_CONTROLS',
        'Original successful controls, correction and namespace equivalence before one native attempt')
    before = check_history()
    publish('native_parent_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    profile = protocol['runtime_profile']
    command = [profile['base_executable'], '-I', '-S', '-B',
               str(ROOT / 'assets/development_sampling_native_reference_parent_v2.py'), '--cpu-parent']
    env = {key: os.environ[key] for key in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if key in os.environ}
    env.update(E195_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='', DIFFSHEG_E195_OUT=str(OUT))
    started = time.perf_counter()
    with (OUT / 'parent_stdout_v1.txt').open('xb') as stdout, (OUT / 'parent_stderr_v1.txt').open('xb') as stderr:
        # Parent owns worker cleanup; this outer driver never renews/restarts it.
        completed = subprocess.run(command, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, shell=False)
    value = dict(status='PASS_NATIVE_CPU_REFERENCE' if completed.returncode == 0 else 'FAIL_ORIGINAL_NATIVE_ATTEMPT',
        parent_returncode=completed.returncode, driver_elapsed_seconds=time.perf_counter()-started,
        native_parent_attempts=1, native_worker_attempts=1 if (OUT / 'request_v1.json').exists() else 0,
        parent_receipt_binding=binding(OUT / 'parent_receipt_v1.json') if (OUT / 'parent_receipt_v1.json').exists() else None,
        history_before=before, history_after=check_history(), automatic_retries=0,
        actual_gpu_launches=0, scientific_arrays_decoded=False, optimizer_updates=0,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO')
    publish('actual_outcome_v1.json', value)
    check_sources()
    support.require(value['status'] == 'PASS_NATIVE_CPU_REFERENCE', 'Original native attempt failed and is preserved')
    return dict(status=value['status'], elapsed_seconds=value['driver_elapsed_seconds'],
                parent_returncode=value['parent_returncode'])


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO', cpu_only=True, actual_gpu_launches=0,
                             scientific_completion=False, training_authorized=False), sort_keys=True))
        return 0
    if args not in (['--prepare'], ['--controls'], ['--run']):
        return 2
    sys.path.insert(0, str(ROOT))
    try:
        result = {'--prepare': prepare, '--controls': controls, '--run': run}[args[0]]()
        print(json.dumps(result, sort_keys=True))
        return 0
    except BaseException as error:
        if OUT.exists():
            name = args[0][2:] + '_failure_receipt_v1.json'
            if not (OUT / name).exists():
                publish(name, dict(status='FAIL_ORIGINAL_ATTEMPT', type=type(error).__name__,
                                   message=str(error)[:2048], automatic_retries=0))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
