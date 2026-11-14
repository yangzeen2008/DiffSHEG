"""E193 single-attempt complete CPU dispatch diagnostic.

Default is describe-only. Explicit phases bind source bytes, preserve old
evidence, run controls once, and execute three synthetic complete jobs and
five negative jobs once. No old scientific arrays/checkpoint are decoded.
No GPU, NativeJob, SSH, training or real reference authority is issued.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e193_full_cpu_dispatch_20261011_v2'
SCHEMA = 'development_sampling_full_cpu_diagnostic_v2'
NEW = [
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_cpu_hook_backend_v1.py',
    'assets/development_sampling_job_coordinator_v1.py',
    'assets/probe_development_sampling_full_cpu_v2.py',
    'tests/regression/development_sampling_live_monitor_v2_checks.py',
    'tests/regression/development_sampling_cpu_hook_backend_v1_checks.py',
    'tests/regression/development_sampling_job_coordinator_v1_checks.py',
    'tests/regression/probe_development_sampling_full_cpu_v2_checks.py',
]
FROZEN = [
    'assets/probe_development_sampling_full_cpu_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_job_admission_v1.py',
    'assets/development_sampling_job_admission_v2.py',
    'assets/development_sampling_job_admission_v3.py',
    'tests/regression/development_sampling_live_monitor_v1_checks.py',
]
TESTS = [p[:-3].replace('/', '.') for p in NEW if p.startswith('tests/')]
DOCS = ['paper-workbench/' + p for p in (
    'tasks.md', 'claims.md', 'figures.md', 'experiments.md', 'decisions.md',
    'records/README.md', 'DASHBOARD.md')]
MAX_BYTES = 32 << 20


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def stable(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, stat.S_IFMT(info.st_mode))


def binding(path):
    path = Path(path).absolute()
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain source/evidence ancestry required')
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode), 'Regular bound file required')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        require(stable(os.fstat(stream.fileno())) == stable(before), 'Original file handle required')
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
        require(stable(os.fstat(stream.fileno())) == stable(before), 'Bound handle changed while reading')
    require(stable(path.lstat()) == stable(before), 'Bound path changed while reading')
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=before.st_size, sha256=digest.hexdigest())


def publish(name, value):
    payload = (canonical(value) + '\n').encode('utf8')
    require(0 < len(payload) <= 4 << 20, 'Bounded diagnostic metadata required')
    used = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    require(used + len(payload) + (256 << 10) <= MAX_BYTES, 'Whole new namespace cap including parent reserve')
    path = OUT / name
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf8'))


def check_sources():
    value = load('protocol_v1.json')
    for expected in value['source_bindings'] + value['runtime_bindings']:
        require(binding(ROOT / expected['path']) == expected, 'Frozen diagnostic source/runtime changed')
    return value


def prepare():
    require(not OUT.exists(), 'Fresh namespace only; no task retry/resumption')
    previous = json.loads((ROOT / 'logs/e192_live_monitor_stop_20261011_v3/preservation_baseline_v1.json').read_text())
    hashes = dict(previous['preserved_sha256'])
    # Workbench indices have an explicit, separately bound mutation scope.
    for path in DOCS:
        hashes.pop(path, None)
    prior_final = json.loads((ROOT / 'logs/e192_live_monitor_stop_20261011_v3/final_receipt_v1.json').read_text())
    for expected in prior_final['documentation_bindings']:
        require(binding(ROOT / expected['path']) == expected, 'Previous publication changed')
        if expected['path'] not in DOCS:
            hashes[expected['path']] = expected['sha256']
    for path in (ROOT / 'logs/e192_live_monitor_stop_20261011_v3').rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path)
            hashes[row['path']] = row['sha256']
    rows = []
    for path, sha in sorted(hashes.items()):
        row = binding(ROOT / path)
        require(row['sha256'] == sha, 'Previous immutable evidence drift: ' + path)
        rows.append(row)
    for path in (ROOT / 'logs/e193_full_cpu_dispatch_prepare_failure_20261011').rglob('*'):
        if path.is_file():
            rows.append(binding(path))
    body = binding(ROOT / 'article/thesis_draft.md')
    require(body == previous['formal_thesis_body'], 'Formal thesis body drift')
    import numpy as np
    import psutil
    runtime_paths = {Path(sys.executable).absolute()}
    for name, module in tuple(sys.modules.items()):
        if name == 'numpy' or name.startswith('numpy.') or name == 'psutil' or name.startswith('psutil.'):
            filename = getattr(module, '__file__', None)
            if filename:
                runtime_paths.add(Path(filename).absolute())
    dll = Path(sys.executable).parents[1] / 'python39.dll'
    if dll.is_file():
        runtime_paths.add(dll)
    runtime_bindings = [binding(path) for path in sorted(runtime_paths)]
    OUT.mkdir()
    baseline = publish('preservation_baseline_v1.json', dict(schema=SCHEMA,
        protected_files=rows, protected_count=len(rows), formal_thesis_body=body,
        mutable_workbench_before=[binding(ROOT / p) for p in DOCS]))
    protocol = dict(schema=SCHEMA, fixture_only=True, cpu_only=True,
        source_bindings=[binding(ROOT / p) for p in NEW + FROZEN],
        runtime_bindings=runtime_bindings, preservation_baseline=baseline,
        python=sys.version, numpy=np.__version__, psutil=psutil.__version__,
        runtime_scope='Observed NumPy/psutil loaded modules and interpreter; not full OS/stdlib closure',
        controls=TESTS, maximum_control_attempts=1, maximum_attempts_per_job=1,
        positive_jobs=[dict(name='reference', calls=6600, windows=33, chains=2),
            dict(name='timing_50_25', calls=8500, windows=51, chains=3, seed=144123, repetition=0),
            dict(name='timing_25_50', calls=8500, windows=51, chains=3, seed=244123, repetition=1)],
        negative_jobs=['full50_mismatch_before25', 'wall_stop_before_body401',
                       'rss_stop_before_body401', 'sample_error_with_cleanup_error', 'journal_initialization_error'],
        clock_scope='perf_counter_ns observations in a synthetic identity domain; no native QPC/owner proof',
        rss_scope='Current CPU process RSS only; no NativeJob or child tree claim',
        diagnostic_wall_seconds=120, diagnostic_rss_bytes=512 << 20,
        original_caps=dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
                           host_rss_bytes=8 << 30, raw_export_bytes=MAX_BYTES),
        actual_gpu_launches=0, actual_model_calls=0, optimizer_updates=0,
        old_scientific_arrays_decoded=False, quality='NOT_EVALUATED', training_admission='NO_GO',
        source_review_required=True, automatic_retries=0, budget_extension=False)
    return publish('protocol_v1.json', protocol)


def controls():
    protocol = check_sources()
    review = load('source_peer_review_v1.json')
    require(review['status'] == 'PASS' and review['source_bindings'] == protocol['source_bindings'],
            'Independent source review must join exact frozen bytes')
    publish('controls_consumed_v1.json', dict(maximum_attempts=1, entered_attempts=1))
    import io
    import unittest
    stream = io.StringIO()
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromNames(TESTS)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    receipt = dict(schema=SCHEMA, status='PASS' if result.wasSuccessful() else 'FAIL',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        skipped=len(result.skipped), elapsed_seconds=time.perf_counter() - started,
        output=stream.getvalue(), actual_gpu_launches=0, actual_model_calls=0,
        fixture_only=True, automatic_retries=0)
    check_sources()
    return publish('control_receipt_v1.json', receipt)


class CpuClock:
    """Observed monotonic time; identity domain is deliberately synthetic."""
    def __init__(self):
        self.start = time.perf_counter_ns()
        self.monitor = None
        self.inject_wall = False

    def sample(self):
        from assets.development_sampling_qpc_contract_v1 import BACKEND
        tick = time.perf_counter_ns()
        if self.inject_wall and self.monitor is not None and self.monitor.field_calls >= 401:
            tick = max(tick, self.start + 120 * 1000000000)
        return dict(backend=BACKEND, host_id='a' * 64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000000, tick=tick)

    def descriptor(self):
        from assets.development_sampling_qpc_contract_v1 import BACKEND, SCHEMA as clock_schema
        return dict(schema=clock_schema, backend=BACKEND, host_id='a' * 64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000000,
            owner_nonce='b' * 32, owner_pid=101, owner_create_time=10.0,
            owner_start_tick=self.start, owner_deadline_tick=self.start + 900 * 1000000000,
            wall_seconds=900)


def run():
    protocol = check_sources()
    require(load('control_receipt_v1.json')['status'] == 'PASS', 'Passed controls before complete CPU jobs')
    publish('jobs_consumed_v1.json', dict(maximum_attempts_per_case=1, automatic_retries=0,
        scheduled_cases=[row['name'] for row in protocol['positive_jobs']] + protocol['negative_jobs']))
    import numpy as np
    import psutil
    from assets import development_sampling_live_monitor_v2 as live
    from assets import development_sampling_cpu_hook_backend_v1 as cpu
    from assets import development_sampling_job_coordinator_v1 as coordinator
    from assets.development_sampling_job_support_v1 import Journal
    process = psutil.Process()
    rows = []
    reference = None

    def execute(name, *, mode, seed=None, order=None, repetition=None, ref=None, fault=None):
        publish(name + '_consumed_v1.json', dict(name=name, entered_attempts=1, maximum_attempts=1))
        clock = CpuClock()
        holder = {}
        def rss():
            mon = holder.get('monitor')
            if fault == 'rss' and mon is not None and mon.field_calls >= 401:
                return (512 << 20) + 1
            return int(process.memory_info().rss)
        first = ValueError('sample first object')
        setup_error = ValueError('journal initialization first object')
        secondary = OSError('cleanup secondary object')
        class DiagnosticBackend(cpu.CpuHookBackend):
            def __init__(self, mon):
                super().__init__(mon)
                self.sample_steps = []
            def sample(self, steps, prepared):
                self.sample_steps.append(steps)
                if fault == 'sample_close':
                    raise first
                return super().sample(steps, prepared)
            def _close_core(self):
                super()._close_core()
                if fault == 'sample_close':
                    raise secondary
        monitor = backend = journal = None
        before_descriptor = clock.descriptor()
        dispatched = False
        setup_secondary = []
        result = None
        error = None
        started = time.perf_counter()
        try:
            monitor = live.Monitor(descriptor=before_descriptor, sample_reader=clock.sample,
                host_rss_reader=rss, diagnostic_wall_seconds=120, diagnostic_rss_bytes=512 << 20)
            holder['monitor'] = monitor
            clock.monitor = monitor
            clock.inject_wall = fault == 'wall'
            # Retain the original object even if its constructor raises after
            # registering a hook. A failed constructor must still be closed.
            backend = DiagnosticBackend.__new__(DiagnosticBackend)
            backend.__init__(monitor)
            if fault == 'setup':
                raise setup_error
            journal = Journal(OUT / name, monitor, mode=mode)
            dispatched = True
            result = coordinator.run_cpu_job(mode, backend, monitor, journal, clock=time.perf_counter,
                reference=ref, seed=seed, repetition=repetition, measured_order=order)
        except BaseException as observed:
            error = observed
            if not dispatched:
                if monitor is not None:
                    monitor.failure_facts(error)
                if backend is not None and getattr(backend, 'hook', None) is not None:
                    try:
                        backend.close()
                    except BaseException as cleanup:
                        if cleanup is not error:
                            setup_secondary.append(dict(type=type(cleanup).__name__, message=str(cleanup)))
        mon_receipt = (monitor.receipt() if monitor is not None else
                       getattr(error, 'job_monitor_receipt', None))
        fact = dict(name=name, mode=mode, expected_failure=fault is not None,
            elapsed_cpu_seconds=time.perf_counter() - started,
            completed_windows=None if journal is None else journal.window_count,
            completed_chains=None if journal is None else journal.chain_count,
            entered_hook_calls=None if monitor is None else monitor.field_calls,
            cpu_fixture_body_calls=None if backend is None else getattr(backend, 'cpu_body_calls', None),
            close_count=None if backend is None else getattr(backend, 'close_count', None), monitor=mon_receipt,
            journal=None if journal is None else journal.receipt(),
            sample_steps=None if backend is None else getattr(backend, 'sample_steps', None),
            descriptor_unchanged=None if monitor is None else monitor.descriptor == before_descriptor,
            sampling_dispatch_entered=dispatched, initialization_secondary=setup_secondary,
            failure=None if error is None else dict(type=type(error).__name__, message=str(error),
                reason=getattr(error, 'reason', None),
                secondary=[dict(type=type(e).__name__, message=str(e))
                    for e in getattr(error, 'job_monitor_secondary_failures', ())],
                coordinator_receipt=getattr(error, 'cpu_job_partial_receipt', None)),
            original_sample_error_object_preserved=error is first if fault == 'sample_close' else None,
            original_initialization_error_object_preserved=error is setup_error if fault == 'setup' else None,
            original_close_error_object_secondary=(secondary in getattr(error, 'job_monitor_secondary_failures', ())
                if fault == 'sample_close' else None),
            model_calls=0, gpu_launches=0, optimizer_updates=0, numerical_rk4_integration=False,
            cpu_only=True, scientific_completion=False, parent_cleanup_verified=False)
        if result is not None:
            fact['result'] = {k: v for k, v in result.items() if k != 'normalized_outputs'}
            fact['outputs'] = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())
                for key, value in result['normalized_outputs'].items()}
        # Archive the original outcome before interpreting whether it matches
        # the expected positive or negative result. A failed assertion keeps
        # this receipt and all unknown/partial durable window publications.
        fact['status'] = 'CPU_OUTCOME_OBSERVED_EXPECTATION_REVIEW_PENDING'
        capture = publish(name + '_receipt_v1.json', fact)
        expected = dict(reference=(6600, 33, 2), timing=(8500, 51, 3))[mode]
        if fault is None:
            require(error is None, 'Complete CPU job failed: ' + name + ': ' + str(error))
            require((monitor.field_calls, journal.window_count, journal.chain_count) == expected
                    and backend.cpu_body_calls == expected[0], 'Exact hook/body/window/chain counts')
            require(result['state_unchanged'] and result['backend_cleanup_finished'], 'Read-only and backend cleanup')
        elif fault == 'mismatch':
            require(error is not None and 'Full50 reference gate failed' in str(error)
                    and monitor.field_calls == 3400 and backend.cpu_body_calls == 3400
                    and (journal.window_count, journal.chain_count) == (17, 1)
                    and 25 not in backend.sample_steps, 'Complete50 mismatch must reject before any25')
        elif fault in ('wall', 'rss'):
            require(isinstance(error, live.ResourceStop)
                    and error.reason == ('WALL_LIMIT' if fault == 'wall' else 'HOST_RSS_LIMIT')
                    and (monitor.field_calls, backend.cpu_body_calls) == (401, 400)
                    and journal.window_count == 2 and journal.chain_count == 0
                    and journal.active_window['number'] == 3, 'Resource stop must retain unknown partial window')
        elif fault == 'sample_close':
            require(error is first and secondary in first.job_monitor_secondary_failures
                    and (monitor.field_calls, backend.cpu_body_calls) == (0, 0)
                    and journal.window_count == 0 and journal.active_window['number'] == 1,
                    'Original sampler error and secondary cleanup error preserved')
        elif fault == 'setup':
            require(error is setup_error and not dispatched and journal is None
                    and (monitor.field_calls, backend.cpu_body_calls) == (0, 0),
                    'Original initialization failure captured before dispatch')
        require(backend.close_count == 1 and monitor.cleanup_attempts == 1
                and monitor.original_hook_removed and fact['descriptor_unchanged'],
                'One declared hook cleanup and unchanged original deadline')
        rows.append(dict(name=name, status='PASS_EXPECTED_CPU_REJECTION' if fault else 'PASS_COMPLETE_CPU_DISPATCH',
                         receipt_binding=capture))
        return result

    result = execute('reference', mode='reference')
    reference = {'seed%d' % seed: result['normalized_outputs']['step_50'][index].copy()
                 for index, seed in enumerate((144123, 244123))}
    execute('timing_50_25', mode='timing', seed=144123, repetition=0, order=[50, 25], ref=reference)
    execute('timing_25_50', mode='timing', seed=244123, repetition=1, order=[25, 50], ref=reference)
    bad = {key: value.copy() for key, value in reference.items()}
    bad['seed244123'][3, 15, 33, 191] += np.float32(1)
    execute('full50_mismatch_before25', mode='timing', seed=244123, repetition=1,
            order=[25, 50], ref=bad, fault='mismatch')
    execute('wall_stop_before_body401', mode='reference', fault='wall')
    execute('rss_stop_before_body401', mode='reference', fault='rss')
    execute('sample_error_with_cleanup_error', mode='reference', fault='sample_close')
    execute('journal_initialization_error', mode='reference', fault='setup')
    check_sources()
    baseline = load('preservation_baseline_v1.json')
    for expected in baseline['protected_files']:
        require(binding(ROOT / expected['path']) == expected, 'Preserved old evidence changed')
    used = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    return publish('actual_outcome_v1.json', dict(schema=SCHEMA,
        status='PASS_COMPLETE_CPU_DISPATCH_DIAGNOSTICS', cases=rows,
        positive_count=3, expected_negative_count=5, protected_count=baseline['protected_count'],
        historical_files_unchanged=True, frozen_sources_unchanged=True,
        actual_gpu_launches=0, actual_model_calls=0, optimizer_updates=0,
        quality='NOT_EVALUATED', training_admission='NO_GO', cpu_only=True,
        synthetic_reference_only=True, native_parent_cleanup_tested=False,
        namespace_bytes_before_outcome=used, parent_seal_reservation_bytes=256 << 10,
        automatic_retries=0, budget_extension=False))


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ['--describe']):
        print(canonical(dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', cpu_only=True,
            actual_gpu_launches=0, actual_model_calls=0, training_authorized=False)))
        return 0
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    actions = {'--prepare': prepare, '--controls': controls, '--run': run}
    require(len(args) == 1 and args[0] in actions, 'Only explicit bounded CPU phases')
    print(canonical(actions[args[0]]()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
