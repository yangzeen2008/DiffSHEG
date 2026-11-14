"""CPU timing of the unchanged raw material reader; no execution authority.

Instrumentation is scoped to one single-threaded call and restored in finally.
The raw reader, full SHA/inode checks and every original callback stay in use.
This replaces the native callback with a small CPU budget observer for diagnosis;
it neither reconstructs an entry nor measures the original live native guard.
"""
import copy
import io
import os
from pathlib import Path
import threading
import time
import types

WALL_SECONDS = 60
RSS_BYTES = 512 << 20
_ACTIVE = False


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def profile_material_reader(root, profile, runtime_snapshot):
    """Capture and rehash all sixteen files once each, without any decoding."""
    from assets import development_sampling_full_material_v2 as material
    from assets import development_sampling_cpu_runtime_v1 as runtime
    global _ACTIVE
    _require(not _ACTIVE and threading.active_count() == 1,
             'One single-threaded scoped CPU measurement only')
    root = Path(root).absolute()
    frozen = material.validate_profile(profile)
    psutil, runtime_receipt = runtime.load_psutil(runtime_snapshot['profile'], runtime_snapshot, root)
    process = psutil.Process(os.getpid())
    expected_paths = {root / row['path'] for row in frozen['materials']}
    original_open, original_hash, original_plain, original_stable = (
        io.open, material.hashlib, material._plain_info, material._stable_file)
    started = time.perf_counter_ns()
    state = dict(phase=None, role=None, peak_rss=0, opened=0, closed=0)
    timings = {}
    file_results = []

    def add(kind, elapsed, *, byte_count=0):
        key = (state['phase'], kind)
        row = timings.setdefault(key, dict(calls=0, elapsed_ns=0, bytes=0))
        row['calls'] += 1
        row['elapsed_ns'] += elapsed
        row['bytes'] += byte_count

    def guard():
        begin = time.perf_counter_ns()
        try:
            now = time.perf_counter_ns()
            _require(now - started < WALL_SECONDS * 1000000000,
                     'Original fixed CPU profiling deadline exhausted')
            rss = int(process.memory_info().rss)
            state['peak_rss'] = max(state['peak_rss'], rss)
            _require(rss <= RSS_BYTES, 'CPU profiling RSS bound exceeded')
        finally:
            add('cpu_budget_callback', time.perf_counter_ns() - begin)

    class TimedDigest:
        def __init__(self, *args, **kwargs):
            begin = time.perf_counter_ns()
            self.kind = 'raw_sha256' if state['role'] is not None else 'metadata_sha256'
            self.digest = original_hash.sha256(*args, **kwargs)
            add(self.kind + '_construct', time.perf_counter_ns() - begin,
                byte_count=len(args[0]) if args else 0)

        def update(self, block):
            begin = time.perf_counter_ns()
            try:
                return self.digest.update(block)
            finally:
                add(self.kind + '_update', time.perf_counter_ns() - begin, byte_count=len(block))

        def hexdigest(self):
            begin = time.perf_counter_ns()
            try:
                return self.digest.hexdigest()
            finally:
                add(self.kind + '_hexdigest', time.perf_counter_ns() - begin)

    class TimedReader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            try:
                self.stream.__enter__()
                return self
            except BaseException as error:
                close_new_stream(self.stream, error)
                raise

        def __exit__(self, *args):
            begin = time.perf_counter_ns()
            try:
                return self.stream.__exit__(*args)
            finally:
                if self.stream.closed:
                    state['closed'] += 1
                add('file_close', time.perf_counter_ns() - begin)

        def fileno(self):
            return self.stream.fileno()

        def read(self, requested):
            begin = time.perf_counter_ns()
            raw = None
            try:
                raw = self.stream.read(requested)
                return raw
            finally:
                add('raw_read', time.perf_counter_ns() - begin,
                    byte_count=len(raw) if type(raw) is bytes else 0)

    def timed_open(path, mode='r', *args, **kwargs):
        _require(Path(path).absolute() in expected_paths and mode == 'rb',
                 'Only the original declared raw material read is instrumented')
        begin = time.perf_counter_ns()
        try:
            stream = original_open(path, mode, *args, **kwargs)
            state['opened'] += 1
            try:
                return TimedReader(stream)
            except BaseException as error:
                close_new_stream(stream, error)
                raise
        finally:
            add('file_open', time.perf_counter_ns() - begin)

    def close_new_stream(stream, primary):
        # A wrapper construction/enter failure has not entered the reader's
        # with statement. Close that newly owned stream without hiding its cause.
        begin = time.perf_counter_ns()
        try:
            stream.close()
            _require(stream.closed, 'New instrumented stream did not close')
            state['closed'] += 1
        except BaseException as close_error:
            primary.material_cost_secondary_close_failure = dict(
                type=type(close_error).__name__, message=str(close_error))
        finally:
            add('file_close_after_wrapper_failure', time.perf_counter_ns() - begin)

    def timed_plain(*args, **kwargs):
        begin = time.perf_counter_ns()
        try:
            return original_plain(*args, **kwargs)
        finally:
            add('material_plain_metadata', time.perf_counter_ns() - begin)

    def timed_stable(actual_root, row, check):
        state['role'] = row['role']
        begin = time.perf_counter_ns()
        try:
            result = original_stable(actual_root, row, check)
            file_results.append(dict(phase=state['phase'], role=row['role'], path=row['path'],
                bytes=result[1], elapsed_ns=time.perf_counter_ns() - begin))
            return result
        finally:
            state['role'] = None

    def partial():
        return dict(timings=[dict(phase=phase, component=kind, **row)
            for (phase, kind), row in sorted(timings.items())], files=copy.deepcopy(file_results),
            file_open_count=state['opened'], file_closed_count=state['closed'],
            peak_process_rss_bytes=state['peak_rss'], fixed_cpu_wall_seconds=WALL_SECONDS,
            fixed_cpu_rss_bytes=RSS_BYTES, actual_authority=False,
            original_native_guard_measured=False, arrays_decoded=False, model_calls=0,
            process_launches=0, gpu_calls=0, optimizer_updates=0)

    phases = []
    _ACTIVE = True
    try:
        io.open = timed_open
        material.hashlib = types.SimpleNamespace(sha256=TimedDigest)
        material._plain_info, material._stable_file = timed_plain, timed_stable
        state['phase'] = 'capture'
        begin = time.perf_counter_ns()
        token = material.capture_material_files(root, frozen,
            fixture_only=frozen['fixture_only'], check=guard)
        phases.append(dict(name='capture', elapsed_ns=time.perf_counter_ns() - begin))
        state['phase'] = 'recheck'
        begin = time.perf_counter_ns()
        receipt = material.recheck_material_files(token, expected_profile=frozen, check=guard)
        phases.append(dict(name='recheck', elapsed_ns=time.perf_counter_ns() - begin))
        _require(state['opened'] == state['closed'] == 32, 'All original sixteen files closed in both passes')
        result = partial()
        result.update(status='PASS_CPU_RAW_MATERIAL_COST_DIAGNOSTIC_ONLY', phases=phases,
            original_material_receipt=receipt, runtime_load_receipt=runtime_receipt,
            total_elapsed_ns=time.perf_counter_ns() - started,
            original_material_reader_unchanged=True, instrumentation_restored=True,
            timing_scope='SINGLE_RUN_CURRENT_FILES_OS_CACHE_UNCONTROLLED',
            timer='PERF_COUNTER_NS_DIAGNOSTICS_NOT_EXECUTION_AUTHORITY',
            cpu_deadline_kind='COOPERATIVE_CALLBACK_ONLY_NOT_OS_WATCHDOG',
            cpu_deadline_starts_after_runtime_setup=True,
            blocking_read_or_query_cannot_be_interrupted_by_this_callback=True,
            python_thread_count_check_is_not_os_isolation=True,
            native_clock_or_job_or_original_entry_used=False,
            nested_file_totals_are_not_additive_components=True)
        return result
    except BaseException as error:
        error.material_cost_partial_observation = partial()
        raise
    finally:
        io.open, material.hashlib = original_open, original_hash
        material._plain_info, material._stable_file = original_plain, original_stable
        _ACTIVE = False
