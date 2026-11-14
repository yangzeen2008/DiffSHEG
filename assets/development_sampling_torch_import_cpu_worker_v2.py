"""One default CPU Torch import with bounded, best-effort failure evidence.

Default/--describe is standard-library metadata only. The parent supplies an
existing output directory and nonce, sets CUDA_VISIBLE_DEVICES='', and starts
base Python 3.9 with -I -S -B -X utf8. No platform cache is warmed or assigned;
the canonical framework path is appended without executing site/.pth files.

The 4 MiB emergency bytearray belongs to the original Job memory budget. It is
released before formatting a caught import/setup failure. A separately opened
exclusive failure journal has preencoded ASCII stage/fallback records. This is
best-effort evidence, not an OOM persistence guarantee. Failed observer writes
can veto subprocess creation, so the public audit observer is not noninvasive.

The unchanged 256 KiB aggregate allowance is divided into a 224 KiB event log,
16 KiB failure journal and 16 KiB terminal reserve, including partial writes.
Incremental digests cover confirmed complete write/flush/fsync returns only;
the parent must independently hash saved raw bytes. No close-time full read is
performed. Terminal creation is attempted once with xb; no replacement/retry
and no PASS fallback are permitted. Popen audit records are intentions, not
child PID/image/birth/exit proof. An empty CUDA mask is not GPU-inactivity proof.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import sys
import time


ROOT = Path(__file__).absolute().parents[1]
FRAMEWORK_PATH = ROOT / '.venv/Lib/site-packages'
SCHEMA = 'development_sampling_torch_import_cpu_worker_v2'
EVENT_NAME = 'torch_import_events_v1.ndjson'
DONE_NAME = 'worker_done_v1.json'
FAILURE_NAME = 'worker_failure_journal_v1.ndjson'
EVENT_BYTES_CAP = 16 << 10
TOTAL_BYTES_CAP = 256 << 10
DONE_BYTES_RESERVE = 16 << 10
FAILURE_BYTES_RESERVE = 16 << 10
EVENT_LOG_BYTES_CAP = TOTAL_BYTES_CAP - DONE_BYTES_RESERVE - FAILURE_BYTES_RESERVE
EMERGENCY_BYTES = 4 << 20
TRACEBACK_FRAME_CAP = 8
TRACEBACK_WALK_CAP = 64
PHASE_NAMES = ('EMERGENCY_BUFFER', 'EVENT_LOG_OPEN', 'AUDIT_HOOK_INSTALL',
               'FRAMEWORK_PATH_APPEND', 'IMPORT_CALL', 'IMPORT_METADATA',
               'IMPORT_FAILURE_EVENT', 'WORKER_TERMINAL_EVENT',
               'EVENT_LOG_CLOSE', 'RECEIPT_ENCODE', 'DONE_PUBLISH')
_ATTEMPTED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _raw(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(',', ':')).encode('ascii') + b'\n'


def _build_receipt(**fields):
    """Pure main-terminal encoding seam; it never mutates event/journal sinks."""
    value = dict(fields)
    raw = _raw(value)
    require(len(raw) <= DONE_BYTES_RESERVE, 'Bounded unique worker terminal metadata')
    return value, raw


def _failure(error):
    """Bounded exception metadata: never source lines, locals or environment."""
    try:
        message = str(error)[:512]
    except BaseException:
        message = 'UNOBSERVED'
    frames, walked = [], 0
    current = error.__traceback__
    while current is not None and walked < TRACEBACK_WALK_CAP:
        code = current.tb_frame.f_code
        frames.append(dict(filename=code.co_filename[:384],
                           function=code.co_name[:96], lineno=current.tb_lineno))
        if len(frames) > TRACEBACK_FRAME_CAP:
            del frames[0]
        walked += 1
        current = current.tb_next
    return dict(type=type(error).__name__[:96], message=message, traceback=frames,
                traceback_frame_cap=TRACEBACK_FRAME_CAP,
                traceback_truncated=walked > TRACEBACK_FRAME_CAP or current is not None,
                traceback_source_lines_captured=False,
                traceback_locals_captured=False, environment_captured=False,
                constructor_cleanup=getattr(error, 'worker_constructor_cleanup', None))


def _close_constructor_stream(stream, original_error):
    """One close attempt, retaining the original fstat exception object."""
    close_returned = False
    secondary_error = None
    try:
        stream.close()
        close_returned = True
    except BaseException as close_error:
        secondary_error = close_error
    try:
        original_error.worker_constructor_cleanup = dict(close_attempted=True,
            close_returned=close_returned,
            secondary_failure=None if secondary_error is None else _failure(secondary_error))
    except BaseException:
        # An exception that cannot accept metadata still retains its identity.
        pass


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _ordinary(info):
    return stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode) \
        and not getattr(info, 'st_file_attributes', 0) & 0x400


def _platform_cache():
    values = vars(platform)
    cached = values.get('_uname_cache')
    return dict(module_loaded=sys.modules.get('platform') is platform,
                uname_cache_state='COLD' if cached is None else 'WARM',
                uname_cache_type=None if cached is None else type(cached).__name__)


def _audit_text(value):
    if value is None:
        return None
    if type(value) is str:
        require(len(value.encode('utf8')) <= 8192, 'Bounded Popen intent string')
        return value
    if type(value) is bytes:
        require(len(value) <= 4096, 'Bounded Popen intent bytes')
        return dict(bytes_hex=value.hex())
    raise ValueError('Popen intent executable/args/cwd requires plain metadata')


def _audit_arguments(value):
    if type(value) in (list, tuple):
        require(len(value) <= 64, 'Bounded Popen intent argument count')
        return [_audit_text(item) for item in value]
    return _audit_text(value)


def _output_directory(value):
    require(type(value) is str and 0 < len(value) <= 4096, 'Explicit bounded output path')
    path = Path(value)
    require(path.is_absolute(), 'Parent supplies an absolute existing output directory')
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
                and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain existing output directory and ancestors')
    return path


class _FailureJournal:
    """Preopened unbuffered fd; bounded partial writes spend their allowance."""
    def __init__(self, directory, nonce, pid):
        self.path = directory / FAILURE_NAME
        self.caps = dict(phase=8192, primary=4096, secondary=2048, publication=2048)
        self.reserved = dict.fromkeys(self.caps, 0)
        self.confirmed = self.attempts = 0
        self.failure = self.close_failure = None
        self.closed = self.stream_close_returned = False
        self.close_secondary_failure = None
        self.last_write = self.binding = self.identity = None
        self.digest = hashlib.sha256()
        self.digest_known = True
        self.base = dict(schema=SCHEMA, nonce=nonce, worker_pid=pid,
                         observation_only=True, actual_authority=False,
                         scientific_completion=False)
        self.phases = {(name, position): _raw(dict(self.base, kind='STAGE',
            stage=name, position=position, timestamp_perf_counter_ns='UNOBSERVED',
            preencoded=True)) for name in PHASE_NAMES for position in ('BEFORE', 'RETURNED')}
        known = (MemoryError, ValueError, OSError, ImportError, SystemExit, KeyboardInterrupt)
        self.fallbacks = {}
        self.fallback_events = {}
        for error_type in (*known, None):
            failure = dict(type='UNOBSERVED' if error_type is None else error_type.__name__,
                           message='UNOBSERVED', traceback='UNOBSERVED',
                           details_unknown=True,
                           type_directly_observed=error_type is not None)
            self.fallback_events[error_type] = {
                (name, role): _raw(dict(self.base, kind='FAILURE', stage=name,
                    role=role, failure=failure, original_primary_not_replaced=True,
                    preencoded=True, timestamp_perf_counter_ns='UNOBSERVED'))
                for name in (*PHASE_NAMES, 'FAILURE_JOURNAL_CLOSE')
                for role in ('primary', 'secondary')}
            for attempts, returned in ((0, False), (1, False), (1, True)):
                value = dict(self.base, status='FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT',
                    import_attempts=attempts, import_call_returned=returned,
                    expected_exit_code=2,
                    primary_failure=failure, primary_failure_stage='UNOBSERVED',
                    secondary_failures='UNOBSERVED', minimal_failure_terminal=True,
                    fallback_preencoded=True, details_unknown=True,
                    failure_journal_basename=FAILURE_NAME,
                    event_log_binding='UNOBSERVED', event_log_identity='UNOBSERVED',
                    scientific_arrays_decoded=False, checkpoints_deserialized=False,
                    model_or_tensor_calls_by_worker=0, explicit_cuda_calls_by_worker=0,
                    automatic_retries=0, emergency_bytes=EMERGENCY_BYTES,
                    emergency_buffer_part_of_original_job_budget=True)
                self.fallbacks[(error_type, attempts, returned)] = (value, _raw(value))
        # Prebuild small bytes before opening the fd; failures here leak no fd.
        self.stream = self.path.open('xb', buffering=0)
        try:
            self.initial_identity = _identity(os.fstat(self.stream.fileno()))
        except BaseException as original_error:
            try:
                _close_constructor_stream(self.stream, original_error)
            except BaseException:
                pass
            raise

    def _append(self, raw, category):
        if self.failure is not None:
            raise self.failure
        require(not self.closed and len(raw) <= self.caps[category], 'Open bounded failure journal')
        require(self.reserved[category] + len(raw) <= self.caps[category],
                'Failure journal category reserve is never renewed')
        self.reserved[category] += len(raw)
        self.attempts += 1
        self.last_write = dict(bytes=len(raw), write_entered=True,
            write_returned=False, flush_returned=False, fsync_returned=False)
        try:
            written = self.stream.write(raw)
            self.last_write['write_returned'] = True
            self.last_write['write_return_value'] = written
            require(written == len(raw), 'Complete exclusive failure journal write')
            self.stream.flush()
            self.last_write['flush_returned'] = True
            os.fsync(self.stream.fileno())
            self.last_write['fsync_returned'] = True
            self.digest.update(raw)
            self.confirmed += len(raw)
        except BaseException as error:
            self.digest_known = False
            self.failure = error
            raise

    def phase(self, name, position):
        self._append(self.phases[(name, position)], 'phase')

    def record(self, error, stage, role):
        category = 'publication' if stage == 'DONE_PUBLISH' else role
        try:
            raw = _raw(dict(self.base, kind='FAILURE', stage=stage, role=role,
                failure=_failure(error), original_primary_not_replaced=True,
                timestamp_perf_counter_ns=time.perf_counter_ns(), preencoded=False))
            require(len(raw) <= self.caps[category], 'Bounded failure metadata record')
        except BaseException:
            raw = self.fallback_events.get(type(error), self.fallback_events[None])[(stage, role)]
        self._append(raw, category)

    def fallback(self, error, attempts, returned):
        error_type = type(error) if type(error) in self.fallback_events else None
        return self.fallbacks[(error_type, attempts, returned)]

    def close(self):
        require(not self.closed, 'One failure journal close attempt')
        self.closed = True
        try:
            original_error = None
            try:
                before = os.fstat(self.stream.fileno())
                require(_ordinary(before), 'Original ordinary failure journal fd')
                require((before.st_dev, before.st_ino) ==
                        (self.initial_identity['device'], self.initial_identity['inode']),
                        'Original failure journal fd physical identity')
                require(before.st_size <= FAILURE_BYTES_RESERVE,
                        'Partial failure journal bytes remain in the original reserve')
                require(_identity(self.path.lstat()) == _identity(before),
                        'Failure journal path matches original open fd')
            except BaseException as error:
                original_error = error
            try:
                self.stream.close()
                self.stream_close_returned = True
            except BaseException as error:
                if original_error is None:
                    original_error = error
                else:
                    self.close_secondary_failure = error
            if original_error is not None:
                raise original_error
            after = self.path.lstat()
            require(_identity(after) == _identity(before), 'Stable closed failure journal identity')
            self.identity = _identity(after)
            if self.digest_known and before.st_size == self.confirmed:
                self.binding = dict(path=str(self.path), bytes=self.confirmed,
                                    sha256=self.digest.hexdigest(),
                                    provenance='CONFIRMED_WRITES_INCREMENTAL_SHA_PARENT_RAW_RECHECK_REQUIRED')
        except BaseException as error:
            self.close_failure = error
            raise

    def receipt(self):
        return dict(path=str(self.path), byte_cap=FAILURE_BYTES_RESERVE,
            reserved_bytes=sum(self.reserved.values()), confirmed_bytes=self.confirmed,
            append_attempts=self.attempts, last_write=self.last_write,
            binding=self.binding, identity=self.identity,
            digest_provenance='CONFIRMED_COMPLETE_WRITE_FLUSH_FSYNC_RETURNS_ONLY',
            partial_bytes_unknown=self.failure is not None,
            close_attempted=self.closed, stream_close_returned=self.stream_close_returned,
            final_close_at_terminal_encoding='UNOBSERVED',
            failure=None if self.failure is None else _failure(self.failure))


class _Events:
    """Exclusive event sink with a confirmed-write digest; no close-time read."""
    def __init__(self, directory, nonce):
        self.path, self.nonce = directory / EVENT_NAME, nonce
        self.sequence = self.bytes = self.popen_intents = self.reserved_bytes = 0
        self.failure = self.close_failure = None
        self.last_write = self.binding = self.identity = None
        self.closed = self.stream_close_returned = False
        self.close_secondary_failure = None
        self.digest = hashlib.sha256()
        self.digest_known = True
        self.stream = self.path.open('xb', buffering=0)
        try:
            self.initial_identity = _identity(os.fstat(self.stream.fileno()))
        except BaseException as original_error:
            try:
                _close_constructor_stream(self.stream, original_error)
            except BaseException:
                pass
            raise

    def append(self, kind, **fields):
        if self.failure is not None:
            raise self.failure
        require(not self.closed, 'Metadata events end before stream close')
        try:
            event = dict(schema=SCHEMA, nonce=self.nonce, sequence=self.sequence + 1,
                timestamp_perf_counter_ns=time.perf_counter_ns(), worker_pid=os.getpid(),
                kind=kind, observation_only=True, actual_authority=False,
                scientific_completion=False, **fields)
            raw = _raw(event)
            require(len(raw) <= EVENT_BYTES_CAP, 'One event is at most sixteen KiB')
            require(self.reserved_bytes + len(raw) <= EVENT_LOG_BYTES_CAP,
                    'Event export retains failure and terminal reserves')
            self.reserved_bytes += len(raw)
            self.last_write = dict(bytes=len(raw), write_entered=True,
                write_returned=False, flush_returned=False, fsync_returned=False)
            written = self.stream.write(raw)
            self.last_write['write_returned'] = True
            self.last_write['write_return_value'] = written
            require(written == len(raw), 'Complete original metadata write')
            self.stream.flush()
            self.last_write['flush_returned'] = True
            os.fsync(self.stream.fileno())
            self.last_write['fsync_returned'] = True
            self.digest.update(raw)
            self.bytes += len(raw)
            self.sequence += 1
            if kind == 'POPEN_INTENT':
                self.popen_intents += 1
            return event
        except BaseException as error:
            self.digest_known = False
            self.failure = error
            raise

    def close(self):
        require(not self.closed, 'One metadata stream close attempt')
        self.closed = True
        try:
            original_error = None
            try:
                before = os.fstat(self.stream.fileno())
                require(_ordinary(before), 'Original ordinary event log fd')
                require((before.st_dev, before.st_ino) ==
                        (self.initial_identity['device'], self.initial_identity['inode']),
                        'Original saved event log fd physical identity')
                require(before.st_size <= EVENT_LOG_BYTES_CAP,
                        'Partial event log bytes remain within the original allowance')
                require(_identity(self.path.lstat()) == _identity(before),
                        'Original saved event path and fd five-field identity')
            except BaseException as error:
                original_error = error
            try:
                self.stream.close()
                self.stream_close_returned = True
            except BaseException as error:
                if original_error is None:
                    original_error = error
                else:
                    self.close_secondary_failure = error
            if original_error is not None:
                raise original_error
            after = self.path.lstat()
            require(_identity(after) == _identity(before), 'Stable closed saved event log')
            self.identity = _identity(after)
            if self.digest_known and before.st_size == self.bytes:
                self.binding = dict(path=str(self.path), bytes=self.bytes,
                    sha256=self.digest.hexdigest(),
                    provenance='CONFIRMED_WRITES_INCREMENTAL_SHA_PARENT_RAW_RECHECK_REQUIRED')
        except BaseException as error:
            self.close_failure = error
            raise

    def receipt(self):
        return dict(events=self.sequence, confirmed_event_bytes=self.bytes,
            reserved_event_bytes=self.reserved_bytes, popen_intents=self.popen_intents,
            last_write=self.last_write, failure=None if self.failure is None else _failure(self.failure),
            close_attempted=self.closed,
            stream_close_returned=self.stream_close_returned,
            close_failure=None if self.close_failure is None else _failure(self.close_failure),
            close_secondary_failure=None if self.close_secondary_failure is None else _failure(self.close_secondary_failure),
            binding=self.binding, identity=self.identity,
            digest_provenance='CONFIRMED_COMPLETE_WRITE_FLUSH_FSYNC_RETURNS_ONLY',
            partial_bytes_unknown=self.failure is not None,
            event_bytes_cap=EVENT_BYTES_CAP, log_bytes_cap=EVENT_LOG_BYTES_CAP,
            total_bytes_cap=TOTAL_BYTES_CAP, terminal_bytes_reserve=DONE_BYTES_RESERVE,
            failure_journal_bytes_reserve=FAILURE_BYTES_RESERVE, close_full_read_performed=False)


def run(out, nonce):
    """Explicit once-only diagnostic, with no model/native capability issuance."""
    global _ATTEMPTED
    require(type(nonce) is str and re.fullmatch(
        r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', nonce) is not None,
        'Parent supplies a canonical lowercase UUID nonce')
    require(sys.version_info[:2] == (3, 9) and sys.flags.isolated == 1
            and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1
            and sys.flags.utf8_mode == 1,
            'Original isolated no-site no-bytecode UTF8 base Python 3.9')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Parent sets the empty CUDA mask')
    require('torch' not in sys.modules, 'One cold default Torch import without framework reuse')
    require(not _ATTEMPTED, 'One worker import attempt including failure; no retry')
    _ATTEMPTED = True
    directory = _output_directory(out)
    done_path = directory / DONE_NAME
    require(not done_path.exists(), 'Original terminal path is absent')
    journal = _FailureJournal(directory, nonce, os.getpid())
    emergency_buffer = events = primary = None
    primary_stage = 'UNOBSERVED'
    secondary = []
    import_attempts = 0
    import_returned = False
    version = None
    hook_install_returned = False
    initial_cache = _platform_cache()
    initial_path = list(sys.path)
    stage = 'EMERGENCY_BUFFER'

    def remember(error, failed_stage):
        nonlocal primary, primary_stage
        if primary is None:
            primary, primary_stage = error, failed_stage
            role = 'primary'
        elif error is primary:
            return
        else:
            role = 'secondary'
            try:
                if len(secondary) < 4:
                    secondary.append(dict(stage=failed_stage, failure=_failure(error)))
            except BaseException:
                pass
        try:
            journal.record(error, failed_stage, role)
        except BaseException as journal_error:
            # Preserve the original object; a failed observer is not retried.
            if journal.failure is None:
                journal.failure = journal_error
                journal.digest_known = False

    def audit(event, arguments):
        if event != 'subprocess.Popen' or events.closed:
            return
        require(type(arguments) is tuple and len(arguments) >= 3,
                'Public subprocess.Popen intent metadata')
        # Never inspect arguments[3], repr, or the complete audit argument tuple.
        events.append('POPEN_INTENT', audit_event=event,
            executable=_audit_text(arguments[0]), args=_audit_arguments(arguments[1]),
            cwd=_audit_text(arguments[2]), environment_captured=False,
            intent_before_process_creation=True, child_pid='UNOBSERVED',
            child_native_image='UNOBSERVED', child_native_birth='UNOBSERVED', child_exit='UNOBSERVED')

    try:
        journal.phase(stage, 'BEFORE')
        emergency_buffer = bytearray(EMERGENCY_BYTES)
        journal.phase(stage, 'RETURNED')
        stage = 'EVENT_LOG_OPEN'
        journal.phase(stage, 'BEFORE')
        events = _Events(directory, nonce)
        journal.phase(stage, 'RETURNED')
        events.append('PHASE', phase='WORKER_READY', platform_cache=initial_cache,
            python_version=sys.version, isolation=True, no_site=True,
            dont_write_bytecode=True, utf8=True, cuda_mask_empty=True,
            mask_is_not_native_gpu_inactivity_proof=True,
            emergency_bytes=EMERGENCY_BYTES, emergency_buffer_part_of_original_job_budget=True)
        stage = 'AUDIT_HOOK_INSTALL'
        journal.phase(stage, 'BEFORE')
        sys.addaudithook(audit)
        hook_install_returned = True
        journal.phase(stage, 'RETURNED')
        stage = 'FRAMEWORK_PATH_APPEND'
        journal.phase(stage, 'BEFORE')
        require(str(FRAMEWORK_PATH) not in sys.path, 'One canonical framework path append')
        sys.path.append(str(FRAMEWORK_PATH))
        journal.phase(stage, 'RETURNED')
        events.append('PHASE', phase='IMPORT_BEFORE', platform_cache=_platform_cache(),
            framework_path=str(FRAMEWORK_PATH), site_pth_executed_by_worker=False,
            audit_hook_install_call_returned=hook_install_returned)
        stage = 'IMPORT_CALL'
        journal.phase(stage, 'BEFORE')
        import_attempts = 1
        torch = importlib.import_module('torch')
        import_returned = True
        journal.phase(stage, 'RETURNED')
        stage = 'IMPORT_METADATA'
        journal.phase(stage, 'BEFORE')
        observed_version = getattr(torch, '__version__', None)
        require(isinstance(observed_version, str) and len(observed_version) <= 256,
                'Returned Torch version is bounded string metadata')
        version = str(observed_version)
        events.append('PHASE', phase='IMPORT_AFTER', platform_cache=_platform_cache(),
            torch_version=version, import_call_returned=True,
            default_import_internal_native_effects='NOT_CLASSIFIED_BY_WORKER')
        journal.phase(stage, 'RETURNED')
    except BaseException as error:
        # First operation in the catch releases the original four-MiB reserve.
        emergency_buffer = None
        remember(error, stage)
        if events is not None:
            stage = 'IMPORT_FAILURE_EVENT'
            try:
                journal.phase(stage, 'BEFORE')
                events.append('PHASE', phase='IMPORT_FAILED', platform_cache=_platform_cache(),
                    failure=_failure(error), failure_stage=primary_stage,
                    import_attempts=import_attempts, import_call_returned=import_returned,
                    emergency_buffer_released=True)
                journal.phase(stage, 'RETURNED')
            except BaseException as recording_error:
                remember(recording_error, stage)
    finally:
        emergency_buffer = None
        if events is not None:
            stage = 'WORKER_TERMINAL_EVENT'
            try:
                journal.phase(stage, 'BEFORE')
                events.append('PHASE', phase='WORKER_TERMINAL', platform_cache=_platform_cache(),
                    import_attempts=import_attempts, import_call_returned=import_returned,
                    primary_failure=None if primary is None else _failure(primary),
                    primary_failure_stage=primary_stage)
                journal.phase(stage, 'RETURNED')
            except BaseException as recording_error:
                remember(recording_error, stage)
            stage = 'EVENT_LOG_CLOSE'
            try:
                # A failed journal may not prevent closing the original event fd.
                try:
                    journal.phase(stage, 'BEFORE')
                except BaseException as recording_error:
                    remember(recording_error, stage)
                events.close()
                journal.phase(stage, 'RETURNED')
            except BaseException as close_error:
                remember(close_error, stage)

    stage = 'RECEIPT_ENCODE'
    try:
        journal.phase(stage, 'BEFORE')
        require(primary is not None or (events is not None and events.binding is not None),
                'A success terminal needs confirmed event-log closure')
        receipt, raw = _build_receipt(schema=SCHEMA,
            status='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED' if primary is None and import_returned
                   else 'FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT',
            nonce=nonce, worker_pid=os.getpid(), python_version=sys.version,
            timestamp_perf_counter_ns=time.perf_counter_ns(), import_attempts=import_attempts,
            import_call_returned=import_returned, torch_version_after=version,
            expected_exit_code=0 if primary is None and import_returned else 2,
            audit_hook_install_call_returned=hook_install_returned,
            audit_hook_removal_not_supported=True, audit_capture='POPEN_INTENT_ONLY_NO_ENVIRONMENT',
            audit_failure_can_prevent_subprocess_creation=True,
            audit_intent_window='EXPLICIT_IMPORT_THROUGH_TERMINAL_STREAM_CLOSE',
            post_terminal_intents_not_recorded_by_worker=True,
            platform_cache_before=initial_cache, platform_cache_after=_platform_cache(),
            original_sys_path=initial_path, framework_path_appended=str(FRAMEWORK_PATH),
            log='UNOBSERVED' if events is None else events.receipt(),
            failure_journal=journal.receipt(),
            primary_failure=None if primary is None else _failure(primary),
            primary_failure_stage=primary_stage, secondary_failures=secondary,
            actual_child_pid_image_birth_exit_source='EXTERNAL_WIN32_DEBUG_OBSERVATION_REQUIRED',
            actual_child_pid_image_birth_exit_verified=False,
            observation_only=True, actual_authority=False, scientific_completion=False,
            fixture_only=False, model_or_tensor_calls_by_worker=0, explicit_cuda_calls_by_worker=0,
            scientific_arrays_decoded=False, checkpoints_deserialized=False,
            empty_cuda_mask_is_not_native_gpu_inactivity_proof=True,
            default_import_internal_native_effects='NOT_CLASSIFIED_BY_WORKER', automatic_retries=0,
            explicit_platform_cache_assignment_or_warmup=False, popen_monkeypatched=False,
            site_pth_executed_by_worker=False, emergency_bytes=EMERGENCY_BYTES,
            emergency_buffer_released_before_caught_failure_metadata=True,
            emergency_buffer_part_of_original_job_budget=True,
            total_bytes_cap=TOTAL_BYTES_CAP, event_log_bytes_cap=EVENT_LOG_BYTES_CAP,
            failure_journal_bytes_cap=FAILURE_BYTES_RESERVE, terminal_bytes_reserve=DONE_BYTES_RESERVE,
            minimal_failure_terminal=False, publication_attempts=1)
        journal.phase(stage, 'RETURNED')
    except BaseException as encoding_error:
        remember(encoding_error, stage)
        try:
            receipt = dict(journal.base, status='FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT',
                import_attempts=import_attempts, import_call_returned=import_returned,
                expected_exit_code=2,
                primary_failure=_failure(primary), primary_failure_stage=primary_stage,
                secondary_failures=secondary, minimal_failure_terminal=True,
                fallback_preencoded=False, failure_journal_basename=FAILURE_NAME,
                event_log_binding='UNOBSERVED' if events is None or events.binding is None else events.binding,
                event_log_identity='UNOBSERVED' if events is None or events.identity is None else events.identity,
                model_or_tensor_calls_by_worker=0, explicit_cuda_calls_by_worker=0,
                scientific_arrays_decoded=False, checkpoints_deserialized=False,
                automatic_retries=0, publication_attempts=1)
            raw = _raw(receipt)
            require(len(raw) <= DONE_BYTES_RESERVE, 'Bounded minimal FAIL terminal')
        except BaseException as fallback_error:
            remember(fallback_error, stage)
            receipt, raw = journal.fallback(primary, import_attempts, import_returned)

    stage = 'DONE_PUBLISH'
    publication_error = None
    try:
        try:
            journal.phase(stage, 'BEFORE')
        except BaseException as recording_error:
            remember(recording_error, stage)
            # A previously encoded PASS cannot survive an observer failure.
            receipt, raw = journal.fallback(primary, import_attempts, import_returned)
        # No preopened terminal, replacement, second xb, or retry on write failure.
        with done_path.open('xb', buffering=0) as stream:
            require(stream.write(raw) == len(raw), 'Complete exclusive worker terminal write')
            stream.flush()
            os.fsync(stream.fileno())
        journal.phase(stage, 'RETURNED')
    except BaseException as error:
        publication_error = error
        remember(error, stage)
    finally:
        try:
            journal.close()
        except BaseException as close_error:
            remember(close_error, 'FAILURE_JOURNAL_CLOSE')
            if publication_error is None:
                publication_error = close_error
    if publication_error is not None:
        raise publication_error
    return receipt


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        command='--import-once --out ABSOLUTE_EXISTING_DIRECTORY --nonce LOWERCASE_UUID',
        event_basename=EVENT_NAME, terminal_basename=DONE_NAME,
        failure_journal_basename=FAILURE_NAME, event_bytes_cap=EVENT_BYTES_CAP,
        total_bytes_cap=TOTAL_BYTES_CAP, event_log_bytes_cap=EVENT_LOG_BYTES_CAP,
        failure_journal_bytes_cap=FAILURE_BYTES_RESERVE, terminal_bytes_reserve=DONE_BYTES_RESERVE,
        emergency_bytes=EMERGENCY_BYTES, emergency_buffer_part_of_original_job_budget=True,
        failure_publication_best_effort=True, oom_persistence_guaranteed=False,
        terminal_exclusive_attempts_max=1, fallback_can_pass=False,
        traceback_frame_cap=TRACEBACK_FRAME_CAP, traceback_fields=['filename', 'function', 'lineno'],
        traceback_locals_captured=False, traceback_source_lines_captured=False,
        observer='PUBLIC_SYS_ADDAUDITHOOK_SUBPROCESS_POPEN_INTENT',
        audit_failure_can_prevent_subprocess_creation=True,
        environment_captured=False, platform_cache_warmed=False, torch_import_attempts=0,
        explicit_cuda_calls=0, model_or_tensor_calls=0, native_process_identity_observed=False,
        actual_authority=False, scientific_completion=False, arrays_decoded=False)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True))
        return 0
    if len(arguments) != 5 or arguments[0] != '--import-once' \
            or arguments[1] != '--out' or arguments[3] != '--nonce':
        return 2
    try:
        result = run(arguments[2], arguments[4])
    except BaseException as error:
        print(json.dumps(dict(schema=SCHEMA, status='WORKER_SETUP_OR_PUBLICATION_FAILED',
            failure=_failure(error), actual_authority=False), sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(dict(schema=SCHEMA, status=result['status'],
        import_attempts=result['import_attempts'], actual_authority=False), sort_keys=True))
    return 0 if result['status'] == 'PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
