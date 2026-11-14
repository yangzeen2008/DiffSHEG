"""One default CPU Torch import with bounded public Popen-intent observations.

Default/--describe is standard-library metadata only. The explicit parent owns
the existing output directory and nonce, sets CUDA_VISIBLE_DEVICES='', and
starts base Python 3.9 with -I -S -B -X utf8. This worker appends the canonical
site-packages path without executing .pth files or warming platform caches.

sys.addaudithook reports a subprocess.Popen intent before process creation.
It supplies no child PID, native image/birth, exit or Job-membership proof;
those facts must come from the parent's independent Win32 debug observation.
The worker makes no explicit CUDA, tensor, model, checkpoint or data calls.
An empty CUDA mask does not prove that default import had no native/GPU effects.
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
SCHEMA = 'development_sampling_torch_import_cpu_worker_v1'
EVENT_NAME = 'torch_import_events_v1.ndjson'
DONE_NAME = 'worker_done_v1.json'
EVENT_BYTES_CAP = 16 << 10
TOTAL_BYTES_CAP = 256 << 10
DONE_BYTES_RESERVE = 16 << 10
EVENT_LOG_BYTES_CAP = TOTAL_BYTES_CAP - DONE_BYTES_RESERVE
_ATTEMPTED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _failure(error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(type=type(error).__name__[:160], message=message)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _raw(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(',', ':')).encode('ascii') + b'\n'


def _platform_cache():
    # Read the original module dictionary only. Never call platform.system,
    # platform.uname, win32_ver, or assign/cache a fabricated observation.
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


class _Events:
    """Exclusive bounded metadata sink; a failed write cannot be retried."""
    def __init__(self, directory, nonce):
        self.path, self.nonce = directory / EVENT_NAME, nonce
        self.stream = self.path.open('xb')
        self.sequence = self.bytes = self.popen_intents = 0
        self.failure = None
        self.last_write = None
        self.close_failure = None
        self.closed = False
        self.binding = self.identity = None

    def append(self, kind, **fields):
        if self.failure is not None:
            raise self.failure
        require(not self.closed, 'Metadata events end before stream close')
        try:
            event = dict(schema=SCHEMA, nonce=self.nonce, sequence=self.sequence + 1,
                         timestamp_perf_counter_ns=time.perf_counter_ns(),
                         worker_pid=os.getpid(), kind=kind,
                         observation_only=True, actual_authority=False,
                         scientific_completion=False, **fields)
            raw = _raw(event)
            require(len(raw) <= EVENT_BYTES_CAP, 'One event is at most sixteen KiB')
            require(self.bytes + len(raw) <= EVENT_LOG_BYTES_CAP,
                    'Event export keeps one terminal metadata reserve')
            self.last_write = dict(bytes=len(raw), write_entered=True,
                                   write_returned=False, flush_returned=False,
                                   fsync_returned=False)
            written = self.stream.write(raw)
            self.last_write['write_returned'] = True
            self.last_write['write_return_value'] = written
            require(written == len(raw), 'Complete original metadata write')
            self.stream.flush()
            self.last_write['flush_returned'] = True
            os.fsync(self.stream.fileno())
            self.last_write['fsync_returned'] = True
            self.bytes += len(raw)
            self.sequence += 1
            if kind == 'POPEN_INTENT':
                self.popen_intents += 1
            return event
        except BaseException as error:
            self.failure = error
            raise

    def close(self):
        require(not self.closed, 'One metadata stream close attempt')
        self.closed = True
        try:
            self.stream.close()
            before = self.path.lstat()
            require(stat.S_ISREG(before.st_mode) and not stat.S_ISLNK(before.st_mode)
                    and not getattr(before, 'st_file_attributes', 0) & 0x400,
                    'Original ordinary event log')
            with self.path.open('rb') as stream:
                require(_identity(os.fstat(stream.fileno())) == _identity(before),
                        'Opened original saved metadata log')
                raw = stream.read(EVENT_LOG_BYTES_CAP + 1)
                require(_identity(os.fstat(stream.fileno())) == _identity(before),
                        'Stable saved metadata log handle')
            require(len(raw) <= EVENT_LOG_BYTES_CAP
                    and _identity(self.path.lstat()) == _identity(before),
                    'Bounded stable saved metadata log')
            self.binding = dict(path=str(self.path), bytes=len(raw),
                                sha256=hashlib.sha256(raw).hexdigest())
            self.identity = _identity(before)
        except BaseException as error:
            self.close_failure = error
            raise

    def receipt(self):
        return dict(events=self.sequence, confirmed_event_bytes=self.bytes,
                    popen_intents=self.popen_intents, last_write=self.last_write,
                    failure=None if self.failure is None else _failure(self.failure),
                    close_attempted=self.closed,
                    close_failure=None if self.close_failure is None else _failure(self.close_failure),
                    binding=self.binding, identity=self.identity,
                    event_bytes_cap=EVENT_BYTES_CAP, log_bytes_cap=EVENT_LOG_BYTES_CAP,
                    total_bytes_cap=TOTAL_BYTES_CAP, terminal_bytes_reserve=DONE_BYTES_RESERVE)


def run(out, nonce):
    """Explicit metadata diagnostic; never grants model/native execution rights."""
    global _ATTEMPTED
    require(type(nonce) is str and re.fullmatch(
        r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', nonce) is not None,
        'Parent supplies a canonical lowercase UUID nonce')
    require(sys.version_info[:2] == (3, 9) and sys.flags.isolated == 1
            and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1
            and sys.flags.utf8_mode == 1,
            'Original isolated no-site no-bytecode UTF8 base Python 3.9')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Parent sets the empty CUDA mask')
    require('torch' not in sys.modules, 'One cold default Torch import without prior framework reuse')
    require(not _ATTEMPTED, 'One worker import attempt including failure; no retry')
    _ATTEMPTED = True
    directory = _output_directory(out)
    require(not (directory / DONE_NAME).exists(), 'Original terminal path is absent')
    events = _Events(directory, nonce)
    primary = None
    secondary = []
    import_attempts = 0
    import_returned = False
    version = None
    hook_install_returned = False
    initial_cache = _platform_cache()
    initial_path = list(sys.path)

    def remember(error):
        nonlocal primary
        if primary is None:
            primary = error
        elif error is not primary:
            secondary.append(_failure(error))

    def audit(event, arguments):
        if event != 'subprocess.Popen':
            return
        # The saved intent window ends with terminal stream close. Keep the
        # installed public hook inert afterward so it cannot veto an atexit
        # subprocess; the parent's debug observation owns the full lifetime.
        if events.closed:
            return
        # Deliberately never read arguments[3] (the environment), nor repr or
        # serialize the complete audit arguments tuple. These are intentions.
        require(type(arguments) is tuple and len(arguments) >= 3,
                'Public subprocess.Popen intent metadata')
        events.append('POPEN_INTENT', audit_event=event,
                      executable=_audit_text(arguments[0]),
                      args=_audit_arguments(arguments[1]),
                      cwd=_audit_text(arguments[2]),
                      environment_captured=False, intent_before_process_creation=True,
                      child_pid='UNOBSERVED', child_native_image='UNOBSERVED',
                      child_native_birth='UNOBSERVED', child_exit='UNOBSERVED')

    try:
        events.append('PHASE', phase='WORKER_READY', platform_cache=initial_cache,
                      python_version=sys.version, isolation=True, no_site=True,
                      dont_write_bytecode=True, utf8=True,
                      cuda_mask_empty=True, mask_is_not_native_gpu_inactivity_proof=True)
        sys.addaudithook(audit)
        hook_install_returned = True
        require(str(FRAMEWORK_PATH) not in sys.path, 'One explicit canonical framework path append')
        sys.path.append(str(FRAMEWORK_PATH))
        events.append('PHASE', phase='IMPORT_BEFORE', platform_cache=_platform_cache(),
                      framework_path=str(FRAMEWORK_PATH), site_pth_executed_by_worker=False,
                      audit_hook_install_call_returned=hook_install_returned)
        import_attempts = 1
        torch = importlib.import_module('torch')
        import_returned = True
        observed_version = getattr(torch, '__version__', None)
        require(isinstance(observed_version, str) and len(observed_version) <= 256,
                'Returned Torch version is bounded string metadata')
        version = str(observed_version)
        events.append('PHASE', phase='IMPORT_AFTER', platform_cache=_platform_cache(),
                      torch_version=version, import_call_returned=True,
                      default_import_internal_native_effects='NOT_CLASSIFIED_BY_WORKER')
    except BaseException as error:
        remember(error)
        try:
            events.append('PHASE', phase='IMPORT_FAILED', platform_cache=_platform_cache(),
                          failure=_failure(error), import_attempts=import_attempts,
                          import_call_returned=import_returned)
        except BaseException as recording_error:
            remember(recording_error)
    finally:
        try:
            events.append('PHASE', phase='WORKER_TERMINAL', platform_cache=_platform_cache(),
                          import_attempts=import_attempts, import_call_returned=import_returned,
                          primary_failure=None if primary is None else _failure(primary))
        except BaseException as recording_error:
            remember(recording_error)
        try:
            events.close()
        except BaseException as close_error:
            remember(close_error)

    receipt = dict(schema=SCHEMA,
        status='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED' if primary is None and import_returned
               else 'FAIL_CPU_DEFAULT_TORCH_IMPORT_ATTEMPT',
        nonce=nonce, worker_pid=os.getpid(), python_version=sys.version,
        timestamp_perf_counter_ns=time.perf_counter_ns(),
        import_attempts=import_attempts, import_call_returned=import_returned,
        torch_version_after=version, audit_hook_install_call_returned=hook_install_returned,
        audit_hook_removal_not_supported=True, audit_capture='POPEN_INTENT_ONLY_NO_ENVIRONMENT',
        audit_intent_window='EXPLICIT_IMPORT_THROUGH_TERMINAL_STREAM_CLOSE',
        post_terminal_intents_not_recorded_by_worker=True,
        platform_cache_before=initial_cache, platform_cache_after=_platform_cache(),
        original_sys_path=initial_path, framework_path_appended=str(FRAMEWORK_PATH),
        log=events.receipt(), primary_failure=None if primary is None else _failure(primary),
        secondary_failures=secondary,
        actual_child_pid_image_birth_exit_source='EXTERNAL_WIN32_DEBUG_OBSERVATION_REQUIRED',
        actual_child_pid_image_birth_exit_verified=False,
        observation_only=True, actual_authority=False, scientific_completion=False,
        fixture_only=False, model_or_tensor_calls_by_worker=0, explicit_cuda_calls_by_worker=0,
        scientific_arrays_decoded=False, checkpoints_deserialized=False,
        empty_cuda_mask_is_not_native_gpu_inactivity_proof=True,
        default_import_internal_native_effects='NOT_CLASSIFIED_BY_WORKER',
        automatic_retries=0, explicit_platform_cache_assignment_or_warmup=False,
        popen_monkeypatched=False, site_pth_executed_by_worker=False)
    raw = _raw(receipt)
    require(len(raw) <= DONE_BYTES_RESERVE, 'Bounded unique worker terminal metadata')
    require(events.binding is not None and events.binding['bytes'] + len(raw) <= TOTAL_BYTES_CAP,
            'One event log and terminal remain within the original aggregate metadata budget')
    with (directory / DONE_NAME).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive worker terminal write')
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
                command='--import-once --out ABSOLUTE_EXISTING_DIRECTORY --nonce LOWERCASE_UUID',
                event_basename=EVENT_NAME, terminal_basename=DONE_NAME,
                event_bytes_cap=EVENT_BYTES_CAP, total_bytes_cap=TOTAL_BYTES_CAP,
                observer='PUBLIC_SYS_ADDAUDITHOOK_SUBPROCESS_POPEN_INTENT',
                environment_captured=False, platform_cache_warmed=False,
                torch_import_attempts=0, explicit_cuda_calls=0, model_or_tensor_calls=0,
                native_process_identity_observed=False, actual_authority=False,
                scientific_completion=False, arrays_decoded=False)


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
                              failure=_failure(error), actual_authority=False), sort_keys=True),
              file=sys.stderr)
        return 2
    print(json.dumps(dict(schema=SCHEMA, status=result['status'],
                          import_attempts=result['import_attempts'],
                          popen_intents=result['log']['popen_intents'], actual_authority=False),
                     sort_keys=True))
    return 0 if result['status'] == 'PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
