"""E191 explicit original-Job CPU custody, never research/GPU authority.

Import and metadata validators are pure. Only the concrete Windows producer
can register parent custody. Its original Job handle is duplicated with QUERY
rights into its original suspended Popen. The isolated worker observes that
handle itself; no JSON flag or injected observation grants custody. Tokens are
process-local, opaque and single-use. Material metadata is declared, not read.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import weakref

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e191_native_close_integration_20261011/cpu_native_entry_v3'
ENVELOPE_SCHEMA = 'development_sampling_native_cpu_envelope_v3'
RECEIPT_SCHEMA = 'development_sampling_native_cpu_custody_receipt_v3'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
SEAL_RESERVE_BYTES = 256 << 10
HELPER_BINDING = dict(path='utils/rollout_process_supervisor.py', bytes=34068,
    sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')
CLOSE_BINDING = dict(path='assets/development_sampling_popen_close_v1.py', bytes=18744,
    sha256='2ba2911c635550e931698e12fb4ed940bc499bc5c0f886c2f9682c2deff6d9b7')
MATERIAL_PROFILE_SHA256 = 'fc7bdb01da838dcc09a61daa07292f736b2f2f9abf26d974b13592670e8d5db1'
MATERIAL_PROFILE_METADATA = dict(schema='development_sampling_declared_material_profile_metadata_v1',
    original_profile_schema='development_sampling_full_material_profile_v2',
    original_profile_sha256=MATERIAL_PROFILE_SHA256, material_binding_metadata_only=True,
    material_files_current_verified=False)
SOURCE_PATHS = (
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_native_custody_v4.py',
    'assets/development_sampling_native_entry_supervisor_v3.py',
    'assets/development_sampling_native_entry_worker_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'utils/rollout_process_supervisor.py')
IDENTITY_KEYS = ('pid', 'create_time', 'executable', 'parent_pid', 'native_create_time_100ns')
CONTEXT_KEYS = ('descriptor', 'owner', 'worker', 'caps', 'job_name', 'command',
    'source_bindings', 'source_snapshot', 'runtime_profile', 'runtime_snapshot',
    'material_profile', 'material_profile_sha256', 'namespace', 'duplicate_job_handle')
RIGHT_KEYS = ('cpu_only', 'actual_authority', 'gpu_capability_issued',
    'model_authority', 'reference_authority')
ENVELOPE_KEYS = CONTEXT_KEYS + ('schema',) + RIGHT_KEYS
RECEIPT_KEYS = CONTEXT_KEYS + ('schema', 'role', 'cpu_only',
    'native_observation_verified', 'cpu_entry_consumed', 'native_clock_sample',
    'native_clock_receipt', 'material_files_current_verified', 'actual_authority',
    'gpu_capability_issued', 'model_authority', 'reference_authority', 'model_calls',
    'arrays_decoded', 'job_handle_access')
MAX_FILES = 128
MAX_SOURCE_BYTES = 32 << 20
MAX_FILE_BYTES = 1 << 20
CHUNK_BYTES = 1 << 16
_factory = object()
_jobs = weakref.WeakKeyDictionary()
_tokens = weakref.WeakKeyDictionary()
_owner_nonces = set()
_worker_entries = set()
_failed_native_jobs = {}
_cleanup_jobs = weakref.WeakKeyDictionary()


class NativeCustodyError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise NativeCustodyError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _clock_receipt(clock, sample):
    # Normalize only the two documented native host/boot tuples. Preserve all
    # other native value types for the strict receipt validator below.
    receipt = copy.deepcopy(clock.last_receipt)
    require(type(receipt) is dict and type(receipt.get('calls')) is list
        and len(receipt['calls']) == 6, 'Original complete native clock receipt')
    for index, label in ((0, 'identity_before'), (4, 'identity_after')):
        row = receipt['calls'][index]
        require(type(row) is dict and row.get('api') == label
            and type(row.get('value')) is tuple and len(row['value']) == 2,
            'Original native identity tuple at the documented trace location')
        row['value'] = list(row['value'])
    _validate_clock_receipt(receipt, sample)
    return receipt


def _qpc():
    from assets import development_sampling_qpc_contract_v1 as module
    return module


def _runtime():
    from assets import development_sampling_cpu_runtime_v1 as module
    return module


def _int(value, minimum=0):
    require(type(value) is int and minimum <= value <= (1 << 63) - 1,
        'Exact bounded integer required')
    return value


def validate_caps(value):
    require(type(value) is dict and set(value) == set(CAPS)
        and all(type(value[key]) is int and value[key] == CAPS[key] for key in CAPS),
        'Immutable original 900/10000/2GiB/8GiB/32MiB caps required')
    return copy.deepcopy(value)


def validate_sources(value):
    require(type(value) is list and len(SOURCE_PATHS) <= len(value) <= MAX_FILES,
        'Bounded complete CPU source closure required')
    paths = []
    for row in value:
        require(type(row) is dict and set(row) == {'path', 'bytes', 'sha256'}, 'Closed source binding')
        path = row['path']
        require(type(path) is str and path and '\\' not in path and ':' not in path
            and not path.startswith('/') and all(part not in ('', '.', '..') for part in path.split('/')),
            'Plain relative source path required')
        _int(row['bytes']); require(row['bytes'] <= MAX_FILE_BYTES, 'Small source file bound')
        require(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None,
            'Exact SHA-256 required')
        paths.append(path)
    require(paths == sorted(set(paths)) and set(SOURCE_PATHS).issubset(paths),
        'Sorted unique complete declared CPU source closure')
    require(sum(row['bytes'] for row in value) <= MAX_SOURCE_BYTES, 'Separate small source input cap')
    by_path = {row['path']: row for row in value}
    require(by_path[HELPER_BINDING['path']] == HELPER_BINDING
        and by_path[_qpc().CLOCK_BINDING['path']] == _qpc().CLOCK_BINDING
        and by_path[CLOSE_BINDING['path']] == CLOSE_BINDING,
        'Original frozen native implementation bindings')
    return copy.deepcopy(value)


def _validate_identity(value):
    require(type(value) is dict and set(value) == set(IDENTITY_KEYS), 'Closed independently observed process identity')
    _int(value['pid'], 1); _int(value['parent_pid']); _int(value['native_create_time_100ns'], 1)
    require(type(value['create_time']) is float and math.isfinite(value['create_time'])
        and value['create_time'] > 0, 'Finite original process birth')
    require(type(value['executable']) is str and Path(value['executable']).is_absolute()
        and '\x00' not in value['executable'], 'Absolute observed executable')


def _validate_snapshot(value, bindings):
    require(type(value) is list and len(value) == len(bindings), 'Complete original source snapshots')
    for row, binding in zip(value, bindings):
        require(type(row) is dict and set(row) == {'binding', 'identity'} and row['binding'] == binding,
            'Original ordered source binding')
        identity = row['identity']
        require(type(identity) is dict and set(identity) == {'dev', 'inode', 'size', 'mtime_ns', 'ctime_ns'},
            'Closed source inode identity')
        for number in identity.values(): _int(number)
        require(identity['size'] == binding['bytes'], 'Exact original source size')


def _validate_context(value):
    descriptor = _qpc().validate_descriptor(value['descriptor'])
    require(descriptor['wall_seconds'] == 900, 'Original full 900-second owner')
    validate_caps(value['caps'])
    _validate_identity(value['owner']); _validate_identity(value['worker'])
    require(descriptor['owner_pid'] == value['owner']['pid']
        and descriptor['owner_create_time'] == value['owner']['create_time']
        and value['worker']['parent_pid'] == value['owner']['pid']
        and value['worker']['pid'] != value['owner']['pid'], 'Original owner and direct worker join')
    require(value['namespace'] == NAMESPACE and type(value['namespace']) is str,
        'Fresh E191 fixed CPU namespace')
    require(value['job_name'] == 'DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'],
        'Original duplicate provenance label, not named Job authority')
    _int(value['duplicate_job_handle'], 1)
    command = value['command']
    require(type(command) is list and 5 <= len(command) <= 20
        and all(type(arg) is str and arg and '\x00' not in arg and len(arg) <= 8192 for arg in command)
        and command[1:4] == ['-I', '-S', '-B']
        and command[4] == str(ROOT / 'assets/development_sampling_native_entry_worker_v3.py'),
        'Exact isolated E191 worker argv required')
    runtime = _runtime()
    profile = runtime.validate_profile(value['runtime_profile'])
    runtime._validate_snapshot(value['runtime_snapshot'], ROOT)
    require(value['runtime_snapshot']['profile'] == profile and command[0] == profile['base_executable']
        and os.path.normcase(value['worker']['executable']) == os.path.normcase(command[0]),
        'Original runtime and worker image join')
    bindings = validate_sources(value['source_bindings'])
    _validate_snapshot(value['source_snapshot'], bindings)
    require(type(value['material_profile']) is dict
        and canonical(value['material_profile']) == canonical(MATERIAL_PROFILE_METADATA)
        and type(value['material_profile_sha256']) is str
        and value['material_profile_sha256'] == MATERIAL_PROFILE_SHA256,
        'Declared old material profile label only; no current material file proof')


def _validate_rights(value):
    require(value['cpu_only'] is True and all(value[key] is False for key in RIGHT_KEYS if key != 'cpu_only'),
        'CPU custody confers no research/model/reference/GPU authority')


def validate_envelope(value):
    """Pure candidate metadata validation. This never registers a token."""
    require(type(value) is dict and set(value) == set(ENVELOPE_KEYS)
        and value['schema'] == ENVELOPE_SCHEMA, 'Closed candidate CPU envelope')
    _validate_rights(value); _validate_context(value)
    return copy.deepcopy(value)


def _validate_clock_receipt(receipt, sample):
    require(type(receipt) is dict and set(receipt).issubset({'status', 'calls', 'loader'})
        and {'status', 'calls'}.issubset(receipt) and receipt['status'] == 'NATIVE_SAMPLE_VALIDATED',
        'Validated six-call native clock receipt')
    if 'loader' in receipt: require(receipt['loader'] == 'LOADED', 'Actual native clock loader')
    labels = ('identity_before', 'frequency_before', 'counter_before_validation',
        'frequency_after', 'identity_after', 'counter_after_validation')
    require(type(receipt['calls']) is list and len(receipt['calls']) == 6, 'Exactly six native clock calls')
    values = []
    for row, label in zip(receipt['calls'], labels):
        require(type(row) is dict and set(row) == {'api', 'status', 'value'}
            and row['api'] == label and row['status'] == 'RETURNED', 'Ordered completed native call')
        values.append(row['value'])
    require(values[0] == values[4] == [sample['host_id'], sample['boot_id']]
        and type(values[1]) is int and type(values[3]) is int
        and values[1] == values[3] == sample['frequency_hz']
        and type(values[2]) is int and type(values[5]) is int
        and 0 <= values[2] <= values[5] == sample['tick'], 'Native receipt binds actual decision tick')


def validate_receipt(value):
    """Pure receipt inspection, never admission or registration."""
    require(type(value) is dict and set(value) == set(RECEIPT_KEYS)
        and value['schema'] == RECEIPT_SCHEMA, 'Closed native CPU consumption receipt')
    _validate_rights(value); _validate_context(value)
    require(value['role'] in ('PARENT', 'WORKER') and type(value['role']) is str
        and value['native_observation_verified'] is True and value['cpu_entry_consumed'] is True
        and value['material_files_current_verified'] is False and value['arrays_decoded'] is False
        and type(value['model_calls']) is int and value['model_calls'] == 0,
        'CPU scalar observation and consumption only')
    require(value['job_handle_access'] == ('ORIGINAL_PARENT' if value['role'] == 'PARENT' else 'QUERY_ONLY_WORKER'),
        'Original parent or query-only worker handle')
    tick = _qpc().require_domain(value['descriptor'], value['native_clock_sample'])
    require(tick < value['descriptor']['owner_deadline_tick'], 'Consumption within original owner lifetime')
    _validate_clock_receipt(value['native_clock_receipt'], value['native_clock_sample'])
    return copy.deepcopy(value)


def require_real_gpu_capability(*args, **kwargs):
    raise NativeCustodyError('CPU native custody never issues a real GPU/model/reference capability')


def _windows():
    require(os.name == 'nt', 'Concrete Windows original Job required')
    import ctypes as c
    from ctypes import wintypes as w
    k = c.WinDLL('kernel32', use_last_error=True)
    definitions = {
        'GetCurrentProcess': ([], w.HANDLE),
        'GetProcessId': ([w.HANDLE], w.DWORD),
        'GetProcessTimes': ([w.HANDLE, c.POINTER(w.FILETIME), c.POINTER(w.FILETIME),
            c.POINTER(w.FILETIME), c.POINTER(w.FILETIME)], w.BOOL),
        'IsProcessInJob': ([w.HANDLE, w.HANDLE, c.POINTER(w.BOOL)], w.BOOL),
        'DuplicateHandle': ([w.HANDLE, w.HANDLE, w.HANDLE, c.POINTER(w.HANDLE), w.DWORD, w.BOOL, w.DWORD], w.BOOL),
        'QueryInformationJobObject': ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p], w.BOOL),
        'OpenProcess': ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
        'CloseHandle': ([w.HANDLE], w.BOOL),
        'GetExitCodeProcess': ([w.HANDLE, c.POINTER(w.DWORD)], w.BOOL),
        'GetHandleInformation': ([w.HANDLE, c.POINTER(w.DWORD)], w.BOOL),
    }
    for name, (args, result) in definitions.items():
        function = getattr(k, name); function.argtypes = args; function.restype = result
    return c, w, k


def _checked(result, c):
    if not result: raise c.WinError(c.get_last_error())
    return result


def _native_birth(api, handle, expected_pid):
    c, w, k = api
    require(int(k.GetProcessId(w.HANDLE(handle))) == expected_pid, 'Original native handle PID')
    birth, exit_time, kernel, user = w.FILETIME(), w.FILETIME(), w.FILETIME(), w.FILETIME()
    _checked(k.GetProcessTimes(w.HANDLE(handle), c.byref(birth), c.byref(exit_time),
        c.byref(kernel), c.byref(user)), c)
    code = w.DWORD(); _checked(k.GetExitCodeProcess(w.HANDLE(handle), c.byref(code)), c)
    require(code.value == 259, 'Original native process still active')
    return (int(birth.dwHighDateTime) << 32) | int(birth.dwLowDateTime)


def _member_ids(api, handle):
    c, w, k = api
    raw = c.create_string_buffer(8 + c.sizeof(c.c_size_t) * 64)
    _checked(k.QueryInformationJobObject(w.HANDLE(handle), 3, raw, c.sizeof(raw), None), c)
    assigned, count = c.c_ulong.from_buffer(raw, 0).value, c.c_ulong.from_buffer(raw, 4).value
    require(assigned == count and count <= 64, 'Complete bounded actual Job PID list')
    return sorted(int(pid) for pid in (c.c_size_t * count).from_buffer(raw, 8))


def _in_job(api, process_handle, job_handle):
    c, w, k = api; belongs = w.BOOL()
    _checked(k.IsProcessInJob(w.HANDLE(process_handle), w.HANDLE(job_handle), c.byref(belongs)), c)
    require(bool(belongs.value), 'Exact original native Job membership required')


class NativeJob:
    __slots__ = ('__weakref__',)
    def __init__(self, key=None):
        require(key is _factory, 'Only the concrete original Job producer constructs custody')

    @property
    def handle(self): return _job(self)['native'].handle

    @property
    def name(self): return _job(self)['name']

    def duplicate_to(self, process):
        record = _job(self); _real_popen(process)
        require(record['process'] is None and not record['attached'], 'Exactly one original suspended Popen duplicate')
        _job_sample(record)
        original_process = process; original_pid = process.pid
        original_handle_object = process._handle; original_handle_value = int(original_handle_object)
        record.update(process=original_process, process_pid=original_pid,
            process_handle_object=original_handle_object, process_handle=original_handle_value)
        c, w, k = record['api']; target = w.HANDLE()
        original_birth = _native_birth(record['api'], original_handle_value, original_pid)
        record['process_birth'] = original_birth
        require(process._handle is original_handle_object and process.pid == original_pid
            and int(process._handle) == original_handle_value, 'Original Popen identity unchanged after native birth')
        current = k.GetCurrentProcess()
        # QUERY only, non-inheritable, no DUPLICATE_SAME_ACCESS.
        _checked(k.DuplicateHandle(current, w.HANDLE(record['native'].handle),
            w.HANDLE(original_handle_value), c.byref(target), 4, False, 0), c)
        record['duplicate'] = int(target.value)
        require(process._handle is original_handle_object and process.pid == original_pid
            and int(process._handle) == original_handle_value, 'Original Popen identity unchanged after query duplication')
        _job_sample(record)
        return record['duplicate']

    def attach_and_resume(self, process):
        record = _job(self)
        require(record['process'] is process and not record['attached'], 'Same original duplicated suspended worker')
        require(process._handle is record['process_handle_object'] and process.pid == record['process_pid']
            and int(process._handle) == record['process_handle'], 'Unchanged original Popen and Handle objects')
        _job_sample(record)
        record['native'].attach_and_resume(process); record['attached'] = True
        _job_sample(record)

    def members(self): return _job(self)['native'].members()

    def hard_stop(self): return _job(self)['native'].hard_stop()

    def close(self):
        record = _job(self)
        original = int(record['native'].handle)
        observed = record['native'].close()
        _validate_owned_close_fact(observed, original)
        record['closed'] = True
        return dict(schema='development_sampling_native_job_close_v4', original_handle=original,
            close_handle_checked=True, closed=True, owned_factory_close=copy.deepcopy(observed),
            physical_resource_release_certified=False)


def _job(value):
    require(type(value) is NativeJob and value in _jobs and not _jobs[value]['closed'],
        'Exact registered live original Job custody')
    return _jobs[value]


def _real_popen(process):
    require(type(process) is subprocess.Popen and process.pid > 0
        and hasattr(process, '_handle') and process.poll() is None, 'Real original active Windows Popen')


def _job_sample(record):
    sample = record['clock'].sample()
    tick = _qpc().require_domain(record['descriptor'], sample)
    require(record['last_tick'] <= tick < record['descriptor']['owner_deadline_tick'],
        'Original native producer Job budget cannot expire or regress')
    record['last_tick'] = tick


def create_native_job(descriptor, *, check):
    """One concrete original Job; retain every allocated unreturned instance.

    check is the caller's original initialization/owner guard. The frozen owned
    factory uses that same guard before and after its unchanged initializer.
    Cleanup recovery below is private identity access, not an execution token.
    """
    require(callable(check), 'Explicit original caller budget guard required')
    check()  # The caller's original 240/900 gate precedes clock/DLL/Job work.
    descriptor = copy.deepcopy(_qpc().validate_descriptor(descriptor))
    require(descriptor['wall_seconds'] == 900 and descriptor['owner_pid'] == os.getpid(),
        'Original current producer with full owner budget')
    require(descriptor['owner_nonce'] not in _owner_nonces, 'Fresh native owner nonce; no reissue or retry')
    _owner_nonces.add(descriptor['owner_nonce'])
    clock = _qpc().clock_module().NativeQPC()
    first = clock.sample()
    require(_qpc().require_domain(descriptor, first) < descriptor['owner_deadline_tick'],
        'Original full owner lifetime before native Job creation')
    api = _windows()
    from assets import development_sampling_owned_job_construction_v1 as owned_job
    native = None
    try:
        native = owned_job.create_owned_job(check=check)
        token = NativeJob(_factory)
        _jobs[token] = dict(native=native, api=api, descriptor=descriptor,
            name='DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'], process=None,
            process_handle=None, process_handle_object=None, duplicate=None, attached=False, closed=False, parent_issued=False,
            clock=clock, last_tick=first['tick'])
        return token
    except BaseException as error:
        # The object is retained even if failure occurs after owned construction
        # returned but before the native wrapper can be returned to its caller.
        receipt = None
        if native is None:
            try: receipt = owned_job.construction_failure_receipt(error)
            except ValueError: pass  # Before-allocation guard/import failure.
        _failed_native_jobs[id(error)] = dict(error=error, native=native, api=api,
            descriptor=descriptor, owned_failure_receipt=receipt, consumed=False)
        raise


def native_job_construction_failed(error):
    """Pure identity predicate; no error attribute or receipt grants custody."""
    saved = _failed_native_jobs.get(id(error))
    return saved is not None and saved['error'] is error


def _failed_native_job(error):
    require(isinstance(error, BaseException) and native_job_construction_failed(error),
        'Original private native constructor exception identity required')
    return _failed_native_jobs[id(error)]


def native_job_construction_failure_receipt(error):
    saved = _failed_native_job(error)
    return dict(schema='development_sampling_native_job_construction_failure_v4',
        owned_factory_failure_receipt=copy.deepcopy(saved['owned_failure_receipt']),
        owned_instance_returned_to_native_wrapper=saved['native'] is not None,
        recovery_consumed=saved['consumed'], cleanup_only=True,
        physical_resource_release_certified=False, native_authority_issued=False,
        automatic_retries=0, original_owner_extended=False)


class FailedNativeJobCleanup:
    """Private original allocation cleanup only; never a NativeJob token."""
    def __init__(self, key=None):
        require(key is _factory, 'Private failed-construction cleanup factory only')

    @property
    def handle(self): return _cleanup_job(self)['native'].handle

    def members(self): return _cleanup_job(self)['native'].members()

    def hard_stop(self): return _cleanup_job(self)['native'].hard_stop()

    def close(self):
        record = _cleanup_job(self)
        original = int(record['native'].handle)
        value = record['native'].close()
        _validate_owned_close_fact(value, original)
        record['closed'] = True
        return dict(schema='development_sampling_failed_native_job_cleanup_close_v4',
            closed=True, close_handle_checked=True, cleanup_only=True,
            owned_factory_close=copy.deepcopy(value), physical_resource_release_certified=False)

    def __reduce_ex__(self, protocol):
        raise NativeCustodyError('Failed-construction cleanup custody cannot be copied or serialized')


def _cleanup_job(value):
    require(type(value) is FailedNativeJobCleanup and value in _cleanup_jobs
        and not _cleanup_jobs[value]['closed'], 'Exact live original cleanup-only allocation')
    return _cleanup_jobs[value]


def _validate_owned_close_fact(value, original):
    require(type(value) is dict and value['closed'] is True and value['attempted'] is True
        and value['status'] == 'RETURNED' and type(value['return_value']) is int
        and value['return_value'] != 0 and type(value['original_handle']) is int
        and value['original_handle'] == original and type(value['last_error']) is int
        and value['last_error'] >= 0, 'Observed original CloseHandle success and typed return required')
    # This maps observed API success for the old cleanup validator, never a
    # metadata declaration into a physical release certificate.
    return True


def recover_failed_native_job(error):
    """One original-error consumer; no clock call or new cleanup horizon.

    The caller still uses its same original two-second physical cleanup body.
    No-created-handle or already-closed construction returns None, not release.
    """
    saved = _failed_native_job(error)
    require(not saved['consumed'], 'Native failed-construction cleanup recovery once; no retry')
    saved['consumed'] = True
    native = saved['native']
    if native is None:
        if saved['owned_failure_receipt'] is None:
            return None
        from assets import development_sampling_owned_job_construction_v1 as owned_job
        native = owned_job.recover_failed_job(error)
    if native is None:
        return None
    token = FailedNativeJobCleanup(_factory)
    _cleanup_jobs[token] = dict(native=native, api=saved['api'], closed=False)
    return token


def cleanup_member_ids(job):
    """Complete original raw Job IDs, including for private cleanup-only jobs.

    This never uses the RSS/live-process filtering of the original members().
    Physical cleanup is independent of normal admission and grants no budget.
    """
    record = _cleanup_job(job) if type(job) is FailedNativeJobCleanup else _job(job)
    return _member_ids(record['api'], int(record['native'].handle))


def original_worker_close_binding(job, original_popen):
    """Pure registered original-object access; receipt metadata is not authority."""
    record = _job(job)
    require(type(original_popen) is subprocess.Popen and record['process'] is original_popen
        and original_popen._handle is record['process_handle_object']
        and int(original_popen._handle) == record['process_handle']
        and original_popen.pid == record['process_pid'], 'Same original held Popen/Handle objects before physical close')
    return dict(schema='development_sampling_original_worker_close_binding_v3',
        pid=record['process_pid'], native_create_time_100ns=record['process_birth'],
        popen_object_id=id(original_popen), handle_object_id=id(record['process_handle_object']),
        handle_value=record['process_handle'])


class NativeCpuCustody:
    __slots__ = ('__weakref__',)
    def __init__(self, key=None):
        require(key is _factory, 'Concrete native issuer only; JSON cannot construct custody')


def _token(value, *, allow_consumed=False):
    require(type(value) is NativeCpuCustody and value in _tokens, 'Exact local registered native custody token')
    record = _tokens[value]
    require(record['valid'] and not record['closed'] and (allow_consumed or not record['consumed']),
        'Live original single-use native CPU custody')
    return record


def _sample(record):
    sample = record['clock'].sample()
    tick = _qpc().require_domain(record['context']['descriptor'], sample)
    require(tick >= record['last_tick'] and tick < record['context']['descriptor']['owner_deadline_tick'],
        'Native QPC cannot regress, renew or exceed original owner deadline')
    record['last_tick'] = tick
    return sample


def _plain(path):
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain original file and ancestors')
    info = path.lstat(); require(stat.S_ISREG(info.st_mode), 'Regular original source file')
    return info


def _file_identity(info):
    return dict(dev=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def capture_source_files(bindings, *, check, root=ROOT):
    """Explicit bounded source reader. A check observes budgets, never authority."""
    bindings = validate_sources(bindings)
    require(callable(check) and Path(root).is_absolute(), 'Explicit budget observer and absolute source root')
    result = []
    for binding in bindings:
        check(); path = Path(root) / binding['path']; before = _plain(path)
        require(before.st_size == binding['bytes'], 'Original source exact bounded bytes')
        digest = hashlib.sha256(); read = 0
        with path.open('rb') as stream:
            require(_file_identity(os.fstat(stream.fileno())) == _file_identity(before), 'Opened original source inode')
            while True:
                check(); chunk = stream.read(CHUNK_BYTES); check()
                if not chunk: break
                read += len(chunk); require(read <= binding['bytes'], 'Source grew beyond exact declared bytes')
                digest.update(chunk)
            require(_file_identity(os.fstat(stream.fileno())) == _file_identity(before), 'Stable opened source identity')
        require(_file_identity(_plain(path)) == _file_identity(before) and read == binding['bytes']
            and digest.hexdigest() == binding['sha256'], 'Original stable source digest')
        result.append(dict(binding=copy.deepcopy(binding), identity=_file_identity(before)))
        check()
    return result


def _observe_process(psutil, api, pid, *, handle=None):
    process = psutil.Process(pid)
    owned = handle is None
    if owned:
        c, w, k = api; handle = _checked(k.OpenProcess(0x1000, False, pid), c)
    primary = None
    try:
        native_birth = _native_birth(api, int(handle), pid)
        result = dict(pid=pid, create_time=float(process.create_time()), executable=process.exe(),
            parent_pid=process.ppid(), native_create_time_100ns=native_birth)
        _validate_identity(result)
        return result, process.cmdline(), int(process.memory_info().rss)
    except BaseException as error:
        primary = error
        raise
    finally:
        if owned:
            c, w, k = api
            try:
                _checked(k.CloseHandle(w.HANDLE(handle)), c)
            except BaseException as close_error:
                if primary is None:
                    raise
                primary.native_observer_close_failure = dict(
                    schema='development_sampling_native_observer_close_failure_v3',
                    observer_pid=pid, original_handle=int(handle), close_handle_checked=False,
                    close_failure_type=type(close_error).__name__,
                    primary_failure_type=type(primary).__name__)


def _live_check(record, *, original=False):
    if original: original_worker_close_binding(record['job'], record['process'])
    _sample(record)
    context, api = record['context'], record['api']
    psutil = record['psutil']
    owner, _, _ = _observe_process(psutil, api, context['owner']['pid'])
    worker, argv, rss = _observe_process(psutil, api, context['worker']['pid'], handle=record['process_handle'])
    require(owner == context['owner'] and worker == context['worker'] and argv == context['command'],
        'Independently observed original owner/worker birth/image/argv')
    _in_job(api, record['process_handle'], record['job_handle'])
    require(_member_ids(api, record['job_handle']) == [context['worker']['pid']], 'Exact original Job member list')
    require(rss <= CAPS['host_rss_bytes'], 'Observed original single-worker Job RSS cap')
    record['peak_rss_bytes'] = max(record['peak_rss_bytes'], rss)
    if original:
        original_worker_close_binding(record['job'], record['process'])
        require(_job(record['job'])['native'].handle == record['job_handle'], 'Original producer Job handle unchanged')
    return _sample(record)


def _base_context(descriptor, command, sources, profile, runtime_snapshot, owner, worker, duplicate):
    return dict(descriptor=copy.deepcopy(descriptor), owner=owner, worker=worker,
        caps=copy.deepcopy(CAPS), job_name='DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'],
        command=copy.deepcopy(command), source_bindings=validate_sources(sources), source_snapshot=[],
        runtime_profile=copy.deepcopy(profile), runtime_snapshot=copy.deepcopy(runtime_snapshot),
        material_profile=copy.deepcopy(MATERIAL_PROFILE_METADATA), material_profile_sha256=MATERIAL_PROFILE_SHA256,
        namespace=NAMESPACE, duplicate_job_handle=duplicate)


def issue_parent_custody(job, original_popen, descriptor, *, command, source_manifest,
        runtime_profile, runtime_snapshot):
    """Only this concrete producer mints parent custody from original native objects."""
    original = _job(job); _real_popen(original_popen)
    original_worker_close_binding(job, original_popen)
    require(original['process'] is original_popen and original['attached']
        and descriptor == original['descriptor'] and descriptor['owner_pid'] == os.getpid()
        and list(original_popen.args) == command, 'Same original Job/Popen/argv/owner descriptor')
    require(not original['parent_issued'], 'Single original parent issuance; failed issuance cannot retry')
    original['parent_issued'] = True
    clock = _qpc().clock_module().NativeQPC()
    first = clock.sample()
    require(_qpc().require_domain(descriptor, first) < descriptor['owner_deadline_tick'],
        'Original owner deadline before runtime reads')
    runtime = _runtime(); profile = runtime.validate_profile(runtime_profile)
    require(runtime_snapshot['profile'] == profile and runtime.recheck_runtime(runtime_snapshot),
        'Original eight-file runtime custody current')
    psutil, _ = runtime.load_psutil(profile, runtime_snapshot)
    api = original['api']; process_handle = original['process_handle']
    owner, _, _ = _observe_process(psutil, api, os.getpid())
    worker, argv, _ = _observe_process(psutil, api, original_popen.pid, handle=process_handle)
    require(owner['create_time'] == descriptor['owner_create_time'] and argv == command,
        'Independent current original birth and exact argv')
    require(worker['pid'] == original['process_pid']
        and worker['native_create_time_100ns'] == original['process_birth'],
        'Same native original Popen birth captured before duplicate and resume')
    context = _base_context(descriptor, command, source_manifest, profile, runtime_snapshot,
        owner, worker, original['duplicate'])
    record = dict(role='PARENT', context=context, api=api, psutil=psutil,
        process=original_popen, process_handle=process_handle, job=job,
        job_handle=int(original['native'].handle), clock=clock,
        last_tick=first['tick'], peak_rss_bytes=0,
        valid=True, consumed=False, closed=False)
    _live_check(record, original=True)
    context['source_snapshot'] = capture_source_files(context['source_bindings'],
        check=lambda: _live_check(record, original=True))
    _validate_context(context); _live_check(record, original=True)
    token = NativeCpuCustody(_factory); _tokens[token] = record
    return token


def worker_envelope(parent_token):
    record = _token(parent_token, allow_consumed=True)
    require(record['role'] == 'PARENT', 'Only registered original parent produces candidate envelope')
    value = dict(copy.deepcopy(record['context']), schema=ENVELOPE_SCHEMA, cpu_only=True,
        actual_authority=False, gpu_capability_issued=False, model_authority=False, reference_authority=False)
    return validate_envelope(value)


def issue_worker_custody(envelope):
    """Independently observe the original query-only duplicated native Job handle."""
    envelope = validate_envelope(envelope)
    require(envelope['worker']['pid'] == os.getpid(), 'This exact original isolated worker')
    entry_key = (envelope['descriptor']['owner_nonce'], os.getpid(), envelope['duplicate_job_handle'])
    require(entry_key not in _worker_entries, 'One original worker issuance; no retry after failure')
    _worker_entries.add(entry_key)
    api = _windows(); c, w, k = api
    handle = int(k.GetCurrentProcess())
    context = {key: copy.deepcopy(envelope[key]) for key in CONTEXT_KEYS}
    job_handle = context['duplicate_job_handle']
    verified_job_handle = False
    try:
        # Query the actual handle's Job type and QUERY rights before dependent
        # clock/runtime/source work. Even a later membership/birth failure must
        # close this legitimately held Job handle with checked native evidence.
        _member_ids(api, job_handle); verified_job_handle = True
        _in_job(api, handle, job_handle)
        clock = _qpc().clock_module().NativeQPC()
        first = clock.sample()
        require(_qpc().require_domain(envelope['descriptor'], first) < envelope['descriptor']['owner_deadline_tick'],
            'Original owner deadline before worker runtime reads')
        runtime = _runtime(); runtime.validate_isolated_worker(envelope['runtime_profile'])
        require(runtime.recheck_runtime(envelope['runtime_snapshot']), 'Original worker runtime unchanged')
        psutil, _ = runtime.load_psutil(envelope['runtime_profile'], envelope['runtime_snapshot'])
        record = dict(role='WORKER', context=context, api=api, psutil=psutil,
            process_handle=handle, job_handle=job_handle,
            clock=clock, last_tick=first['tick'],
            peak_rss_bytes=0, valid=True, consumed=False, closed=False)
        _live_check(record)
        snapshot = capture_source_files(context['source_bindings'], check=lambda: _live_check(record))
        require(snapshot == context['source_snapshot'], 'Independent same original source inode snapshot')
        _live_check(record)
    except BaseException as error:
        if verified_job_handle:
            cleanup = dict(schema='development_sampling_native_cpu_custody_close_v3',
                role='WORKER', closed=False, duplicate_handle_closed=False,
                close_handle_checked=False, duplicate_job_handle=job_handle)
            try:
                _checked(k.CloseHandle(w.HANDLE(job_handle)), c)
                cleanup.update(closed=True, duplicate_handle_closed=True, close_handle_checked=True)
            except BaseException as close_error:
                cleanup['close_failure_type'] = type(close_error).__name__
            error.native_duplicate_close_receipt = cleanup
        raise
    token = NativeCpuCustody(_factory); _tokens[token] = record
    return token


def consume_cpu_custody(token):
    """Spend once before checks; failed checks permanently invalidate custody."""
    record = _token(token); record['consumed'] = True
    try:
        original = record['role'] == 'PARENT'
        _live_check(record, original=original)
        require(_runtime().recheck_runtime(record['context']['runtime_snapshot']), 'Same original runtime at entry')
        snapshot = capture_source_files(record['context']['source_bindings'],
            check=lambda: _live_check(record, original=original))
        require(snapshot == record['context']['source_snapshot'], 'Same original source inode custody at entry')
        sample = _live_check(record, original=original)
        value = dict(copy.deepcopy(record['context']), schema=RECEIPT_SCHEMA, role=record['role'],
            cpu_only=True, native_observation_verified=True, cpu_entry_consumed=True,
            native_clock_sample=copy.deepcopy(sample), native_clock_receipt=_clock_receipt(record['clock'], sample),
            material_files_current_verified=False, actual_authority=False, gpu_capability_issued=False,
            model_authority=False, reference_authority=False, model_calls=0, arrays_decoded=False,
            job_handle_access='ORIGINAL_PARENT' if original else 'QUERY_ONLY_WORKER')
        return validate_receipt(value)
    except BaseException:
        record['valid'] = False
        raise


def close_cpu_custody(token):
    # Failed or consumed original tokens still own their query-handle cleanup.
    require(type(token) is NativeCpuCustody and token in _tokens, 'Registered native custody cleanup only')
    record = _tokens[token]; require(not record['closed'], 'Native custody closed once')
    result = dict(schema='development_sampling_native_cpu_custody_close_v3',
        role=record['role'], closed=True, duplicate_handle_closed=False, close_handle_checked=False)
    if record['role'] == 'WORKER':
        c, w, k = record['api']
        _checked(k.CloseHandle(w.HANDLE(record['job_handle'])), c)
        result.update(duplicate_handle_closed=True, close_handle_checked=True,
            duplicate_job_handle=record['job_handle'])
    record['closed'] = True; record['valid'] = False
    return result


def describe():
    return dict(schema='development_sampling_native_cpu_custody_description_v3',
        cpu_only=True, native_execution_started=False, capability_issued=False,
        actual_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, material_files_current_verified=False,
        resource_caps=copy.deepcopy(CAPS), parent_seal_reservation_bytes=SEAL_RESERVE_BYTES,
        namespace=NAMESPACE, single_use=True, original_job_duplicate_access=4,
        source_closure_scope='DECLARED_CPU_ENTRY_ONLY', research_quality='NOT_EVALUATED')


if __name__ == '__main__':
    print(canonical(describe()))
