"""E198 original native Job observation and owned STOP metadata only.

The two process-local registries are populated only by direct native checks.
An envelope or receipt is transport metadata, never a registered session.
Import and describe perform no file, clock, process or framework operations.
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
import weakref

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e198_native_owned_stop_20261011'
WORKER_PATH = 'assets/development_sampling_live_native_stop_worker_v1.py'
PARENT_PATH = 'assets/development_sampling_live_native_stop_parent_v1.py'
ACK_NAME = 'parent_entry_consumed.json'
STOP_NAME = 'STOP.json'
ENVELOPE_SCHEMA = 'development_sampling_live_native_envelope_v4'
ENTRY_SCHEMA = 'development_sampling_live_native_entry_v4'
RECEIPT_SCHEMA = 'development_sampling_live_native_session_receipt_v4'
STOP_SCHEMA = 'development_sampling_live_native_stop_v4'
READY_SCHEMA = 'development_sampling_live_native_stop_ready_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
MAX_FILES = 128
MAX_FILE_BYTES = 1 << 20
MAX_SOURCE_BYTES = 32 << 20
MAX_METADATA_BYTES = 1 << 20
SOURCE_PATHS = tuple(sorted((
    'assets/development_sampling_live_native_session_v4.py', WORKER_PATH, PARENT_PATH,
    'assets/development_sampling_live_native_stop_bootstrap_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_live_monitor_v7.py',
    'assets/development_sampling_live_journal_v4.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_native_reference_support_v2.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'utils/rollout_process_supervisor.py')))
CONTEXT_KEYS = ('descriptor', 'owner', 'worker', 'caps', 'job_name', 'command',
    'source_bindings', 'source_snapshot', 'runtime_profile', 'runtime_snapshot',
    'namespace', 'duplicate_job_handle')
RIGHTS = dict(native_resource_observation_only=True, actual_authority=False,
    gpu_capability_issued=False, model_authority=False, reference_authority=False,
    model_execution_authorized=False, material_files_current_verified=False,
    model_calls=0, arrays_decoded=False)
ENTRY_KEYS = set(CONTEXT_KEYS) | set(RIGHTS) | {
    'schema', 'role', 'consumed', 'native_clock_sample', 'native_clock_receipt'}
_factory = object()
_sessions = weakref.WeakKeyDictionary()
_observers = weakref.WeakKeyDictionary()
_parent_entries = set()
_worker_entries = set()


class LiveNativeSessionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise LiveNativeSessionError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def strict_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_METADATA_BYTES, 'Bounded metadata bytes')
    def pairs(items):
        value = {}
        for key, child in items:
            require(key not in value, 'Duplicate metadata key')
            value[key] = child
        return value
    def constant(value):
        raise LiveNativeSessionError('Nonfinite metadata')
    def floating(value):
        number = float(value)
        require(math.isfinite(number), 'Finite metadata float')
        return number
    try:
        return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
                          parse_constant=constant, parse_float=floating)
    except (UnicodeError, ValueError, TypeError) as error:
        raise LiveNativeSessionError('Strict finite UTF8 metadata required') from error


def validate_owned_stop_metadata(value, *, owner_nonce, owner_pid,
                                 owner_native_create_time_100ns):
    """Pure metadata validation; examples never register native authority."""
    require(type(owner_nonce) is str and re.fullmatch('[0-9a-f]{32}', owner_nonce) is not None
        and type(owner_pid) is int and owner_pid > 0
        and type(owner_native_create_time_100ns) is int and owner_native_create_time_100ns > 0,
        'Exact original owner metadata required')
    require(type(value) is dict and set(value) == {'schema', 'owner_nonce', 'owner_pid',
        'owner_native_create_time_100ns', 'stop'}
        and type(value['schema']) is str and value['schema'] == STOP_SCHEMA
        and type(value['owner_nonce']) is str and value['owner_nonce'] == owner_nonce
        and type(value['owner_pid']) is int and value['owner_pid'] == owner_pid
        and type(value['owner_native_create_time_100ns']) is int
        and value['owner_native_create_time_100ns'] == owner_native_create_time_100ns
        and value['stop'] is True, 'Typed STOP matches the original native owner')
    return copy.deepcopy(value)


def _native():
    from assets import development_sampling_native_custody_v3 as module
    return module


def _qpc():
    from assets import development_sampling_qpc_contract_v1 as module
    return module


def _runtime():
    from assets import development_sampling_cpu_runtime_v1 as module
    return module


def _integer(value, minimum=0):
    require(type(value) is int and minimum <= value <= (1 << 63) - 1, 'Bounded exact integer')


def _relative(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
        and '\x00' not in value and not value.startswith('/')
        and all(part not in ('', '.', '..') for part in value.split('/')), 'Plain relative path')


def validate_sources(rows):
    """Pure bounded binding validation; source bytes are read only on issuance."""
    require(type(rows) is list and len(SOURCE_PATHS) <= len(rows) <= MAX_FILES, 'Complete bounded source closure')
    for row in rows:
        require(type(row) is dict and set(row) == {'path', 'bytes', 'sha256'}, 'Closed source binding')
        _relative(row['path']); _integer(row['bytes'])
        require(row['bytes'] <= MAX_FILE_BYTES and type(row['sha256']) is str
            and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None, 'Bounded source bytes and SHA256')
    paths = [row['path'] for row in rows]
    require(paths == sorted(set(paths)) and set(SOURCE_PATHS).issubset(paths)
        and sum(row['bytes'] for row in rows) <= MAX_SOURCE_BYTES, 'Sorted complete source closure within cap')
    by_path = {row['path']: row for row in rows}
    native = _native()
    require(all(by_path[binding['path']] == binding for binding in
        (native.HELPER_BINDING, native.CLOSE_BINDING, _qpc().CLOCK_BINDING)), 'Original frozen native helper, close and clock bindings')
    return copy.deepcopy(rows)


def _validate_snapshot(rows, bindings):
    require(type(rows) is list and len(rows) == len(bindings), 'Complete source snapshot')
    for row, binding in zip(rows, bindings):
        require(type(row) is dict and set(row) == {'binding', 'identity'}
            and row['binding'] == binding, 'Original ordered source binding')
        info = row['identity']
        require(type(info) is dict and set(info) == {'dev', 'inode', 'size', 'mtime_ns', 'ctime_ns'}, 'Closed source identity')
        for value in info.values(): _integer(value)
        require(info['inode'] > 0 and info['size'] == binding['bytes'], 'Original positive inode and size')


def _identity(info):
    return dict(dev=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path):
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'No source or metadata reparse ancestry')
    require(stat.S_ISREG(info.st_mode) and info.st_ino > 0, 'Regular original file')
    return info


def _read(path, *, maximum, expected=None, binding=None, record=None):
    if record is not None: _live_check(record, files=False)
    before = _identity(_plain(path))
    require(0 <= before['size'] <= maximum, 'Bounded regular file')
    if expected is not None: require(before == expected, 'Same original file identity')
    if binding is not None: require(before['size'] == binding['bytes'], 'Exact bound file size')
    raw = bytearray()
    with path.open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == before, 'Opened original inode')
        while len(raw) < before['size']:
            if record is not None: _live_check(record, files=False)
            requested = min(65536, before['size'] - len(raw))
            block = stream.read(requested)
            require(type(block) is bytes and 0 < len(block) <= requested, 'Bounded original stream')
            raw.extend(block)
            if record is not None: _live_check(record, files=False)
        require(_identity(os.fstat(stream.fileno())) == before, 'Stable opened identity')
    raw = bytes(raw)
    require(_identity(_plain(path)) == before and len(raw) == before['size'], 'Stable final file identity')
    digest = hashlib.sha256(raw).hexdigest()
    if binding is not None: require(digest == binding['sha256'], 'Original raw SHA256')
    if record is not None: _live_check(record, files=False)
    return raw, before, digest


def _validate_context(value):
    require(type(value) is dict and set(value) == set(CONTEXT_KEYS), 'Closed native observation context')
    require(value['namespace'] == NAMESPACE and type(value['namespace']) is str,
            'Fixed E198 native resource namespace')
    require(type(value['caps']) is dict and set(value['caps']) == set(CAPS)
        and all(type(value['caps'][key]) is int and value['caps'][key] == CAPS[key] for key in CAPS), 'Immutable original caps')
    bindings = validate_sources(value['source_bindings']); _validate_snapshot(value['source_snapshot'], bindings)
    descriptor = _qpc().validate_descriptor(value['descriptor'])
    require(descriptor['wall_seconds'] == 900, 'Original full owner deadline')
    native = _native(); native._validate_identity(value['owner']); native._validate_identity(value['worker'])
    require(descriptor['owner_pid'] == value['owner']['pid']
        and descriptor['owner_create_time'] == value['owner']['create_time']
        and value['worker']['parent_pid'] == value['owner']['pid']
        and value['worker']['pid'] != value['owner']['pid'], 'Original direct parent and worker birth join')
    require(value['job_name'] == 'DUPLICATED_ORIGINAL_JOB_' + descriptor['owner_nonce'], 'Original Job provenance label')
    _integer(value['duplicate_job_handle'], 1)
    runtime = _runtime(); profile = runtime.validate_profile(value['runtime_profile'])
    runtime._validate_snapshot(value['runtime_snapshot'], ROOT)
    require(value['runtime_snapshot']['profile'] == profile, 'Original eight-file runtime profile')
    require(value['command'] == [profile['base_executable'], '-I', '-S', '-B',
            str(ROOT / WORKER_PATH), '--native-resource-worker']
        and all(os.path.normcase(value[role]['executable']) == os.path.normcase(profile['base_executable'])
                for role in ('owner', 'worker')), 'Exact direct isolated parent and worker images')


def _parent_command(profile):
    return [profile['base_executable'], '-I', '-S', '-B', str(ROOT / PARENT_PATH), '--native-resource-parent']


def _isolated_environment(profile):
    # CPU runtime identity and a closed environment are observation setup only.
    # They never constitute CUDA, model, material or reference admission.
    _runtime().validate_isolated_worker(profile)
    require(os.environ.get('E198_NATIVE_RESOURCE_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed isolated resource-only process environment')


def _rights(value):
    require(all(type(value.get(key)) is type(right) and value.get(key) == right
                for key, right in RIGHTS.items()), 'Resource-only metadata has no model, reference or GPU rights')


def _validate_ack_snapshot(value):
    require(type(value) is dict and set(value) == {'binding', 'identity'}, 'Closed original parent ACK binding')
    binding = value['binding']
    require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}
        and type(binding['path']) is str and binding['path'] == NAMESPACE + '/' + ACK_NAME
        and type(binding['bytes']) is int and 0 < binding['bytes'] <= MAX_METADATA_BYTES
        and type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']) is not None,
        'One fixed bounded original parent ACK file')
    _validate_snapshot([value], [binding])


def validate_envelope(value):
    """Pure candidate inspection. It never probes native state or registers authority."""
    require(type(value) is dict and set(value) == set(CONTEXT_KEYS) | set(RIGHTS) | {'schema', 'parent_entry_ack'}
        and value['schema'] == ENVELOPE_SCHEMA, 'Closed candidate native resource envelope')
    _rights(value); _validate_ack_snapshot(value['parent_entry_ack'])
    _validate_context({key: value[key] for key in CONTEXT_KEYS})
    return copy.deepcopy(value)


def validate_entry_receipt(value):
    """Pure receipt validation; the file is not a substitute for native observation."""
    require(type(value) is dict and set(value) == ENTRY_KEYS and value['schema'] == ENTRY_SCHEMA,
            'Closed native entry receipt')
    _rights(value); _validate_context({key: value[key] for key in CONTEXT_KEYS})
    require(type(value['role']) is str and value['role'] in ('PARENT', 'WORKER')
        and value['consumed'] is True, 'Original one-time entry receipt')
    tick = _qpc().require_domain(value['descriptor'], value['native_clock_sample'])
    require(tick < value['descriptor']['owner_deadline_tick'], 'Receipt within original owner lifetime')
    _native()._validate_clock_receipt(value['native_clock_receipt'], value['native_clock_sample'])
    return copy.deepcopy(value)


class LiveNativeSession:
    __slots__ = ('__weakref__',)
    def __new__(cls, key=None):
        require(cls is LiveNativeSession and key is _factory, 'Concrete native session issuer only')
        return super().__new__(cls)


class NativeResourceObserver:
    __slots__ = ('__weakref__',)
    def __new__(cls, key=None):
        require(cls is NativeResourceObserver and key is _factory, 'Canonical native reader facade only')
        return super().__new__(cls)
    @property
    def root(self): return ROOT
    @property
    def journal_directory(self): return ROOT / NAMESPACE / 'worker_journal'
    @property
    def descriptor(self): return copy.deepcopy(_observer(self)['context']['descriptor'])
    @property
    def caps(self): return copy.deepcopy(CAPS)
    def sample(self): return copy.deepcopy(_observe(self))
    def host_rss(self):
        record = _observer(self); _observe(self)
        return record['last_rss_bytes']
    def stop_requested(self):
        record = _observer(self); _observe(self)
        if record['stop_observed']: return True
        try:
            before_sample = copy.deepcopy(record['last_sample'])
            path = ROOT / NAMESPACE / STOP_NAME
            try:
                path.lstat()
            except FileNotFoundError:
                return False
            raw, identity, digest = _read(path, maximum=MAX_METADATA_BYTES, record=record)
            value = strict_json(raw); context = record['context']
            validated = validate_owned_stop_metadata(value,
                owner_nonce=context['descriptor']['owner_nonce'], owner_pid=context['owner']['pid'],
                owner_native_create_time_100ns=context['owner']['native_create_time_100ns'])
            record['stop_observation'] = dict(role=record['role'], path=NAMESPACE + '/' + STOP_NAME,
                binding=dict(path=NAMESPACE + '/' + STOP_NAME, bytes=len(raw), sha256=digest),
                identity=identity, validated_metadata=validated, before_sample=before_sample,
                observed_sample=copy.deepcopy(record['last_sample']))
            record['stop_observed'] = True
            return True
        except BaseException as error:
            _failure(record, error); raise


def _session(token, *, usable=True):
    require(type(token) is LiveNativeSession and token in _sessions, 'Exact local registered live native session')
    record = _sessions[token]
    require(record['pid'] == os.getpid(), 'Original issuing process registry')
    if usable: require(record['valid'] and not record['closed'], 'Original session remains active')
    return record


def _observer(value):
    require(type(value) is NativeResourceObserver and value in _observers, 'Exact canonical resource observer')
    record = _session(_observers[value])
    require(record['consumed'] and record['observer'] is value, 'Same already consumed native session')
    return record


def _failure(record, error):
    record['valid'] = False
    if record['failure'] is None:
        record['failure'] = dict(type=type(error).__name__, message=str(error))


def _sample(record):
    sample = record['clock'].sample()
    tick = _qpc().require_domain(record['context']['descriptor'], sample)
    require(record['last_tick'] <= tick < record['context']['descriptor']['owner_deadline_tick'],
            'Original QPC cannot regress, renew or expire')
    record['last_tick'] = tick
    record['last_sample'] = copy.deepcopy(sample)
    record['last_clock_receipt'] = _native()._clock_receipt(record['clock'], sample)
    record['samples'] += 1
    return sample


def _query_flags(record):
    record['query_handle_flags'] = _query_handle_flags(record['api'], record['job_handle'])


def _query_handle_flags(api, handle):
    c, w, k = api; flags = w.DWORD()
    _native()._checked(k.GetHandleInformation(w.HANDLE(handle), c.byref(flags)), c)
    require(not flags.value & 1, 'Original query Job duplicate is non-inheritable')
    return int(flags.value)


def _file_identities(record):
    context = record['context']
    for row in context['source_snapshot']:
        require(_identity(_plain(ROOT / row['binding']['path'])) == row['identity'], 'Source remains the original inode')
    for row in context['runtime_snapshot']['files']:
        path = Path(row['path'])
        if not path.is_absolute(): path = ROOT / path
        info = _plain(path)
        require((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) ==
            (row['device'], row['inode'], row['size'], row['mtime_ns']), 'Runtime remains the original eight inodes')


def _live_check(record, *, files=True):
    require(record['valid'] and not record['closed'] and record['pid'] == os.getpid(), 'Active original native resource observation')
    native = _native(); context = record['context']
    original = record['role'] == 'PARENT'
    if original:
        native.original_worker_close_binding(record['job'], record['process'])
        require(native._job(record['job'])['native'].handle == record['job_handle'], 'Original parent Job handle unchanged')
    else: _query_flags(record)
    _sample(record)
    owner, owner_argv, _ = native._observe_process(record['psutil'], record['api'], context['owner']['pid'])
    worker, argv, rss = native._observe_process(record['psutil'], record['api'],
        context['worker']['pid'], handle=record['process_handle'])
    require(owner == context['owner'] and owner_argv == _parent_command(context['runtime_profile'])
        and worker == context['worker'] and argv == context['command'],
            'Current original parent/worker native birth, image, and direct argv')
    native._in_job(record['api'], record['process_handle'], record['job_handle'])
    members = native._member_ids(record['api'], record['job_handle'])
    require(members == [context['worker']['pid']], 'Complete original Job tree is the one direct worker')
    require(type(rss) is int and 0 <= rss <= CAPS['host_rss_bytes'], 'Actual Job tree RSS within original cap')
    record['members'] = members; record['last_rss_bytes'] = rss
    record['peak_rss_bytes'] = max(record['peak_rss_bytes'], rss)
    if files: _file_identities(record)
    if original: native.original_worker_close_binding(record['job'], record['process'])
    return _sample(record)


def _observe(observer):
    record = _observer(observer)
    try: return _live_check(record)
    except BaseException as error:
        _failure(record, error); raise


def _recheck_inputs(record):
    context = record['context']
    for row in context['source_snapshot']:
        _read(ROOT / row['binding']['path'], maximum=MAX_FILE_BYTES,
              expected=row['identity'], binding=row['binding'], record=record)
    require(_runtime().recheck_runtime(context['runtime_snapshot']), 'Current complete original runtime raw bindings')
    _live_check(record)


def _record(role, context, api, psutil, clock, first, process_handle, job_handle):
    return dict(role=role, context=context, api=api, psutil=psutil, clock=clock,
        last_tick=first['tick'], last_sample=copy.deepcopy(first), last_clock_receipt=None,
        process_handle=process_handle, job_handle=job_handle, pid=os.getpid(),
        valid=True, consumed=False, closed=False, close_attempted=False, close_receipt=None,
        failure=None, observer=None, entry_receipt=None, ack=None, samples=0,
        envelope_exported=False,
        peak_rss_bytes=0, last_rss_bytes=0, members=[], stop_observed=False,
        stop_observation=None, owned_stop_metadata_attempted=False,
        query_handle_flags=None)


def issue_parent_session(job, original_popen, descriptor, *, command, source_manifest,
        source_snapshot, runtime_profile, runtime_snapshot, namespace):
    """Issue only from the concrete v3 original Job and held original Popen."""
    require(type(job).__name__ == 'NativeJob' and type(job).__module__ ==
        'assets.development_sampling_native_custody_v3', 'Canonical original native Job type')
    require(namespace == NAMESPACE and type(namespace) is str, 'Fixed native observation namespace')
    bindings = validate_sources(source_manifest); _validate_snapshot(source_snapshot, bindings)
    descriptor = copy.deepcopy(_qpc().validate_descriptor(descriptor))
    require(descriptor['wall_seconds'] == 900 and descriptor['owner_pid'] == os.getpid(), 'Original current parent descriptor')
    runtime = _runtime(); profile = runtime.validate_profile(runtime_profile)
    runtime._validate_snapshot(runtime_snapshot, ROOT)
    require(runtime_snapshot['profile'] == profile and type(command) is list
        and command == [profile['base_executable'], '-I', '-S', '-B',
                        str(ROOT / WORKER_PATH), '--native-resource-worker'], 'Exact candidate isolated command and runtime')
    _isolated_environment(profile)
    require(type(original_popen).__name__ == 'Popen' and type(original_popen).__module__ == 'subprocess', 'Original subprocess Popen type')
    native = _native(); original = native._job(job)
    native.original_worker_close_binding(job, original_popen)
    require(original['attached'] and descriptor == original['descriptor']
        and descriptor['wall_seconds'] == 900 and descriptor['owner_pid'] == os.getpid()
        and type(command) is list and list(original_popen.args) == command, 'Same original resumed Job/Popen/owner/argv')
    key = (descriptor['owner_nonce'], original['process_pid'], original['process_birth'])
    require(key not in _parent_entries, 'One original parent issuance; failed issuance cannot retry')
    _parent_entries.add(key)
    native._real_popen(original_popen)
    clock = _qpc().clock_module().NativeQPC(); first = clock.sample()
    require(_qpc().require_domain(descriptor, first) < descriptor['owner_deadline_tick'], 'Original owner deadline before inputs')
    require(type(runtime_snapshot) is dict and runtime_snapshot.get('profile') == profile
        and runtime.recheck_runtime(runtime_snapshot), 'Original full runtime captured before launch')
    psutil, _ = runtime.load_psutil(profile, runtime_snapshot)
    owner, owner_argv, _ = native._observe_process(psutil, original['api'], os.getpid())
    worker, argv, _ = native._observe_process(psutil, original['api'], original_popen.pid,
        handle=original['process_handle'])
    require(owner['create_time'] == descriptor['owner_create_time'] and owner_argv == _parent_command(profile)
        and os.path.normcase(owner['executable']) == os.path.normcase(profile['base_executable']) and argv == command
        and worker['native_create_time_100ns'] == original['process_birth'], 'Original independent parent and worker births')
    context = dict(descriptor=descriptor, owner=owner, worker=worker, caps=copy.deepcopy(CAPS),
        job_name=original['name'], command=copy.deepcopy(command), source_bindings=bindings,
        source_snapshot=copy.deepcopy(source_snapshot), runtime_profile=profile,
        runtime_snapshot=copy.deepcopy(runtime_snapshot), namespace=namespace,
        duplicate_job_handle=original['duplicate'])
    _validate_context(context)
    record = _record('PARENT', context, original['api'], psutil, clock, first,
                     original['process_handle'], int(original['native'].handle))
    record.update(job=job, process=original_popen)
    _recheck_inputs(record)
    token = LiveNativeSession(_factory); _sessions[token] = record
    return token


def worker_envelope(token):
    record = _session(token)
    require(record['role'] == 'PARENT' and record['consumed'] and record['entry_receipt'] is not None
        and not record['envelope_exported'], 'One consumed original parent exports candidate transport')
    record['envelope_exported'] = True
    try:
        record['ack'] = _read_ack(record)
        ack = {key: copy.deepcopy(record['ack'][key]) for key in ('binding', 'identity')}
        return validate_envelope(dict(copy.deepcopy(record['context']), schema=ENVELOPE_SCHEMA,
                                     parent_entry_ack=ack, **RIGHTS))
    except BaseException as error:
        _failure(record, error); raise


def _read_ack(record, *, original=False):
    expected = record['ack']['identity'] if original else None
    raw, identity, digest = _read(ROOT / NAMESPACE / ACK_NAME, maximum=MAX_METADATA_BYTES,
                                 expected=expected, record=record)
    ack = validate_entry_receipt(strict_json(raw))
    require(ack['role'] == 'PARENT' and all(canonical(ack[key]) == canonical(record['context'][key])
        for key in CONTEXT_KEYS), 'Original parent consumption ACK matches this native Job and all inputs')
    if record['role'] == 'PARENT':
        require(ack == record['entry_receipt'], 'ACK is the original registered parent consumption receipt')
    require(ack['native_clock_sample']['tick'] <= record['last_tick'], 'Parent entry precedes current worker check')
    captured = dict(binding=dict(path=NAMESPACE + '/' + ACK_NAME, bytes=len(raw), sha256=digest),
                    identity=identity, receipt=ack)
    if original: require(captured == record['ack'], 'Same saved original parent receipt bytes and inode')
    return captured


def issue_worker_session(envelope):
    """Observe the actual duplicated QUERY handle; candidate metadata cannot mint it."""
    envelope = validate_envelope(envelope)
    require(envelope['worker']['pid'] == os.getpid(), 'This exact isolated direct worker')
    _isolated_environment(envelope['runtime_profile'])
    key = (envelope['descriptor']['owner_nonce'], os.getpid())
    require(key not in _worker_entries, 'One worker issuance; failures cannot retry')
    _worker_entries.add(key)
    native = _native(); api = native._windows(); c, w, k = api
    current = int(k.GetCurrentProcess()); job_handle = envelope['duplicate_job_handle']
    verified = False; record = None
    try:
        require(native._member_ids(api, job_handle) == [os.getpid()],
                'Exactly this original worker in candidate native Job')
        native._in_job(api, current, job_handle)
        verified = True
        _query_handle_flags(api, job_handle)
        clock = _qpc().clock_module().NativeQPC(); first = clock.sample()
        require(_qpc().require_domain(envelope['descriptor'], first) < envelope['descriptor']['owner_deadline_tick'], 'Original worker deadline before inputs')
        runtime = _runtime()
        require(runtime.recheck_runtime(envelope['runtime_snapshot']), 'Current original eight-file worker runtime')
        psutil, _ = runtime.load_psutil(envelope['runtime_profile'], envelope['runtime_snapshot'])
        context = {key: copy.deepcopy(envelope[key]) for key in CONTEXT_KEYS}
        record = _record('WORKER', context, api, psutil, clock, first, current, job_handle)
        _recheck_inputs(record)
        record['ack'] = _read_ack(record)
        require({key: record['ack'][key] for key in ('binding', 'identity')} == envelope['parent_entry_ack'],
                'Same original parent-bound ACK raw digest and inode')
        token = LiveNativeSession(_factory); _sessions[token] = record
        return token
    except BaseException as error:
        if record is not None: _failure(record, error)
        if verified:
            try:
                facts = _close_query(api, job_handle)
                error.native_query_close_receipt = facts
            except BaseException as close_error:
                error.native_query_close_failure = dict(type=type(close_error).__name__, message=str(close_error),
                    original_handle=job_handle, close_attempted=True)
                if hasattr(close_error, 'native_query_close_receipt'):
                    error.native_query_close_receipt = copy.deepcopy(close_error.native_query_close_receipt)
                error.native_query_close_error = close_error
        raise


def consume_session(token):
    """Spend entry once before adaptive checks; failed consumption stays spent."""
    record = _session(token)
    require(not record['consumed'], 'Original native entry is single use')
    record['consumed'] = True
    try:
        _recheck_inputs(record)
        if record['role'] == 'WORKER': _read_ack(record, original=True)
        sample = _live_check(record)
        entry = dict(copy.deepcopy(record['context']), schema=ENTRY_SCHEMA, role=record['role'],
            consumed=True, native_clock_sample=copy.deepcopy(sample),
            native_clock_receipt=copy.deepcopy(record['last_clock_receipt']), **RIGHTS)
        record['entry_receipt'] = validate_entry_receipt(entry)
        observer = NativeResourceObserver(_factory); _observers[observer] = token
        record['observer'] = observer
        return observer
    except BaseException as error:
        _failure(record, error); raise


def require_session(token):
    """Recheck the same consumed native session without renewing or respending it."""
    record = _session(token)
    require(record['consumed'] and record['observer'] is not None, 'Consume original native entry first')
    _observe(record['observer'])
    return record['observer']


def owned_stop_metadata(token):
    """Issue one STOP payload from the original consumed native owner.

    This performs fixed native validation, accepts no I/O/readers and writes
    nothing. Only the new canonical parent publishes the returned metadata.
    """
    record = _session(token)
    require(record['role'] == 'PARENT' and record['consumed']
        and record['observer'] is not None, 'Original consumed parent native session required')
    require(not record['owned_stop_metadata_attempted'], 'One original owned STOP metadata attempt')
    record['owned_stop_metadata_attempted'] = True
    try:
        _live_check(record)
        context = record['context']
        return validate_owned_stop_metadata(dict(schema=STOP_SCHEMA,
            owner_nonce=context['descriptor']['owner_nonce'], owner_pid=context['owner']['pid'],
            owner_native_create_time_100ns=context['owner']['native_create_time_100ns'], stop=True),
            owner_nonce=context['descriptor']['owner_nonce'], owner_pid=context['owner']['pid'],
            owner_native_create_time_100ns=context['owner']['native_create_time_100ns'])
    except BaseException as error:
        _failure(record, error); raise


def _close_query(api, handle):
    c, w, k = api
    facts = dict(original_handle=handle, flags_before=None, before_query_checked=False,
        close_attempted=True, close_handle_checked=False, invalid_handle_observed=False,
        invalid_handle_error=None, duplicate_handle_closed=False, secondary_failures=[])
    errors = []
    try:
        before = w.DWORD()
        _native()._checked(k.GetHandleInformation(w.HANDLE(handle), c.byref(before)), c)
        facts.update(flags_before=int(before.value), before_query_checked=True)
    except BaseException as error:
        errors.append(error)
    # A failed pre-close observation must not skip the unique physical close.
    try:
        _native()._checked(k.CloseHandle(w.HANDLE(handle)), c)
        facts.update(close_handle_checked=True, duplicate_handle_closed=True)
    except BaseException as error:
        errors.append(error)
    if facts['close_handle_checked']:
        try:
            after = w.DWORD(); c.set_last_error(0)
            returned = bool(k.GetHandleInformation(w.HANDLE(handle), c.byref(after)))
            error_code = int(c.get_last_error()); facts['invalid_handle_error'] = error_code
            require(not returned and error_code == 6, 'Original query handle is invalid after checked CloseHandle')
            facts['invalid_handle_observed'] = True
        except BaseException as error:
            errors.append(error)
    if errors:
        facts['secondary_failures'] = [dict(type=type(error).__name__, message=str(error)) for error in errors[1:]]
        errors[0].native_query_close_receipt = copy.deepcopy(facts)
        errors[0].native_query_close_secondary_errors = tuple(errors[1:])
        raise errors[0]
    return facts


def close_session(token):
    """Close the worker QUERY once, even after STOP, expiry, or an earlier error."""
    record = _session(token, usable=False)
    require(not record['close_attempted'], 'Original session cleanup may be attempted once')
    record['close_attempted'] = True; record['valid'] = False
    facts = dict(schema='development_sampling_live_native_session_close_v4', role=record['role'],
        closed=False, duplicate_handle_closed=False, close_handle_checked=False,
        original_parent_job_and_popen_closed=False)
    record['close_receipt'] = facts
    try:
        if record['role'] == 'WORKER': facts.update(_close_query(record['api'], record['job_handle']))
        record['closed'] = True; facts['closed'] = True
        return copy.deepcopy(facts)
    except BaseException as error:
        if hasattr(error, 'native_query_close_receipt'):
            facts.update(copy.deepcopy(error.native_query_close_receipt))
        facts.update(failure_type=type(error).__name__, failure_message=str(error))
        _failure(record, error); raise


def receipt_session(token):
    """Pure process-local facts, available after failure and close; no authority."""
    record = _session(token, usable=False)
    return dict(schema=RECEIPT_SCHEMA, role=record['role'], context=copy.deepcopy(record['context']),
        consumed=record['consumed'], valid=record['valid'], closed=record['closed'],
        envelope_exported=record['envelope_exported'],
        close_attempted=record['close_attempted'], close_receipt=copy.deepcopy(record['close_receipt']),
        entry_receipt=copy.deepcopy(record['entry_receipt']), parent_ack=copy.deepcopy(record['ack']),
        failure=copy.deepcopy(record['failure']), native_clock_samples=record['samples'],
        last_native_clock_sample=copy.deepcopy(record['last_sample']),
        last_native_clock_receipt=copy.deepcopy(record['last_clock_receipt']),
        members=copy.deepcopy(record['members']), peak_job_tree_rss_bytes=record['peak_rss_bytes'],
        last_job_tree_rss_bytes=record['last_rss_bytes'], query_handle_flags=record['query_handle_flags'],
        stop_observed=record['stop_observed'], stop_observation=copy.deepcopy(record['stop_observation']),
        owned_stop_metadata_attempted=record['owned_stop_metadata_attempted'],
        registered_native_resource_session=True, **RIGHTS)


def describe():
    return dict(schema='development_sampling_live_native_session_description_v4',
        namespace=NAMESPACE, worker_path=WORKER_PATH, native_execution_started=False,
        native_resource_ready=False, single_use_entry=True, require_is_idempotent=True,
        original_query_handle_access=4, original_deadline_renewed=False,
        source_identity_fields=['dev', 'inode', 'size', 'mtime_ns', 'ctime_ns'],
        source_bytecode_cache_bypassed=True, resource_caps=copy.deepcopy(CAPS),
        research_quality='NOT_EVALUATED', **RIGHTS)
