"""E191 concrete CPU entry handover producer, with no GPU or model rights.

The explicit prelaunch bootstrap compiles only frozen CPU source bytes into
canonical module registries. Its setup is outside the owned execution clock.
The producer's first native QPC sample precedes owned source/runtime reads;
the same original 900-second deadline includes launch, handover and cleanup.
Import/default describe performs no file I/O or Windows API calls.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import types
import weakref

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e191_native_close_integration_20261011/cpu_native_entry_v3'
WORKER_PATH = 'assets/development_sampling_native_entry_worker_v3.py'
SELF_PATH = 'assets/development_sampling_native_entry_supervisor_v3.py'
DRIVER_PATH = 'logs/e191_native_close_integration_20261011/run_cpu_native_entry_v3.py'
SCHEMA = 'development_sampling_native_entry_capture_v3'
BOOTSTRAP_SCHEMA = 'development_sampling_native_entry_cpu_bootstrap_v3'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
SEAL_RESERVATION_BYTES = 256 << 10
HANDOVER_SECONDS = 30
POLL_SECONDS = .01
MAX_SOURCE_BYTES = 1 << 20
MAX_METADATA_BYTES = 1 << 20
MAX_ENV_CLUSTER_BYTES = 16 << 10
REQUIRED_SOURCE_PATHS = tuple(sorted((
    SELF_PATH, WORKER_PATH,
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_native_entry_support_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'utils/rollout_process_supervisor.py',
    DRIVER_PATH,
    'logs/e191_native_close_integration_20261011/evidence_utils_v3.py',
    '.venv/pyvenv.cfg',
    '.venv/Lib/site-packages/psutil/__init__.py',
    '.venv/Lib/site-packages/psutil/_common.py',
    '.venv/Lib/site-packages/psutil/_ntuples.py',
    '.venv/Lib/site-packages/psutil/_pswindows.py',
    '.venv/Lib/site-packages/psutil/_psutil_windows.pyd',
)))
_bootstrap_key = object()
_bootstraps = weakref.WeakKeyDictionary()
_published_identities = {}


class EntrySupervisorError(ValueError):
    pass


def require(value, message):
    if not value:
        raise EntrySupervisorError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def strict_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_METADATA_BYTES, 'Bounded exact metadata bytes')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate metadata key')
            result[key] = value
        return result
    def constant(value):
        raise EntrySupervisorError('Nonfinite JSON metadata')
    try:
        return json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, ValueError, TypeError) as error:
        raise EntrySupervisorError('Strict finite UTF8 JSON metadata required') from error


def relative(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
            and '\x00' not in value and not value.startswith('/')
            and all(part not in ('', '.', '..') for part in value.split('/')), 'Canonical relative path')
    return value


def validate_source_cluster(rows):
    require(type(rows) is list and len(rows) == len(REQUIRED_SOURCE_PATHS), 'Exact seventeen CPU source bindings')
    for row in rows:
        require(type(row) is dict and set(row) == {'path', 'bytes', 'sha256'}, 'Closed CPU source binding')
        relative(row['path'])
        require(type(row['bytes']) is int and 0 < row['bytes'] <= MAX_SOURCE_BYTES, 'Bounded positive CPU source bytes')
        require(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None,
                'CPU source lowercase SHA256')
    require([row['path'] for row in rows] == list(REQUIRED_SOURCE_PATHS), 'Exact sorted unique CPU source closure')
    require(len(canonical(rows)) < MAX_ENV_CLUSTER_BYTES, 'CPU environment cluster below16KiB')
    return copy.deepcopy(rows)


def _plain(path, *, directory=False):
    path = Path(path)
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain paths without reparse ancestry')
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode), 'Original regular directory/file')
    require(type(info.st_ino) is int and info.st_ino > 0, 'Original positive inode')
    return info


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _read_bound(row, *, expected=None, check=None, root=None):
    if check is not None: check()
    path = (ROOT if root is None else Path(root)) / relative(row['path'])
    before = identity(_plain(path)); require(before['size'] == row['bytes'], 'Exact bound file size')
    raw = bytearray()
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Original open bound-file inode')
        remaining = row['bytes']
        while remaining:
            if check is not None: check()
            requested = min(65536, remaining)
            block = stream.read(requested)
            require(type(block) is bytes and 0 < len(block) <= requested, 'Bounded exact CPU stream')
            raw.extend(block); remaining -= len(block)
            if check is not None: check()
        require(identity(os.fstat(stream.fileno())) == before, 'Original bound file unchanged in open handle')
    require(identity(_plain(path)) == before and len(raw) == row['bytes']
            and hashlib.sha256(raw).hexdigest() == row['sha256'], 'Bound file bytes and inode unchanged')
    item = dict(binding=copy.deepcopy(row), identity=before)
    if expected is not None: require(canonical(item) == canonical(expected), 'Same original CPU source inode')
    if check is not None: check()
    return item, bytes(raw)


def capture_sources(rows, *, check=None, expected=None):
    rows = validate_source_cluster(rows)
    old = {} if expected is None else {item['binding']['path']: item for item in expected}
    if expected is not None: require(set(old) == set(REQUIRED_SOURCE_PATHS), 'Complete original CPU source snapshots')
    files = [_read_bound(row, expected=old.get(row['path']), check=check)[0] for row in rows]
    for item in files:
        if check is not None: check()
        require(identity(_plain(ROOT / item['binding']['path'])) == item['identity'], 'Earlier CPU source remains original')
    return files


class _CanonicalLoader(importlib.abc.Loader):
    def __init__(self, finder, fullname):
        self.finder = finder; self.fullname = fullname
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        item = self.finder.files[self.finder.modules[self.fullname]]
        _, raw = _read_bound(item['binding'], expected=item)
        path = str(ROOT / item['binding']['path'])
        module.__file__ = path; module.__cached__ = None
        exec(compile(raw, path, 'exec', dont_inherit=True), module.__dict__)
        self.finder.loaded[self.fullname] = module


class _CanonicalFinder(importlib.abc.MetaPathFinder):
    def __init__(self, files):
        self.files = {item['binding']['path']: item for item in files}
        self.modules = {path[:-3].replace('/', '.'): path for path in REQUIRED_SOURCE_PATHS
                        if path.startswith('assets/') and path.endswith('.py') and path != SELF_PATH}
        self.loaded = {}
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith('assets.'): return None
        require(fullname in self.modules or fullname == SELF_PATH[:-3].replace('/', '.'), 'Only closed CPU assets may import')
        if fullname not in self.modules: return None
        location = str(ROOT / self.modules[fullname])
        return importlib.util.spec_from_file_location(fullname, location, loader=_CanonicalLoader(self, fullname))


class CPUEntryBootstrap:
    __slots__ = ('__weakref__',)
    def __new__(cls, key=None):
        require(cls is CPUEntryBootstrap and key is _bootstrap_key, 'Concrete original CPU source bootstrap required')
        return super().__new__(cls)
    def receipt(self):
        record = _bootstrap(self)
        return dict(schema=BOOTSTRAP_SCHEMA, source_bindings=copy.deepcopy(record['rows']),
            original_source_snapshot=copy.deepcopy(record['files']), bootstrap_consumed=record['consumed'],
            source_bytecode_cache_bypassed=True, canonical_cpu_module_registry=True,
            bootstrap_setup_excluded_from_owner_clock=True, actual_authority=False,
            gpu_capability_issued=False, model_calls=0, arrays_decoded=False, native_calls_during_setup=0)


def _bootstrap(token):
    require(type(token) is CPUEntryBootstrap and token in _bootstraps, 'Registered canonical CPU source bootstrap required')
    return _bootstraps[token]


def prepare_cpu_bootstrap(source_bindings):
    """Explicit root prelaunch CPU setup; no native clock, Job or process call."""
    rows = validate_source_cluster(source_bindings)
    files = capture_sources(rows)
    finder = _CanonicalFinder(files)
    require(not any(name in sys.modules for name in finder.modules), 'Fresh canonical CPU registry required before bootstrap')
    if 'assets' not in sys.modules:
        package = types.ModuleType('assets'); package.__path__ = [str(ROOT / 'assets')]
        sys.modules['assets'] = package
    require([os.path.normcase(str(Path(path).absolute())) for path in sys.modules['assets'].__path__]
            == [os.path.normcase(str(ROOT / 'assets'))], 'Exact CPU assets package root')
    sys.meta_path.insert(0, finder)
    try:
        import importlib
        clock = importlib.import_module('assets.development_sampling_owned_clock_v1')
    except BaseException:
        sys.meta_path.remove(finder)
        for name, module in finder.loaded.items():
            if sys.modules.get(name) is module: del sys.modules[name]
        raise
    token = CPUEntryBootstrap(_bootstrap_key)
    _bootstraps[token] = dict(rows=rows, files=files, finder=finder, clock=clock, consumed=False)
    return token


def normalize_native_receipt(receipt):
    """Only the two attested native host/boot tuple slots become JSON lists."""
    result = copy.deepcopy(receipt)
    require(type(result) is dict and type(result.get('calls')) is list, 'Closed native receipt calls required')
    for row in result['calls']:
        if type(row) is dict and row.get('api') in ('identity_before', 'identity_after') and 'value' in row:
            value = row['value']
            require(type(value) is tuple and len(value) == 2 and all(type(x) is str for x in value),
                    'Only attested native host/boot tuples normalize')
            row['value'] = list(value)
    canonical(result)  # Other tuples are not normalized by the helper below.
    def no_tuple(value):
        require(type(value) is not tuple, 'Unexpected native tuple outside attested slots')
        if type(value) is dict:
            for child in value.values(): no_tuple(child)
        elif type(value) is list:
            for child in value: no_tuple(child)
    no_tuple(result)
    return result


def command(base, *, worker):
    return [base, '-I', '-S', '-B', str(ROOT / (WORKER_PATH if worker else DRIVER_PATH)),
            '--cpu-worker' if worker else '--cpu-native-once']


def _publication_name(name):
    allowed = {'owned_envelope.json', 'parent_entry_consumed.json', 'worker_identity.json',
               'worker_entry_consumed.json', 'worker_complete.json', 'native_capture.json', 'native_outer_seal.json',
               'native_failure_capture.json'}
    require(type(name) is str and name in allowed, 'Fixed E191 CPU publication name')
    return name


def publish_json(name, value):
    name = _publication_name(name)
    output = ROOT / NAMESPACE; _plain(output, directory=True)
    raw = canonical(value) + b'\n'; require(0 < len(raw) <= MAX_METADATA_BYTES, 'Bounded E191 CPU publication')
    final = output / name; staging = output / (name + '.pending')
    require(not final.exists(), 'Exclusive original E191 publication final name')
    with staging.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        original = identity(os.fstat(stream.fileno()))
    require(identity(_plain(staging)) == original and original['size'] == len(raw), 'Original complete staging file')
    # A hard-link exposes one complete original inode atomically and never
    # overwrites an existing destination, on both Windows and private fixtures.
    # Failed staging remains visible for failure evidence and is never retried.
    os.link(staging, final)
    # Link-count changes can legitimately change POSIX ctime in CPU fixtures.
    stable = ('device', 'inode', 'size', 'mtime_ns')
    linked = identity(_plain(final)); staged = identity(_plain(staging))
    require(all(linked[key] == original[key] == staged[key] for key in stable),
            'Atomic final name refers to this original complete staging inode')
    staging.unlink()
    published = identity(_plain(final))
    require(all(published[key] == original[key] for key in stable), 'Original published inode after staging removal')
    _published_identities[final] = published
    return artifact_binding(final)


def _artifact_raw(path):
    path = Path(path); before = identity(_plain(path))
    require(0 <= before['size'] <= MAX_METADATA_BYTES, 'Bounded raw CPU artifact')
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Original artifact open handle')
        raw = stream.read(before['size'] + 1)
        require(identity(os.fstat(stream.fileno())) == before, 'Original artifact handle unchanged')
    require(identity(_plain(path)) == before and len(raw) == before['size'], 'Original artifact path unchanged')
    row = dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return raw, row, before


def artifact_binding(path):
    return _artifact_raw(path)[1]


def published_identity(name):
    path = ROOT / NAMESPACE / _publication_name(name)
    require(path in _published_identities, 'Original locally published CPU file required')
    original = _published_identities[path]
    require(identity(_plain(path)) == original, 'Original locally published inode unchanged')
    return copy.deepcopy(original)


def read_json(name, *, include_identity=False):
    path = ROOT / NAMESPACE / _publication_name(name)
    raw, row, original = _artifact_raw(path)
    result = (strict_json(raw), row)
    return result + (original,) if include_identity else result


def validate_worker_completion(completion, *, expected_context, parent_observed_tick):
    keys = {'schema', 'status', 'context', 'query_handle_closed', 'query_handle_close_receipt',
            'completion_sample', 'actual_authority', 'model_calls', 'arrays_decoded', 'gpu_capability_issued'}
    require(type(completion) is dict and set(completion) == keys
            and completion['schema'] == 'e191_worker_complete_v3'
            and completion['status'] == 'CPU_NATIVE_WORKER_COMPLETED', 'Closed worker normal-completion receipt')
    require(canonical(completion['context']) == canonical(expected_context), 'Worker completion original context')
    require(completion['query_handle_closed'] is True and completion['actual_authority'] is False
            and type(completion['model_calls']) is int and completion['model_calls'] == 0
            and completion['arrays_decoded'] is False and completion['gpu_capability_issued'] is False,
            'Worker checked query close and CPU-only completion facts')
    receipt = completion['query_handle_close_receipt']
    require(type(receipt) is dict and set(receipt) == {'schema', 'role', 'closed', 'duplicate_handle_closed',
            'close_handle_checked', 'duplicate_job_handle'}
            and receipt['schema'] == 'development_sampling_native_cpu_custody_close_v3'
            and receipt.get('role') == 'WORKER' and receipt.get('closed') is True
            and receipt.get('duplicate_handle_closed') is True and receipt.get('close_handle_checked') is True
            and type(receipt.get('duplicate_job_handle')) is int
            and receipt['duplicate_job_handle'] == expected_context['duplicate_job_handle'],
            'Original query-only Job duplicate checked-close receipt')
    import importlib
    qpc = importlib.import_module('assets.development_sampling_qpc_contract_v1')
    tick = qpc.require_domain(expected_context['descriptor'], completion['completion_sample'])
    require(type(parent_observed_tick) is int and parent_observed_tick <= tick
            < expected_context['descriptor']['owner_deadline_tick'], 'Completion follows original parent consumption within900s')
    return copy.deepcopy(completion)


def environment(rows, profile, descriptor):
    result = {key: value for key, value in os.environ.items()
              if key.upper() in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP')}
    require(len({key.casefold() for key in result}) == len(result), 'Unambiguous minimal Windows environment')
    result.update(DIFFSHEG_E191_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='',
        DIFFSHEG_E191_OUTPUT=str(ROOT / NAMESPACE),
        DIFFSHEG_E191_SOURCE_CLUSTER_JSON=canonical(rows).decode('ascii'),
        DIFFSHEG_E191_RUNTIME_PROFILE_JSON=canonical(profile).decode('ascii'),
        DIFFSHEG_E191_DESCRIPTOR_JSON=canonical(descriptor).decode('ascii'))
    return result


CLOSE_RECEIPT_KEYS = {'schema', 'observation', 'original_handle_closed', 'original_identity_join_verified',
    'original_worker_identity', 'original_worker_close_binding', 'original_popen_before_close',
    'actual_authority', 'gpu_capability_issued', 'model_calls', 'arrays_decoded'}
CLOSE_BINDING_KEYS = {'schema', 'pid', 'native_create_time_100ns', 'popen_object_id', 'handle_object_id', 'handle_value'}
POPEN_SNAPSHOT_KEYS = {'pid', 'returncode', 'popen_object_id', 'handle_object_id', 'handle_value'}


def validate_original_popen_close_receipt(receipt, *, expected_worker_identity, expected_binding):
    """Pure closed identity join; never native authenticity or an entry capability."""
    import importlib
    closer = importlib.import_module('assets.development_sampling_popen_close_v1')
    native = importlib.import_module('assets.development_sampling_native_custody_v3')
    require(type(receipt) is dict and set(receipt) == CLOSE_RECEIPT_KEYS
            and receipt['schema'] == 'e191_original_popen_close_receipt_v3', 'Closed E191 original Popen close wrapper')
    require(receipt['original_handle_closed'] is True and receipt['original_identity_join_verified'] is True
            and receipt['actual_authority'] is False and receipt['gpu_capability_issued'] is False
            and receipt['arrays_decoded'] is False and type(receipt['model_calls']) is int
            and receipt['model_calls'] == 0, 'Original physical close and CPU-only wrapper facts')
    native._validate_identity(expected_worker_identity)
    require(canonical(receipt['original_worker_identity']) == canonical(expected_worker_identity)
            and canonical(receipt['original_worker_close_binding']) == canonical(expected_binding), 'Same original issued worker and registered binding')
    binding = receipt['original_worker_close_binding']; before = receipt['original_popen_before_close']
    require(type(binding) is dict and set(binding) == CLOSE_BINDING_KEYS
            and binding['schema'] == 'development_sampling_original_worker_close_binding_v3'
            and all(type(binding[key]) is int and binding[key] > 0 for key in CLOSE_BINDING_KEYS if key != 'schema'),
            'Exact original pre-resume native and object binding')
    require(type(before) is dict and set(before) == POPEN_SNAPSHOT_KEYS
            and all(type(before[key]) is int and before[key] > 0 for key in POPEN_SNAPSHOT_KEYS if key != 'returncode')
            and type(before['returncode']) is int and 0 <= before['returncode'] <= (1 << 32) - 1,
            'Exact original Popen/Handle pre-close snapshot')
    observation = receipt['observation']; closer.validate_close_observation(observation)
    require(observation['status'] == closer.SUCCESS, 'Original concrete close must report success')
    observed = observation['original_process']
    require(all(observed[key] == before[key] == binding[key]
            for key in ('pid', 'popen_object_id', 'handle_object_id', 'handle_value'))
            and observed['returncode'] == before['returncode']
            and observed['pid'] == expected_worker_identity['pid']
            and observed['native_create_time_100ns'] == binding['native_create_time_100ns']
                == expected_worker_identity['native_create_time_100ns'], 'Original Popen raw handle and worker native birth exactly joined')
    return dict(schema='e191_original_popen_close_metadata_join_v3', validation_only=True,
        native_authenticity_verified=False, original_identity_join_verified=True,
        actual_authority=False, gpu_capability_issued=False, model_calls=0, arrays_decoded=False)


def close_original_popen_handle(process, *, original_job, expected_worker_identity):
    """Use the frozen real closer once and join this original registered worker."""
    import importlib
    native = importlib.import_module('assets.development_sampling_native_custody_v3')
    closer = importlib.import_module('assets.development_sampling_popen_close_v1')
    binding = None; binding_failure = None
    try:
        binding = native.original_worker_close_binding(original_job, process)
    except BaseException as error:
        binding_failure = error
    try:
        before = dict(pid=process.pid, returncode=process.returncode, popen_object_id=id(process),
            handle_object_id=id(process._handle), handle_value=int(process._handle))
    except BaseException as error:
        if binding_failure is not None:
            binding_failure.popen_close_secondary_failures = [dict(type=type(error).__name__, message=str(error))]
            raise binding_failure from error
        raise
    try:
        observation = closer.close_original_popen_handle(process)
    except BaseException as error:
        if binding_failure is not None:
            binding_failure.popen_close_observation = copy.deepcopy(getattr(error, 'popen_close_observation', None))
            binding_failure.popen_close_secondary_failures = [dict(type=type(error).__name__, message=str(error)),
                *copy.deepcopy(getattr(error, 'popen_close_secondary_failures', []))]
            raise binding_failure from error
        raise
    receipt = dict(schema='e191_original_popen_close_receipt_v3', observation=observation,
        original_handle_closed=True, original_identity_join_verified=True,
        original_worker_identity=copy.deepcopy(expected_worker_identity), original_worker_close_binding=binding,
        original_popen_before_close=before, actual_authority=False, gpu_capability_issued=False,
        model_calls=0, arrays_decoded=False)
    try:
        if binding_failure is not None: raise binding_failure
        validate_original_popen_close_receipt(receipt, expected_worker_identity=expected_worker_identity, expected_binding=binding)
    except BaseException as error:
        error.popen_close_observation = copy.deepcopy(observation)
        raise
    return receipt


class _FailureLedger:
    """Preserve the first original exception and independent subsequent facts."""
    def __init__(self): self.primary = None; self.failures = []
    def add(self, label, error):
        if self.primary is None: self.primary = error
        item = dict(label=label, type=type(error).__name__, message=str(error))
        for key in ('popen_close_observation', 'popen_close_secondary_failures',
                    'native_worker_close_failure', 'native_duplicate_close_receipt', 'native_observer_close_failure'):
            if hasattr(error, key): item[key] = copy.deepcopy(getattr(error, key))
        self.failures.append(item)
    def preserve(self, capture):
        require(isinstance(self.primary, BaseException), 'Original primary exception exists')
        self.primary.native_entry_capture = copy.deepcopy(capture)
        return self.primary


def run_cpu_native_entry(bootstrap, runtime_profile):
    """One fixed CPU worker entry/normal completion; no injected native authority."""
    record = _bootstrap(bootstrap)
    require(not record['consumed'], 'CPU source bootstrap consumed; no native retry')
    record['consumed'] = True
    require(os.name == 'nt', 'Native Windows CPU handover only')
    native_clock = record['clock'].NativeQPC()
    receipts = []; native_samples = 0; last = None
    def sample(*, critical=False):
        nonlocal native_samples, last
        value = native_clock.sample(); native_samples += 1; last = value
        if critical:
            require(len(receipts) < 64, 'Bounded critical native evidence')
            receipts.append(normalize_native_receipt(native_clock.last_receipt))
        return value
    first = sample(critical=True)  # Before every owned source/runtime/file read.
    original_deadline = first['tick'] + CAPS['wall_seconds'] * first['frequency_hz']
    descriptor = None; peak = 0; process = job = parent_token = None
    runtime_snapshot = runtime_load = sources = owner_identity = None
    parent_consumption = worker_entry = pair = envelope = completion = None
    stop = cleanup_end = handle_close = job_close = None; empty_job_verified = False
    ledger = _FailureLedger(); failures = ledger.failures
    def fail(label, error):
        ledger.add(label, error)
    def check():
        value = sample()
        require(all(value[key] == first[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz')),
                'Original native clock domain cannot change')
        require(first['tick'] <= value['tick'] < original_deadline, 'Original900s owner budget exhausted')
        return value
    def observe_worker():
        nonlocal peak
        members = job.members()
        require(set(members) <= {process.pid}, 'Only one original CPU worker in original Job')
        rss = sum(row['rss_bytes'] for row in members.values()); peak = max(peak, rss)
        require(rss <= CAPS['host_rss_bytes'], 'Observed original CPU Job RSS stop limit')
        encoded = 0
        for path in output.iterdir():
            try: encoded += _plain(path).st_size
            except FileNotFoundError:
                require(path.name.endswith('.pending'), 'Only owned publication staging may disappear during exposure')
        require(encoded + SEAL_RESERVATION_BYTES <= CAPS['raw_export_bytes'], 'Encoded CPU exports and parent seal cap')
        return members
    import importlib
    import subprocess
    import time
    import uuid
    runtime = native = support = psutil = None
    output = ROOT / NAMESPACE
    try:
        check()
        runtime = importlib.import_module('assets.development_sampling_cpu_runtime_v1')
        runtime_profile = runtime.validate_profile(runtime_profile)
        sources = capture_sources(record['rows'], expected=record['files'], check=check)
        runtime_snapshot = runtime.capture_runtime(runtime_profile); check()
        psutil, runtime_load = runtime.load_psutil(runtime_profile, runtime_snapshot); check()
        own_process = psutil.Process(os.getpid())
        owner_identity = dict(pid=own_process.pid, create_time=float(own_process.create_time()),
            exe=own_process.exe(), ppid=own_process.ppid(), argv=own_process.cmdline())
        require(owner_identity['exe'] == runtime_profile['base_executable']
                and owner_identity['argv'] == command(runtime_profile['base_executable'], worker=False),
                'Original parent exact direct-base executable and isolated frozen argv')
        descriptor = record['clock'].make_descriptor(first, owner_nonce=uuid.uuid4().hex,
            owner_pid=owner_identity['pid'], owner_create_time=owner_identity['create_time'], wall_seconds=900)
        require(descriptor['owner_deadline_tick'] == original_deadline, 'Firstsample deadline preserved')
        native = importlib.import_module('assets.development_sampling_native_custody_v3')
        support = importlib.import_module('assets.development_sampling_native_entry_support_v3')
        check(); _plain(output.parent, directory=True)
        require(not output.exists(), 'Consumed fixed native namespace cannot execute again')
        output.mkdir(exist_ok=False); check()
        job = native.create_native_job(descriptor); check()
        env = environment(record['rows'], runtime_profile, descriptor)
        with (output / 'worker_stdout.log').open('xb') as stdout, (output / 'worker_stderr.log').open('xb') as stderr:
            check()
            process = subprocess.Popen(command(runtime_profile['base_executable'], worker=True),
                shell=False, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                env=env, creationflags=runtime_profile['worker_creation_flags'])
            check()
            job.duplicate_to(process)  # Query-only original Job target handle before Resume.
            check(); job.attach_and_resume(process); check()
            parent_token = native.issue_parent_custody(job, process, descriptor,
                command=command(runtime_profile['base_executable'], worker=True),
                source_manifest=record['rows'], runtime_profile=runtime_profile, runtime_snapshot=runtime_snapshot)
            envelope = native.worker_envelope(parent_token)
            require(envelope['namespace'] == NAMESPACE, 'Original fixed CPU namespace')
            publish_json('owned_envelope.json', envelope); check()
            handover_deadline = min(original_deadline, first['tick'] + HANDOVER_SECONDS * first['frequency_hz'])
            while True:
                now = check(); members = observe_worker()
                if (output / 'worker_entry_consumed.json').exists():
                    require(process.poll() is None and set(members) == {process.pid}, 'Worker held alive in original Job for parent consumption')
                    worker_entry, worker_binding, worker_identity = read_json('worker_entry_consumed.json', include_identity=True)
                    parent_consumption = native.consume_cpu_custody(parent_token)
                    pair = support.validate_entry_pair(parent_consumption, worker_entry, expected_context=envelope)
                    publish_json('parent_entry_consumed.json', dict(schema='e191_parent_entry_ack_v3',
                        context=envelope, parent_native_consumption=parent_consumption,
                        worker_entry_binding=worker_binding, worker_entry_identity=worker_identity,
                        pair_join=pair, actual_authority=False))
                    break
                require(process.poll() is None, 'Worker exited before concrete CPU handover')
                require(now['tick'] < handover_deadline, 'Fixed30s CPU handover wait exhausted')
                time.sleep(POLL_SECONDS)
            while process.poll() is None:
                now = check(); observe_worker()
                require(now['tick'] < handover_deadline, 'Fixed30s CPU completion wait exhausted')
                time.sleep(POLL_SECONDS)
            require(process.returncode == 0, 'Original CPU worker normal returncode0 required')
            completion, _ = read_json('worker_complete.json')
            validate_worker_completion(completion, expected_context=envelope,
                parent_observed_tick=parent_consumption['native_clock_sample']['tick'])
            stop = sample(critical=True)
    except BaseException as error:
        fail('execution', error)
        stop = last
    finally:
        # Stop/empty the original Job and original Popen on every assigned or
        # partial-assignment path. Failed clocks do not skip concrete cleanup.
        try:
            if job is not None: job.hard_stop()
        except BaseException as error: fail('cleanup:job_hard_stop', error)
        try:
            if process is not None and process.poll() is None:
                process.kill()
            if process is not None: process.wait(timeout=2)
        except BaseException as error: fail('cleanup:original_popen_exit', error)
        try:
            if job is not None:
                for _ in range(201):
                    if not job.members(): break
                    time.sleep(.01)
                require(job.members() == {}, 'Original Job has zero remaining members')
                empty_job_verified = True
        except BaseException as error: fail('cleanup:original_job_empty', error)
        try:
            if process is not None:
                handle_close = close_original_popen_handle(process, original_job=job,
                    expected_worker_identity=None if envelope is None else envelope['worker'])
        except BaseException as error: fail('cleanup:original_popen_handle_close', error)
        try:
            if parent_token is not None: native.close_cpu_custody(parent_token)
        except BaseException as error: fail('cleanup:parent_custody_close', error)
        try:
            if job is not None:
                job_close = job.close()
                require(job_close['closed'] is True and job_close['close_handle_checked'] is True,
                        'Checked original native Job CloseHandle required')
        except BaseException as error: fail('cleanup:job_handle_close', error)
        try:
            cleanup_end = sample(critical=True)
            require(cleanup_end['tick'] < original_deadline, 'Cleanup remains inside original900s owner')
        except BaseException as error: fail('cleanup:original_clock', error)
    capture = dict(schema=SCHEMA,
        status='PASS_CPU_NATIVE_ENTRY_HANDOVER' if not failures else 'FAIL_CPU_NATIVE_ENTRY_HANDOVER',
        cpu_only=True, fixture_only=True, context=envelope, descriptor=descriptor,
        parent_identity=owner_identity, parent_native_consumption=parent_consumption,
        worker_entry=worker_entry, pair_join=pair, worker_completion=completion,
        original_source_bindings=copy.deepcopy(record['rows']), original_source_snapshot=sources,
        runtime_profile=runtime_profile, original_runtime_snapshot=runtime_snapshot, runtime_load_receipt=runtime_load,
        bootstrap_setup_excluded_from_owner_clock=True, first_native_sample=first,
        native_critical_receipts=copy.deepcopy(receipts), native_sample_count=native_samples,
        execution_stop_sample=stop, cleanup_end_sample=cleanup_end,
        original_deadline_tick=original_deadline, original_deadline_reset=False,
        original_worker_returncode=None if process is None else process.returncode,
        observed_job_peak_rss_bytes=peak, native_job_remaining_members=0 if empty_job_verified else None,
        original_job_empty_verified=empty_job_verified,
        original_job_close_receipt=job_close, original_popen_close_receipt=handle_close,
        original_popen_close_partial_observation=next((copy.deepcopy(item['popen_close_observation'])
            for item in failures if item.get('popen_close_observation') is not None), None),
        all_temporary_helper_handles_independently_attested=False,
        worker_query_handle_closed=False if completion is None else completion.get('query_handle_closed') is True,
        failures=failures, primary_failure=None if not failures else failures[0],
        secondary_failures=failures[1:], resource_caps=copy.deepcopy(CAPS), parent_seal_reservation_bytes=SEAL_RESERVATION_BYTES,
        actual_authority=False, gpu_capability_issued=False, current_gpu_target_verified=False,
        native_gpu_proofs_issued=False, model_authority=False, reference_authority=False,
        material_files_current_verified=False, model_calls=0, arrays_decoded=False,
        optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False)
    try:
        if sources is not None: capture_sources(record['rows'], expected=sources, check=check)
        if runtime_snapshot is not None:
            require(runtime.recheck_runtime(runtime_snapshot), 'Original eight-file CPU runtime unchanged before final publication')
        check()
        capture['native_critical_receipts'] = copy.deepcopy(receipts); capture['native_sample_count'] = native_samples
        capture_binding = publish_json('native_capture.json', capture)
        check()
        final_sample = sample(critical=True)
        publish_json('native_outer_seal.json', dict(schema='e191_cpu_native_entry_outer_seal_v3', status=capture['status'],
            capture_binding=capture_binding, original_capture_identity=identity(_plain(output / 'native_capture.json')),
            descriptor=descriptor, final_sample=final_sample,
            original_sources_unchanged=True, original_runtime_unchanged=True,
            original_popen_handle_closed=handle_close is not None, actual_authority=False,
            native_critical_receipts=copy.deepcopy(receipts), automatic_retries=0))
        check()
        encoded = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
        require(encoded <= CAPS['raw_export_bytes'], 'Final encoded CPU namespace remains inside32MiB')
        require((output / 'native_outer_seal.json').stat().st_size <= SEAL_RESERVATION_BYTES,
                'Original parent outer seal within256KiB reservation')
        if failures: raise ledger.primary
    except BaseException as error:
        if error is not ledger.primary: fail('final_capture_or_publication', error)
        partial = copy.deepcopy(capture)
        partial.update(status='FAIL_CPU_NATIVE_ENTRY_HANDOVER', failures=copy.deepcopy(failures),
            primary_failure=copy.deepcopy(failures[0]), secondary_failures=copy.deepcopy(failures[1:]),
            native_sample_count=native_samples, native_critical_receipts=copy.deepcopy(receipts),
            final_source_and_runtime_seal_confirmed=False)
        original_error = ledger.preserve(partial)
        try:
            if output.is_dir(): publish_json('native_failure_capture.json', partial)
        except BaseException as publication_error:
            fail('secondary_failure_capture_publication', publication_error)
            partial.update(failures=copy.deepcopy(failures), primary_failure=copy.deepcopy(failures[0]),
                secondary_failures=copy.deepcopy(failures[1:]))
            ledger.preserve(partial)
            original_error.native_entry_secondary_publication_failure = dict(type=type(publication_error).__name__,
                message=str(publication_error))
        if original_error is error: raise
        raise original_error from error
    return capture


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', fixed_namespace=NAMESPACE,
        bootstrap_source_count=17, handover_wait_seconds=30, resource_caps=copy.deepcopy(CAPS),
        native_calls=0, process_launches=0, model_calls=0, arrays_decoded=False,
        actual_authority=False, gpu_capability_issued=False, training_authorized=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']): return 2
    print(json.dumps(describe(), sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
