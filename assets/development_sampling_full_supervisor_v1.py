"""E186 full-capacity native custody preparation; import/default does no I/O.

The independent 10000-call supervisor never invokes the frozen cold-200 main
loop. Only byte-bound native Job, birth capture, QPC and cleanup helpers are
reused. Explicit CPU rehearsal retains one original 900-second descriptor and
requests owned STOP after two seconds. It is not GPU evidence or an OS hard
working-set limit. Actual dispatch remains disconnected before native work.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_full_native_capture_v1'
RESOURCE_SCHEMA = 'development_sampling_full_resources_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
SEAL_RESERVE_BYTES = 256 << 10
POLL_SECONDS = .01
REAL_EXECUTION_CONNECTED = False
WORKER_PATH = 'assets/development_sampling_full_cpu_worker_v1.py'
SELF_PATH = 'assets/development_sampling_full_supervisor_v1.py'
DEPENDENCIES = (
    dict(path='assets/development_condition_bank_supervisor_v1.py', bytes=19143,
         sha256='159ce480c01e8dac2b5512a71be6111638591f16e081e3354b1d17db9af3fbb4'),
    dict(path='utils/rollout_process_supervisor.py', bytes=34068,
         sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'),
    dict(path='assets/development_sampling_shared_metadata_v6.py', bytes=22453,
         sha256='ef8e8e2b2b3e0a8848f4da8d53cef1085487a4f12641dec56004499d88932009'),
    dict(path='assets/development_sampling_owned_clock_v1.py', bytes=24437,
         sha256='53f3cf9623a06741b50dbd75b719c82b0411db5f357629994a54aabea95546a0'),
    dict(path='assets/development_sampling_qpc_contract_v1.py', bytes=6952,
         sha256='2dde5e1b0ffdf6c25d41beff7accc7e7b54f90752596806ef6bae6f96ffdf0a4'),
    dict(path='assets/probe_development_sampling_owned_stop_v7.py', bytes=67635,
         sha256='36ce8caee7421babc34add946442338a8ee934ab825398e32269c2375f6e808d'))


class SupervisorError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise SupervisorError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def integer(value, low=0):
    require(type(value) is int and low <= value <= (1 << 63)-1, 'Exact nonnegative integer')
    return value


def validate_caps(value):
    require(type(value) is dict and canonical(value) == canonical(CAPS),
            'Only the independent immutable full 900/10000/resource caps')
    return copy.deepcopy(value)


def _contract():
    from assets import development_sampling_qpc_contract_v1 as qpc
    return qpc


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'Duplicate metadata key')
        result[key] = value
    return result


def strict_json(raw):
    require(type(raw) is str and len(raw.encode('utf8')) <= 16384, 'Bounded JSON environment')
    return json.loads(raw, object_pairs_hook=_pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(SupervisorError('Nonfinite JSON')))


def validate_binding(row):
    require(type(row) is dict and set(row) == {'path', 'bytes', 'sha256'}, 'Closed source binding')
    path = row['path']
    require(type(path) is str and path and ':' not in path and '\\' not in path
            and not path.startswith('/') and all(p not in ('', '.', '..') for p in path.split('/')),
            'Canonical relative source path')
    integer(row['bytes'])
    require(row['bytes'] <= 1 << 20 and type(row['sha256']) is str and len(row['sha256']) == 64
            and all(c in '0123456789abcdef' for c in row['sha256']), 'Bounded exact SHA256 binding')
    if row['bytes'] == 0:
        require(row['path'] == 'utils/__init__.py' and row['sha256'] == hashlib.sha256(b'').hexdigest(),
                'Only known empty model initializer is allowed')
    return row


def _plain(path, *, root=ROOT, exists=True):
    path, root = Path(path).absolute(), Path(root).absolute()
    require(path.is_relative_to(root) and path.resolve() == path, 'Resolved workspace path')
    for part in (path, *path.parents):
        if not part.exists():
            require(part == path and not exists, 'Existing plain ancestors')
            continue
        info = part.lstat()
        require(not part.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'No links or reparse ancestors')
    return path


def binding(path, *, root=ROOT):
    path = _plain(path, root=root)
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode), 'Regular source/artifact')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    after = path.lstat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Stable original file hash')
    return dict(path=path.relative_to(Path(root).absolute()).as_posix(), bytes=after.st_size,
                sha256=digest.hexdigest())


def capture_sources(source_manifest, worker_binding, *, root=ROOT):
    require(type(source_manifest) is list and 2 <= len(source_manifest) <= 256, 'Bounded source manifest list')
    for row in source_manifest:
        validate_binding(row)
    by_path = {row['path']: row for row in source_manifest}
    require(len(by_path) == len(source_manifest), 'Unique complete source paths')
    validate_binding(worker_binding)
    require(worker_binding['path'] == WORKER_PATH and by_path.get(WORKER_PATH) == worker_binding
            and SELF_PATH in by_path, 'Frozen supervisor and dedicated CPU worker must be bound')
    for expected in DEPENDENCIES:
        require(by_path.get(expected['path']) == expected, 'Every low-level helper frozen transitively')
    snapshots = []
    for expected in source_manifest:
        observed = binding(Path(root)/expected['path'], root=root)
        require(observed == expected, 'Source bytes differ before native launch')
        info = (Path(root)/expected['path']).lstat()
        snapshots.append(dict(**expected, device=info.st_dev, inode=info.st_ino,
            size=info.st_size, mtime_ns=info.st_mtime_ns))
    return snapshots


def recheck_sources(snapshot, *, root=ROOT):
    require(type(snapshot) is list and 0 < len(snapshot) <= 256, 'Bounded original source snapshots')
    for row in snapshot:
        path = Path(root)/row['path']
        info = _plain(path, root=root).lstat()
        require((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) ==
                (row['device'], row['inode'], row['size'], row['mtime_ns']),
                'Original source inode/time changed, including same-byte replacement')
        require(binding(path, root=root) == {k: row[k] for k in ('path', 'bytes', 'sha256')},
                'Original source bytes changed at final seal')
    return True


def _identity(value):
    require(type(value) is dict and set(value) == {'pid', 'create_time'}, 'Exact process identity')
    integer(value['pid'], 1)
    require(type(value['create_time']) is float and math.isfinite(value['create_time'])
            and value['create_time'] > 0, 'Exact finite birth float')
    return value


def validate_cpu_worker_context(environment, *, output, owner_observation, worker_observation, sample):
    """Pure custody join, invoked before worker process/metadata preparation."""
    require(type(environment) is dict and environment.get('DIFFSHEG_FULL_FIXTURE_ONLY') == '1'
            and environment.get('CUDA_VISIBLE_DEVICES') == '', 'Explicit hidden-device CPU fixture scope')
    require('DIFFSHEG_OWNER_STARTED_MONOTONIC' not in environment, 'No inherited monotonic origin')
    caps = validate_caps(strict_json(environment['DIFFSHEG_OWNER_CAPS_JSON']))
    descriptor = strict_json(environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
    _contract().validate_descriptor(descriptor)
    require(descriptor['wall_seconds'] == 900, 'Original full 900-second descriptor')
    _identity(owner_observation)
    require(type(worker_observation) is dict and set(worker_observation) in
            ({'pid', 'create_time', 'ppid', 'exe'},
             {'pid', 'create_time', 'ppid', 'exe', 'ancestor_chain'}),
            'Independently observed worker birth/exe/ppid/launcher chain')
    worker = {k: worker_observation[k] for k in ('pid', 'create_time')}
    _identity(worker)
    require(worker['create_time'] >= owner_observation['create_time'], 'Worker birth follows original owner')
    require(worker['pid'] != owner_observation['pid'] and type(worker_observation['ppid']) is int,
            'Separate exact worker PID/parent')
    require(type(worker_observation['exe']) is str and Path(worker_observation['exe']).is_absolute(),
            'Absolute current executable')
    chain = worker_observation.get('ancestor_chain', [])
    require(type(chain) is list and len(chain) <= 2, 'Bounded original redirector chain')
    if worker_observation['ppid'] == owner_observation['pid']:
        require(not chain or len(chain) == 1 and {k:chain[0][k] for k in ('pid','create_time')} == owner_observation,
                'Direct worker ancestry ends at original owner')
    else:
        require(len(chain) == 2 and all(type(row) is dict and set(row) ==
            {'pid','create_time','ppid','exe'} for row in chain), 'One explicit original launcher then owner')
        for row in chain:
            _identity({k:row[k] for k in ('pid','create_time')}); integer(row['ppid'],1)
            require(type(row['exe']) is str and Path(row['exe']).is_absolute(), 'Absolute captured ancestor executable')
        require(chain[0]['pid'] == worker_observation['ppid'] and chain[0]['ppid'] == owner_observation['pid']
            and {k:chain[1][k] for k in ('pid','create_time')} == owner_observation,
            'Exact live birth chain to original owner')
        require(worker['create_time'] >= chain[0]['create_time'] >= owner_observation['create_time'],
                'Exact birth ordering through original launcher')
        require(environment.get('DIFFSHEG_FULL_LAUNCH_EXE') == chain[0]['exe']
            and environment.get('DIFFSHEG_FULL_ACTUAL_EXE') == chain[1]['exe']
            and worker_observation['exe'] == chain[1]['exe'], 'Only explicit original venv redirector/base pair')
    require(environment['DIFFSHEG_OWNER_PID'] == str(owner_observation['pid'])
            and environment['DIFFSHEG_OWNER_CREATE_TIME'] == repr(owner_observation['create_time'])
            and descriptor['owner_pid'] == owner_observation['pid']
            and descriptor['owner_create_time'] == owner_observation['create_time']
            and descriptor['owner_nonce'] == environment['DIFFSHEG_OWNER_NONCE'], 'Exact owner descriptor environment')
    require(environment['DIFFSHEG_OWNER_OUTPUT_DIR'] == str(Path(output).absolute()), 'Exact original output scope')
    worker_binding = validate_binding(strict_json(environment['DIFFSHEG_FULL_WORKER_SOURCE_JSON']))
    require(worker_binding['path'] == WORKER_PATH, 'Dedicated fixed CPU worker source')
    now = _contract().require_domain(descriptor, sample)
    require(now < descriptor['owner_deadline_tick'], 'Worker entry before original deadline')
    return dict(owner=copy.deepcopy(owner_observation), worker=worker, nonce=descriptor['owner_nonce'],
                clock_descriptor=copy.deepcopy(descriptor), caps=caps, worker_binding=worker_binding,
                fixture_only=True, cpu_only=True, actual_authority=False)


def validate_resources(value, *, owner, worker, nonce, descriptor, previous=None):
    require(type(value) is dict and set(value) == {'schema','nonce','owner','worker','clock_descriptor',
        'sample','field_calls','cuda_allocated_bytes','worker_tree_rss_bytes','fixture_only','cpu_only'},
        'Closed full resource telemetry')
    require(value['schema'] == RESOURCE_SCHEMA and value['fixture_only'] is True and value['cpu_only'] is True,
            'Explicit CPU telemetry provenance')
    _identity(value['owner']); _identity(value['worker'])
    require(value['owner'] == owner and value['worker'] == worker and value['nonce'] == nonce
            and canonical(value['clock_descriptor']) == canonical(descriptor), 'Resource original custody join')
    now = _contract().require_domain(descriptor, value['sample'])
    for name in ('field_calls','cuda_allocated_bytes','worker_tree_rss_bytes'):
        integer(value[name])
    require(value['field_calls'] == 0 and value['cuda_allocated_bytes'] == 0, 'CPU fixture cannot claim model/CUDA')
    if previous is not None:
        require(now >= previous['sample']['tick'] and value['field_calls'] >= previous['field_calls'],
                'Raw resource clock and field ledger cannot regress')
    return copy.deepcopy(value)


def budget_reason(sample, descriptor, *, rss, encoded_bytes, resource=None):
    require(descriptor['wall_seconds'] == CAPS['wall_seconds'], 'Original full budget descriptor')
    now = _contract().require_domain(descriptor, sample)
    integer(rss); integer(encoded_bytes)
    if now >= descriptor['owner_deadline_tick']:
        return 'WALL_DEADLINE'
    if rss > CAPS['host_rss_bytes']:
        return 'OWNED_RSS_LIMIT'
    if encoded_bytes > CAPS['raw_export_bytes']-SEAL_RESERVE_BYTES:
        return 'ENCODED_EXPORT_LIMIT'
    if resource is not None:
        for name in ('field_calls','cuda_allocated_bytes','worker_tree_rss_bytes'):
            integer(resource[name])
        if resource['field_calls'] > CAPS['field_calls']:
            return 'FIELD_CALL_LIMIT'
        if resource['cuda_allocated_bytes'] > CAPS['cuda_allocated_bytes']:
            return 'CUDA_ALLOCATED_LIMIT'
        if resource['worker_tree_rss_bytes'] > CAPS['host_rss_bytes']:
            return 'OWNED_RSS_LIMIT'
    return None


def validate_native_tree(ledger, *, original, owner, launch_exe, actual_exe,
                         command, worker=None, require_complete=False, descriptor=None):
    """Two processes, or exactly four when venv redirectors are present.

    Validate partial live observations during startup. STOP requires the entire
    fixed worker/child role chain and the claim PID at its actual worker role.
    Arbitrary same-executable descendants do not satisfy this chain.
    """
    require(type(ledger) is dict and type(require_complete) is bool, 'Typed native CPU tree')
    require(type(command) is list and len(command)==4 and command[1]=='-B'
            and command[3]=='--cpu-worker', 'Exact fixed worker command')
    normalize=lambda path:str(Path(path).absolute()).casefold()
    redirector=normalize(launch_exe)!=normalize(actual_exe)
    max_members=4 if redirector else 2
    require(len(ledger)<=max_members and original['pid'] in ledger,'Bounded fixed native role tree')
    roots=[row for row in ledger.values() if row['pid']==original['pid']]
    require(len(roots)==1,'Original Popen unique root')
    roles={}
    for row in ledger.values():
        _identity({k:row[k] for k in ('pid','create_time')});integer(row['ppid'],1)
        parent=owner if row['pid']==original['pid'] else ledger.get(row['ppid'])
        require(parent is not None and row['create_time'] >= parent['create_time'],
                'Each original native role birth follows its parent')
        if descriptor is not None:
            _contract().require_domain(descriptor,row['first_observed_sample'])
            require(row['first_observed_sample']['tick']>=original['first_observed_sample']['tick'],
                    'Every observed native role sampled after original suspended birth')
        argv=row.get('cmdline')
        require(type(argv) is list and len(argv)==4 and argv[1:3]==command[1:3]
                and normalize(argv[0]) in (normalize(launch_exe),normalize(actual_exe)),
                'Exact fixed executable/source command for every native role')
        if row['pid']==original['pid']:
            require(row['create_time']==original['create_time'] and row['ppid']==owner['pid']
                    and normalize(row['exe'])==normalize(launch_exe) and argv[3]=='--cpu-worker',
                    'Original worker launcher birth/parent/executable')
            role='worker_launcher' if redirector else 'actual_worker'
        elif redirector and row['ppid']==original['pid']:
            require(normalize(row['exe'])==normalize(actual_exe) and argv[3]=='--cpu-worker',
                    'Original redirector has exactly its actual worker')
            role='actual_worker'
        else:
            parent=ledger.get(row['ppid'])
            require(parent is not None and argv[3]=='--cpu-child','Only fixed child role descendants')
            parent_argv=parent.get('cmdline',[])
            if len(parent_argv)==4 and parent_argv[3]=='--cpu-worker':
                require(normalize(parent['exe'])==normalize(actual_exe)
                        and normalize(row['exe'])==normalize(launch_exe),
                        'Actual worker owns exact child launcher')
                role='child_launcher' if redirector else 'actual_child'
            else:
                require(redirector and len(parent_argv)==4 and parent_argv[3]=='--cpu-child'
                        and normalize(parent['exe'])==normalize(launch_exe)
                        and normalize(row['exe'])==normalize(actual_exe),
                        'Exact child redirector owns actual child')
                role='actual_child'
        require(role not in roles,'One unique live birth per fixed native role')
        roles[role]=row
    if worker is not None:
        _identity(worker)
        require('actual_worker' in roles and worker=={k:roles['actual_worker'][k] for k in ('pid','create_time')},
                'Claim belongs to actual worker behind original handle')
    if require_complete:
        require(len(roles)==max_members and worker is not None and 'actual_child' in roles,
                'STOP requires complete actual worker and actual child custody')
    return {name:dict(pid=row['pid'],create_time=row['create_time']) for name,row in roles.items()}


class FailureLedger:
    """STOP remains the primary decision; cleanup/publication errors are secondary."""
    def __init__(self):
        self.primary = None
        self.secondary = []

    def record(self, label, error):
        row = dict(label=label, failure_type=type(error).__name__, message=str(error))
        for name in ('owned_clock_native_receipt','owned_clock_receipt','owned_clock_cleanup_receipt'):
            if hasattr(error, name):
                row[name] = copy.deepcopy(getattr(error, name))
        if self.primary is None:
            self.primary = row
        else:
            self.secondary.append(row)
        return row


def _write_exclusive(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    require(len(raw) <= SEAL_RESERVE_BYTES, 'One parent publication within reserved seal bytes')
    with Path(path).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return len(raw)


def close_native_job_handle(job):
    """Check the actual CloseHandle result before clearing wrapper custody."""
    if job.handle is not None:
        original = job.handle
        require(bool(job.kernel.CloseHandle(original)), 'Native CloseHandle returned failure')
        job.handle = None
        job.native_close_verified = True
    return getattr(job, 'native_close_verified', False)


def cleanup_full_owned(*, owned, process, job, ledger, username, helpers,
                       descriptor, stop_sample, sample_reader, failures):
    """The original handle remains entrusted to the frozen unconditional cleanup.

    Do not manufacture a cleanup origin if native sample acquisition failed.
    The primary decision is recorded by the caller before this function.
    """
    result = owned.cleanup_qpc(process, job, ledger, username, helpers,
        descriptor=descriptor, stop_sample=stop_sample, sample_reader=sample_reader)
    for error in result['cleanup_errors']:
        failures.record('cleanup:'+error['label'], SupervisorError(canonical(error['failure_facts'])))
    return result


def execute_real_job(capability, *args, **kwargs):
    """Admission refusal is before any native clock, process, source or GPU I/O."""
    from assets.development_sampling_job_admission_v1 import require_job_capability
    require_job_capability(capability)
    require(REAL_EXECUTION_CONNECTED, 'Reviewed concrete full-job dispatch is not connected')
    raise SupervisorError('No actual native dispatcher has been connected')


def _seal(capture, output, *, shared, sample_reader, original_sources, root):
    supervisor = capture['supervisor']
    descriptor = supervisor['clock_descriptor']
    cleanup_descriptor = supervisor['cleanup_descriptor']
    def check():
        sample = sample_reader()
        tick = _contract().require_domain(descriptor, sample)
        require(cleanup_descriptor is not None and tick <= cleanup_descriptor['cleanup_deadline_tick'],
                'Publication stays in original STOP plus fixed cleanup interval')
        return sample
    check()
    recheck_sources(original_sources, root=root)
    check()
    before = shared.encoded_bytes_snapshot(output)
    supervisor['final_sample'] = check()
    sample_reader.record_critical(supervisor['final_sample'])
    supervisor['native_clock_receipts'] = copy.deepcopy(sample_reader.critical_receipts)
    supervisor['native_sample_count'] = sample_reader.sample_count()
    supervisor['final_sample_scope'] = 'PRE_CAPTURE_EXCLUSIVE_PUBLICATION; separate seal binds postcheck'
    supervisor['aggregate_encoded_bytes'] = before
    for _ in range(12):
        raw = (json.dumps(capture, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
        expected = before+len(raw)
        if expected == supervisor['aggregate_encoded_bytes']:
            break
        supervisor['aggregate_encoded_bytes'] = expected
    else:
        raise SupervisorError('Bounded parent byte-count fixed point')
    require(len(raw) <= SEAL_RESERVE_BYTES//2 and expected <= CAPS['raw_export_bytes'],
            'Capture and outer seal jointly fit reserved export')
    _write_exclusive(output/'native_capture.json', capture)
    post_sample = check()
    sample_reader.record_critical(post_sample)
    require(shared.encoded_bytes_snapshot(output) == expected, 'Exact encoded bytes after exclusive capture')
    recheck_sources(original_sources, root=root)
    final_sample = check()
    sample_reader.record_critical(final_sample)
    seal = dict(schema='development_sampling_full_native_outer_seal_v1', fixture_only=True,
        native_capture=binding(output/'native_capture.json', root=root),
        clock_descriptor=copy.deepcopy(descriptor), capture_postcheck_sample=post_sample,
        final_sample=final_sample, original_sources_unchanged=True, actual_authority=False,
        native_clock_receipts=copy.deepcopy(sample_reader.critical_receipts),
        native_sample_count=sample_reader.sample_count(),
        automatic_retries=0, budget_extension=False,
        seal_scope='Final sample precedes this exclusive outer seal; caller separately binds final outcome')
    _write_exclusive(output/'native_outer_seal.json', seal)
    check()
    require(shared.encoded_bytes_snapshot(output) <= CAPS['raw_export_bytes'], 'Final aggregate export cap')
    return capture


def run_cpu_native_rehearsal(output_dir, *, source_manifest, worker_binding,
                             stop_after_milliseconds=2000, root=ROOT):
    """Explicit one-CPU-worker native custody rehearsal, never an actual proof.

    No task retries. The exact 2s trigger is independent of the original 900s
    owner deadline. Cleanup always kills an unassigned original Popen handle,
    hard-stops and closes its Job, even on missing native decision tick.
    """
    require(type(stop_after_milliseconds) is int and stop_after_milliseconds == 2000,
            'One fixed two-second CPU STOP rehearsal; no arbitrary full execution')
    require(os.name == 'nt', 'Native Windows-only rehearsal; no clock fallback')
    validate_caps(CAPS)
    qpc = _contract()
    clock = qpc.clock_module(root=root)
    native = clock.NativeQPC()
    last_sample = None
    native_receipts = []
    native_count = 0
    native_failure = None
    def sample_reader():
        nonlocal last_sample, native_count, native_failure
        try:
            value = native.sample()
        except BaseException as error:
            if native_failure is None:
                native_failure = copy.deepcopy(getattr(error, 'owned_clock_native_receipt',
                    dict(status='FAILED_WITHOUT_VALID_SAMPLE', failure_type=type(error).__name__)))
            raise
        last_sample = copy.deepcopy(value)
        native_count += 1
        return value
    def record_critical(sample):
        require(sample == last_sample and len(native_receipts) < 64, 'Latest bounded native attestation')
        native_receipts.append(copy.deepcopy(native.last_receipt))
    sample_reader.record_critical = record_critical
    sample_reader.critical_receipts = native_receipts
    sample_reader.sample_count = lambda: native_count
    start = sample_reader()
    record_critical(start)
    import psutil
    import subprocess
    import time
    import uuid
    owner_process = psutil.Process(os.getpid())
    owner = dict(pid=owner_process.pid, create_time=float(owner_process.create_time()))
    owner_full = dict(**owner, exe=owner_process.exe(), ppid=owner_process.ppid())
    username = owner_process.username()
    nonce = uuid.uuid4().hex
    descriptor = clock.make_descriptor(start, owner_nonce=nonce, owner_pid=owner['pid'],
        owner_create_time=owner['create_time'], wall_seconds=900)
    output = None
    owned = None
    shared = None
    external_stop_snapshot = None
    def stopped():
        nonlocal external_stop_snapshot
        if output is None or owned is None:
            return False
        path=output/'stop_requested.json'
        result=owned.read_owned_stop(path,descriptor)
        require(type(result) is bool,'Typed direct owned STOP')
        if not result:
            return False
        raw=shared.read_bytes(path,maximum=16384)
        record=shared.parse_json_bytes(raw,maximum=16384)
        require(owned.read_owned_stop(path,descriptor) is True,'Same exact STOP remains authoritative')
        decision=sample_reader()
        qpc.require_domain(descriptor,decision)
        require(record['execution_stop_sample']['tick'] <= decision['tick'],'No future owned STOP request')
        external_stop_snapshot=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
            raw_utf8=raw.decode('utf8'),record=record,decision_sample=copy.deepcopy(decision))
        return True
    guard = clock.Guard(descriptor, sample_reader=sample_reader, owned_stop_reader=stopped)
    output = guard.guarded_action('full:output_scope', lambda: _plain(output_dir, root=root, exists=False))
    require(output.is_relative_to(Path(root).absolute()/'logs') and output.parent.is_dir(), 'Existing logs parent')
    def prepare():
        if output.exists():
            require(output.is_dir() and not any(output.iterdir()), 'Fresh empty owned output')
        else:
            output.mkdir(exist_ok=False)
    guard.guarded_action('full:prepare_output', prepare)
    sources = guard.guarded_action('full:bind_complete_sources',
        lambda: capture_sources(source_manifest, worker_binding, root=root))
    def load(index):
        return guard.guarded_action('full:load:'+DEPENDENCIES[index]['path'],
            lambda: qpc.load_bound_module(DEPENDENCIES[index], root=root))
    helpers, jobs, shared, owned = load(0), load(1), load(2), load(5)
    def environment():
        env = owned.worker_environment(owner, nonce, descriptor, time.time(), output, CAPS, cpu_only=True)
        env['DIFFSHEG_FULL_FIXTURE_ONLY'] = '1'
        env['DIFFSHEG_FULL_WORKER_SOURCE_JSON'] = canonical(worker_binding)
        env['DIFFSHEG_FULL_MANIFEST_JSON'] = canonical(source_manifest)
        env['DIFFSHEG_FULL_LAUNCH_EXE'] = str(Path(sys.executable).absolute())
        env['DIFFSHEG_FULL_ACTUAL_EXE'] = str(Path(owner_full['exe']).absolute())
        env['DIFFSHEG_FULL_ORIGINAL_IDENTITY_PATH'] = str(output/'original_popen_identity.json')
        return env
    env = guard.guarded_action('full:environment', environment)
    command = [sys.executable, '-B', str(Path(root)/WORKER_PATH), '--cpu-worker']
    process = job = None
    ledger = {}
    failures = FailureLedger()
    operations = {key: dict(entered=False, returned=False) for key in
        ('job_create','process_launch','original_birth_observation','attach_and_resume')}
    worker = resources = stop_sample = None
    original_popen_identity = None
    original_worker_identity = None
    worker_role = None
    roles = None
    reason = None
    peak = 0
    cleanup = None
    stdout_path, stderr_path = output/'worker_stdout.log', output/'worker_stderr.log'
    class CheckedWindowsJob(jobs._WindowsJob):
        def __init__(self):
            self.native_close_verified = False
            super().__init__()
        def close(self):
            return close_native_job_handle(self)
    try:
        guard.check('full:before_logs')
        with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
            guard.check('full:after_logs')
            operations['job_create']['entered'] = True
            job = CheckedWindowsJob()
            operations['job_create']['returned'] = True
            guard.check('full:job_created')
            operations['process_launch']['entered'] = True
            process = subprocess.Popen(command, shell=False, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, env=env, creationflags=0x08000000|0x00000004)
            operations['process_launch']['returned'] = True
            guard.check('full:suspended_created')
            operations['original_birth_observation']['entered'] = True
            observed = owned._capture_original_popen(process, ledger, helpers, sample_reader, descriptor)
            operations['original_birth_observation']['returned'] = True
            original_popen_identity = copy.deepcopy(ledger[process.pid])
            require(ledger[process.pid]['ppid'] == owner['pid']
                    and Path(ledger[process.pid]['exe']).resolve() == Path(sys.executable).resolve(),
                    'Original suspended child exact parent/executable')
            require(helpers.psutil.Process(process.pid).cmdline() == command,
                    'Original suspended child exact fixed CPU command line')
            guard.guarded_action('full:original_handle_publication',
                lambda: _write_exclusive(output/'original_popen_identity.json', dict(
                    schema='development_sampling_full_original_popen_identity_v1', fixture_only=True,
                    nonce=nonce, owner=owner, clock_descriptor=descriptor,
                    original_popen_identity=original_popen_identity)))
            guard.check('full:before_attach_resume')
            operations['attach_and_resume']['entered'] = True
            job.attach_and_resume(process)
            operations['attach_and_resume']['returned'] = True
            guard.check('full:after_attach_resume')
            while True:
                guard.check('full:poll')
                code = process.poll()
                live, zombies, rss, count = owned.collect_native_members_qpc(job, ledger,
                    username, helpers, sample_reader, descriptor)
                peak = max(peak, rss)
                for row in ledger.values():
                    allowed_exe={str(Path(sys.executable).resolve()).casefold(),
                                 str(Path(owner_full['exe']).resolve()).casefold()}
                    require(str(Path(row['exe']).resolve()).casefold() in allowed_exe,
                            'Every CPU descendant uses the exact original launch/base pair')
                    require(row['ppid'] == owner['pid'] if row['pid'] == process.pid else row['ppid'] in ledger,
                            'Every native descendant captured with owned parent')
                    descendant = helpers.psutil.Process(row['pid'])
                    argv=descendant.cmdline()
                    require(descendant.create_time() == row['create_time'] and type(argv) is list and len(argv)==4
                            and str(Path(argv[0]).resolve()).casefold() in allowed_exe
                            and argv[1:3]==['-B',str(Path(root)/WORKER_PATH)]
                            and argv[3] in ('--cpu-worker','--cpu-child')
                            and (row['pid'] != process.pid or argv[3]=='--cpu-worker'),
                            'Every CPU descendant exact fixed source command line')
                    row['cmdline']=argv
                validate_native_tree(ledger,original=original_popen_identity,owner=owner,
                    launch_exe=sys.executable,actual_exe=owner_full['exe'],command=command,
                    worker=worker,descriptor=descriptor)
                guard.check('full:members_returned')
                candidate = guard.guarded_action('full:claim',
                    lambda: owned._claim_from_stdout(stdout_path, owner, nonce, ledger))
                require(worker is None or candidate == worker, 'Original worker custody claim cannot change')
                worker = candidate
                if worker is not None and original_worker_identity is None:
                    row=ledger[worker['pid']]
                    original_worker_identity={key:copy.deepcopy(row[key]) for key in
                        ('pid','create_time','exe','ppid','first_observed_sample','ownership')}
                    if worker['pid']==original_popen_identity['pid']:
                        worker_role='ORIGINAL_POPEN'
                        original_worker_identity=copy.deepcopy(original_popen_identity)
                    else:
                        require(row['ppid']==original_popen_identity['pid'] and
                            row['create_time']>=original_popen_identity['create_time'],
                            'Actual venv worker is the same original launcher child birth')
                        worker_role='VENV_REDIRECTOR_CHILD'
                resource_path = output/'worker_resources.json'
                if guard.guarded_action('full:resource_presence', resource_path.exists):
                    require(worker is not None, 'Resources require independently captured worker')
                    candidate = guard.guarded_action('full:resource_read',
                        lambda: shared.read_json(resource_path, maximum=16384))
                    resources = validate_resources(candidate, owner=owner, worker=worker, nonce=nonce,
                        descriptor=descriptor, previous=resources)
                encoded = guard.guarded_action('full:export', lambda: shared.encoded_bytes_snapshot(output))
                now = sample_reader()
                reason = budget_reason(now, descriptor, rss=rss, encoded_bytes=encoded, resource=resources)
                if reason:
                    stop_sample = now
                    failures.record('execution:'+reason, SupervisorError(reason))
                    break
                if code is not None:
                    stop_sample = now
                    reason = 'CPU_WORKER_EXITED_BEFORE_EXPECTED_STOP'
                    failures.record('execution:'+reason, SupervisorError(reason))
                    break
                if 1000*(now['tick']-descriptor['owner_start_tick']) >= 2000*descriptor['frequency_hz']:
                    require(worker is not None and resources is not None,
                            'Fixed STOP requires live worker identity and CPU resource telemetry')
                    roles=validate_native_tree(ledger,original=original_popen_identity,owner=owner,
                        launch_exe=sys.executable,actual_exe=owner_full['exe'],command=command,
                        worker=worker,require_complete=True,descriptor=descriptor)
                    require(count==len(roles) and len(live)==len(roles) and not zombies,
                            'All fixed CPU role births are alive inside native Job at STOP')
                    stop_sample = now
                    reason = 'OWNED_STOP_REQUESTED'
                    failures.record('execution:'+reason, SupervisorError(reason))
                    _write_exclusive(output/'stop_requested.json', dict(
                        schema='development_sampling_owned_qpc_stop_requested_v1', nonce=nonce,
                        owner_pid=owner['pid'], clock_descriptor=descriptor, execution_stop_sample=now,
                        reason=reason, automatic_retries=0, budget_extension=False))
                    break
                remaining = descriptor['owner_deadline_tick']-now['tick']
                time.sleep(min(POLL_SECONDS, remaining/descriptor['frequency_hz']))
    except BaseException as error:
        failures.record('supervision', error)
        if native_failure is not None:
            stop_sample = None
            reason = reason or 'NATIVE_CLOCK_FAILURE_NO_DECISION_TICK'
        else:
            stop_sample = last_sample
            if external_stop_snapshot is not None:
                stop_sample=external_stop_snapshot['decision_sample']
                reason='OWNED_STOP_REQUESTED'
            else:
                reason=reason or 'SUPERVISION_OR_LAUNCH_ERROR'
    finally:
        if stop_sample is not None:
            try:
                record_critical(stop_sample)
            except BaseException as error:
                failures.record('stop_attestation', error)
        cleanup = cleanup_full_owned(owned=owned, process=process, job=job, ledger=ledger,
            username=username, helpers=helpers, descriptor=descriptor, stop_sample=stop_sample,
            sample_reader=sample_reader, failures=failures)
    execution_ticks = None if stop_sample is None else stop_sample['tick']-descriptor['owner_start_tick']
    code = process.poll() if process is not None else None
    supervisor = dict(nonce=nonce, owner=owner, original_owner_identity=owner_full, worker=worker,
        original_popen_identity=original_popen_identity,
        original_worker_identity=original_worker_identity,worker_role=worker_role,
        native_roles_at_stop=roles,
        owned_identities=[dict(pid=r['pid'],create_time=r['create_time']) for r in ledger.values()],
        native_member_observations=copy.deepcopy(list(ledger.values())), native_containment='WINDOWS_JOB',
        platform='windows', **cleanup, completed=False, worker_returncode=code,
        worker_returncode_scope='ORIGINAL_POPEN_HANDLE; actual worker exit separately observed by birth and Job empty',
        original_worker_returncode=None,
        original_handle_returncode=code, job_handle_closed=bool(job is not None and
            job.handle is None and job.native_close_verified),
        stop_reason=reason, clock_descriptor=descriptor, execution_stop_sample=stop_sample,
        execution_elapsed_ticks=execution_ticks,
        elapsed_ticks=None if execution_ticks is None or cleanup['cleanup_elapsed_ticks'] is None else
            execution_ticks+cleanup['cleanup_elapsed_ticks'],
        native_clock_verified=native_failure is None and stop_sample is not None
            and cleanup['cleanup_end_sample'] is not None,
        native_clock_receipts=copy.deepcopy(native_receipts), native_sample_count=native_count,
        native_attestation_scope='CRITICAL_ENDPOINTS_AND_FIRST_OWNERSHIP',
        resource_caps=copy.deepcopy(CAPS), observed_worker_tree_peak_rss_bytes=peak,
        aggregate_encoded_bytes=0, owned_resource_operations=operations,
        primary_failure=failures.primary, secondary_failures=failures.secondary,
        automatic_retries=0, budget_extension=False)
    supervisor['clock_failure'] = native_failure or cleanup['clock_failure']
    supervisor['authoritative_stop_observation'] = external_stop_snapshot
    capture = dict(schema=SCHEMA, fixture_only=True, cpu_only=True, supervisor=supervisor,
        source_bindings=copy.deepcopy(source_manifest), original_file_snapshot=sources,
        raw_log_bindings=[],worker_artifact_bindings=[],
        command=command, command_sha256=hashlib.sha256(canonical(command).encode('utf8')).hexdigest(),
        launch_count=int(process is not None), actual_gpu_launches=0, actual_full_reference_runs=0,
        actual_full_timing_runs=0, model_calls=0, cuda_calls=0, arrays_decoded=False,
        worker_resources=resources, failed_window_status='UNKNOWN', cpu_stop_trigger_milliseconds=2000,
        resource_enforcement='NATIVE_JOB_CUSTODY_PLUS_POLLING; no OS hard RSS claim',
        source_unchanged=False, actual_authority=False,
        gpu_evidence_admitted=False, sampling_dispatched=False, training_authorized=False,
        automatic_retries=0, budget_extension=False)
    try:
        capture['raw_log_bindings']=[binding(p,root=root) for p in (stdout_path,stderr_path) if p.is_file()]
        capture['worker_artifact_bindings']=[binding(p,root=root) for p in sorted(output.rglob('*'))
            if p.is_file() and p not in (stdout_path,stderr_path)]
        capture['source_unchanged']=recheck_sources(sources,root=root)
        require(supervisor['cleanup_verified'] and supervisor['job_handle_closed'],
                'Native CPU rehearsal cleanup unverified; raw partial output retained')
        return _seal(capture, output, shared=shared, sample_reader=sample_reader,
                     original_sources=sources, root=root)
    except BaseException as error:
        failures.record('final_capture_or_publication',error)
        supervisor['primary_failure']=copy.deepcopy(failures.primary)
        supervisor['secondary_failures']=copy.deepcopy(failures.secondary)
        error.full_native_capture=copy.deepcopy(capture)
        raise


def describe():
    return dict(schema=SCHEMA, status='CPU_NATIVE_FULL_CAPS_PREPARATION_ONLY',
        resource_caps=copy.deepcopy(CAPS), parent_seal_reservation_bytes=SEAL_RESERVE_BYTES,
        actual_entry_connected=False, actual_gpu_launches=0, model_calls=0, cuda_calls=0,
        sampling_dispatched=False, training_authorized=False)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args not in ([], ['--describe']):
        print(canonical(dict(status='REJECTED_ACTUAL_ENTRY_NOT_CONNECTED', actual_gpu_launches=0)))
        return 2
    print(canonical(describe()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
