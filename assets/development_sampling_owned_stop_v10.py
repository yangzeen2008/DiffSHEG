"""Source-prepared owner STOP issuer and metadata-only outer consumer.

Description/import performs no I/O or native work. Only an exact live canonical
NativeJob and its original held Popen can issue the five-field actor STOP.
The consumer validates evidence, never grants execution or cleanup authority.
Neither helper activates frozen actors or replaces their original hard stop.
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
import sys
import weakref

ROOT = Path(__file__).absolute().parents[1]
SOURCE = 'assets/development_sampling_owned_stop_v10.py'
STOP_SCHEMA = 'e200_native_model_init_stop_v1'
SCHEMA = 'development_sampling_owned_stop_v2'
NATIVE_NAMESPACE = 'logs/e247_native_entry_candidate_20261013'
INTENT_SCHEMA = 'e229_owner_stop_intent_v1'
INTENT_NAME = 'owner_stop_intent_v1.json'
CONTEXT_SCHEMA = 'e200_original_native_model_init_context_v1'
STOP_KEYS = {'schema', 'owner_nonce', 'owner_pid', 'owner_native_create_time_100ns', 'stop'}
OWNER_KEYS = {'pid', 'create_time', 'executable', 'parent_pid', 'native_create_time_100ns'}
CONTEXT_KEYS = {'schema', 'descriptor', 'owner', 'worker', 'command', 'job_name',
                'query_handle', 'source_bindings', 'source_snapshot', 'runtime_profile',
                'runtime_snapshot', 'caps'}
MAX_STOP_BYTES = 2048
MAX_REQUEST_BYTES = 2 << 20
EXPORT_CAP = 32 << 20
SEAL_RESERVE = 1 << 20
_ISSUANCE_ATTEMPTS = weakref.WeakKeyDictionary()
_CONSUMPTIONS = {}
_INTENT_ATTEMPTS = set()
_INTENT_CONSUMPTIONS = weakref.WeakKeyDictionary()


class OwnedStopError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise OwnedStopError(message)


def _process_identity(value):
    require(type(value) is dict and set(value) == OWNER_KEYS, 'Closed original owner identity')
    require(all(type(value[k]) is int and value[k] > 0
                for k in ('pid', 'parent_pid', 'native_create_time_100ns')),
            'Exact positive PID, parent PID and native birth; bool is forbidden')
    require(type(value['create_time']) is float and math.isfinite(value['create_time'])
            and value['create_time'] > 0 and type(value['executable']) is str
            and bool(value['executable']), 'Original finite process birth and image')


def _owner(value, descriptor):
    from assets import development_sampling_qpc_contract_v1 as qpc
    qpc.validate_descriptor(descriptor)
    require(descriptor['wall_seconds'] == 900, 'Original 900-second owner descriptor')
    _process_identity(value)
    require(value['pid'] == descriptor['owner_pid']
            and value['create_time'] == descriptor['owner_create_time'],
            'Owner identity must join the original descriptor')


def validate_stop_payload(value, *, descriptor, owner):
    """Pure five-field contract; even a valid payload is not native authority."""
    _owner(owner, descriptor)
    require(type(value) is dict and set(value) == STOP_KEYS, 'Closed five-field STOP')
    require(type(value['schema']) is str and value['schema'] == STOP_SCHEMA
            and type(value['owner_nonce']) is str
            and value['owner_nonce'] == descriptor['owner_nonce'], 'Original STOP schema and nonce')
    require(type(value['owner_pid']) is int and value['owner_pid'] == owner['pid']
            and type(value['owner_native_create_time_100ns']) is int
            and value['owner_native_create_time_100ns'] == owner['native_create_time_100ns']
            and value['stop'] is True, 'Exact owner PID/native birth and True STOP')
    return copy.deepcopy(value)


def _strict_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_REQUEST_BYTES, 'Bounded metadata bytes')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate metadata key')
            result[key] = value
        return result
    def constant(unused):
        raise OwnedStopError('Nonfinite metadata is forbidden')
    return json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_constant=constant)


def consume_stop_payload(raw, *, descriptor, owner):
    """Pure outer reader helper; caller still owns fresh process/context checks."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_STOP_BYTES, 'Small raw STOP only')
    value = validate_stop_payload(_strict_json(raw), descriptor=descriptor, owner=owner)
    return dict(schema=SCHEMA, status='OWNER_BOUND_STOP_METADATA_VALID', value=value,
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                metadata_only=True, native_authority_issued=False, cleanup_authority_issued=False,
                original_owner_extended=False, automatic_retries=0)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain_directory(path):
    for member in (path, *path.parents):
        info = member.lstat()
        require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
                and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain directory ancestry')


def _namespace(namespace, root):
    require(Path(root).absolute() == ROOT and type(namespace) is str
            and namespace == NATIVE_NAMESPACE
            and re.fullmatch(r'logs/[A-Za-z0-9_/-]+', namespace) is not None
            and all(part not in ('', '.', '..') for part in namespace.split('/')),
            'Explicit confined existing logs namespace under canonical workspace')
    directory = ROOT / namespace
    _plain_directory(directory)
    return directory


def _intent_context(context):
    require(type(context) is dict and set(context) == CONTEXT_KEYS
        and context['schema'] == CONTEXT_SCHEMA, 'Closed current original actor context')
    _owner(context['owner'], context['descriptor'])
    _process_identity(context['worker'])
    require(context['worker']['parent_pid'] == context['owner']['pid']
        and context['worker']['pid'] != context['owner']['pid']
        and context['job_name'] == 'DUPLICATED_ORIGINAL_JOB_' + context['descriptor']['owner_nonce'],
        'Original direct worker and descriptor Job name')


def _intent_payload(context, request_binding):
    _intent_context(context)
    require(type(request_binding) is dict and set(request_binding) == {'path','bytes','sha256'}
        and request_binding['path'] == NATIVE_NAMESPACE + '/request_v1.json'
        and type(request_binding['bytes']) is int and 0 < request_binding['bytes'] <= MAX_REQUEST_BYTES
        and type(request_binding['sha256']) is str
        and re.fullmatch('[0-9a-f]{64}', request_binding['sha256']) is not None,
        'Fixed original request metadata raw binding')
    return dict(schema=INTENT_SCHEMA, owner_nonce=context['descriptor']['owner_nonce'],
        owner_pid=context['owner']['pid'], owner_native_create_time_100ns=context['owner']['native_create_time_100ns'],
        stop=True, request_binding=copy.deepcopy(request_binding), metadata_intent_only=True)


def _validate_intent(value, context, request_binding):
    expected = _intent_payload(context, request_binding)
    require(type(value) is dict and set(value) == set(expected), 'Closed owner STOP intent')
    for key, item in expected.items():
        require(type(value[key]) is type(item) and value[key] == item,
            'Typed original owner STOP intent field ' + key)
    # Equality alone allows bool/int inside a nested dictionary.
    require(all(type(value['request_binding'][key]) is type(item)
        for key,item in request_binding.items()), 'Exact nested request binding value types')
    return copy.deepcopy(value)


def write_owner_stop_intent(context, namespace, *, check, root=ROOT):
    """Publish cancellation metadata after the caller's original fresh checks.

    check must be the outer actor's original QPC/source/held-parent guard. This
    function takes no inner Job token and issues no Native or cleanup authority.
    A request payload is never a resource owner or permission to start a worker.
    """
    require(callable(check), 'Explicit original outer caller guard required')
    _intent_context(context)
    key = (namespace, context['descriptor']['owner_nonce'], context['owner']['pid'],
        context['owner']['native_create_time_100ns'])
    require(key not in _INTENT_ATTEMPTS, 'One owner intent publication attempt including failures')
    _INTENT_ATTEMPTS.add(key)
    facts = dict(metadata_intent_only=True, accepted=False, original_owner_extended=False,
        native_authority_issued=False, cleanup_authority_issued=False, automatic_retries=0)
    try:
        check()
        directory = _namespace(namespace, root)
        request = _read_raw(directory / 'request_v1.json', MAX_REQUEST_BYTES)
        require(_strict_json(request['raw']) == context, 'Intent joins original request context')
        request_binding = dict(path=namespace+'/request_v1.json', bytes=len(request['raw']),
            sha256=hashlib.sha256(request['raw']).hexdigest())
        value = _intent_payload(context, request_binding)
        raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')
        pending, final = directory / 'owner_stop_intent.pending.json', directory / INTENT_NAME
        def absent():
            try: final.lstat()
            except FileNotFoundError: return True
            return False
        from assets import development_sampling_export_size_v2 as export
        facts['publication'] = _publish_once(raw, check=check, operations=dict(final_absent=absent,
            export_bytes=lambda:export.export_bytes(directory),
            write_pending=lambda data:_write_pending(pending,data),
            read_pending=lambda:_read_raw(pending,MAX_STOP_BYTES),
            rename=lambda:_rename_nonreplace(pending,final), read_final=lambda:_read_raw(final,MAX_STOP_BYTES)))
        facts.update(accepted=True, schema=SCHEMA, status='OWNER_STOP_INTENT_METADATA_PUBLISHED',
            binding=dict(path=namespace+'/'+INTENT_NAME,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
            request_binding=request_binding)
        return facts
    except BaseException as error:
        try: error.owned_stop_intent_observation = facts
        except BaseException: pass
        raise


def issue_if_requested(job, original_popen, context, *, namespace, root=ROOT):
    """Only the real inner owner can turn an observed intent into actor STOP.

    An absent intent returns None. Metadata joins precede issuance; issuance then
    repeats all original live owner/Job/Popen/QPC checks. Expiry never renews a
    budget and must lead the caller to its independent original cleanup body.
    """
    from assets import development_sampling_native_custody_v4 as native
    record = native._job(job)
    require(namespace == NATIVE_NAMESPACE and record['process'] is original_popen
        and record['descriptor']['owner_pid'] == os.getpid(), 'Real current inner owner and held worker only')
    _intent_context(context)
    require(record['descriptor'] == context['descriptor'], 'Intent original owner descriptor join')
    directory = _namespace(namespace, root)
    try: (directory / INTENT_NAME).lstat()
    except FileNotFoundError: return None
    require(job not in _INTENT_CONSUMPTIONS, 'One original observed intent consumption including failures')
    _INTENT_CONSUMPTIONS[job] = True
    facts = dict(metadata_intent_only=True, intent_accepted=False, STOP_issued=False,
        native_authority_issued=False, cleanup_authority_issued=False, original_owner_extended=False)
    try:
        intent = _read_raw(directory / INTENT_NAME, MAX_STOP_BYTES)
        request = _read_raw(directory / 'request_v1.json', MAX_REQUEST_BYTES)
        require(_strict_json(request['raw']) == context, 'Original current request before owner intent issuance')
        request_binding = dict(path=namespace+'/request_v1.json',bytes=len(request['raw']),
            sha256=hashlib.sha256(request['raw']).hexdigest())
        _validate_intent(_strict_json(intent['raw']), context, request_binding)
        facts['intent_accepted'] = True
        issued = issue_owned_stop(job, original_popen, context, namespace=namespace, root=root)
        facts.update(STOP_issued=True, issuance=issued,
            intent_binding=dict(path=namespace+'/'+INTENT_NAME,bytes=len(intent['raw']),
                sha256=hashlib.sha256(intent['raw']).hexdigest()))
        return facts
    except BaseException as error:
        try: error.owned_stop_intent_observation = facts
        except BaseException: pass
        raise


def _read_raw(path, maximum):
    _plain_directory(path.parent)
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode) and not stat.S_ISLNK(before.st_mode)
            and not getattr(before, 'st_file_attributes', 0) & 0x400
            and 0 < before.st_size <= maximum, 'Small plain original metadata file')
    identity = _identity(before)
    stream = path.open('rb')
    primary = None
    try:
        require(_identity(os.fstat(stream.fileno())) == identity, 'Opened original metadata identity')
        raw = stream.read(maximum + 1)
        require(_identity(os.fstat(stream.fileno())) == identity, 'Stable opened metadata identity')
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_preserving_first(stream, primary)
    require(_identity(path.lstat()) == identity and len(raw) == identity['size'],
            'Stable original metadata path and bytes')
    return dict(raw=raw, identity=identity)


def _write_pending(path, raw):
    _plain_directory(path.parent)
    stream = path.open('xb', buffering=0)
    primary = None
    try:
        before = _identity(os.fstat(stream.fileno()))
        require(stream.write(raw) == len(raw), 'Complete exclusive pending STOP write')
        stream.flush()
        os.fsync(stream.fileno())
        after = _identity(os.fstat(stream.fileno()))
        require((before['device'], before['inode']) == (after['device'], after['inode'])
                and after['size'] == len(raw), 'Same original pending handle after fsync')
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_preserving_first(stream, primary)
    return after


def _close_preserving_first(stream, primary):
    try:
        stream.close()
    except BaseException as secondary:
        if primary is None:
            raise
        try:
            primary.owned_stop_close_secondary = dict(type=type(secondary).__name__)
        except BaseException:
            pass


def _rename_nonreplace(pending, final):
    require(os.name == 'nt', 'Windows atomic non-replacing rename required')
    os.rename(pending, final)


def _publish_once(raw, *, check, operations):
    """Private publication algorithm; explicit scripted leaves confer no rights."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_STOP_BYTES, 'Small STOP publication')
    require(type(operations) is dict and set(operations) ==
            {'final_absent', 'export_bytes', 'write_pending', 'read_pending', 'rename', 'read_final'},
            'Closed publication leaves')
    facts = dict(attempts=1, automatic_retries=0, accepted=False, pending_identity=None,
                 final_identity=None, exclusive_pending_fsync=True,
                 method='WINDOWS_ATOMIC_NONREPLACING_RENAME', directory_fsync_observed=False)
    try:
        check()
        require(operations['final_absent']() is True, 'Final STOP already exists')
        exported = operations['export_bytes']()
        require(type(exported) is int and 0 <= exported
                and exported + len(raw) + SEAL_RESERVE <= EXPORT_CAP, 'Original export cap and seal reserve')
        check()
        written = operations['write_pending'](raw)
        facts['pending_identity'] = copy.deepcopy(written)
        check()
        pending = operations['read_pending']()
        require(pending['raw'] == raw and pending['identity'] == written, 'Original pending raw and inode')
        check()
        operations['rename']()
        captured = operations['read_final']()
        facts['final_identity'] = copy.deepcopy(captured['identity'])
        require(captured['raw'] == raw and all(captured['identity'][k] == written[k]
                for k in ('device', 'inode', 'size', 'mtime_ns')), 'Original published raw and inode')
        check()
        facts['accepted'] = True
        return facts
    except BaseException as error:
        try:
            error.owned_stop_publication = facts
        except BaseException:
            pass
        raise


def _live_recheck(native, job, process, context, record, psutil):
    descriptor = record['descriptor']
    sample = record['clock'].sample()
    tick = native._qpc().require_domain(descriptor, sample)
    deadline = min(descriptor['owner_deadline_tick'], descriptor['owner_start_tick'] + 240 * descriptor['frequency_hz'])
    require(record['last_tick'] <= tick < deadline, 'Fresh original QPC, unchanged 240/900 deadlines')
    record['last_tick'] = tick
    require(native._job(job) is record and record['descriptor'] == context['descriptor'], 'Same original live Job')
    native.original_worker_close_binding(job, process)
    native._real_popen(process)
    owner, owner_argv, unused = native._observe_process(psutil, record['api'], os.getpid())
    worker, worker_argv, rss = native._observe_process(psutil, record['api'], process.pid,
                                                    handle=record['process_handle'])
    expected_owner_argv = [context['runtime_profile']['base_executable'], '-I', '-S', '-B',
                          str(ROOT / 'assets/development_sampling_native_model_init_parent_v24.py'),
                          '--native-model-init-parent']
    require(owner == context['owner'] and worker == context['worker']
            and owner_argv == expected_owner_argv and worker_argv == context['command']
            and worker['native_create_time_100ns'] == record['process_birth'],
            'Fresh original owner/worker native births, images and argv')
    native._in_job(record['api'], record['process_handle'], int(record['native'].handle))
    require(native._member_ids(record['api'], int(record['native'].handle)) == [process.pid]
            and type(rss) is int and 0 <= rss <= 4 << 30, 'Original singleton Job and diagnostic RSS')
    after = record['clock'].sample()
    end = native._qpc().require_domain(descriptor, after)
    require(tick <= end < deadline, 'Original after-observation deadline; no renewal')
    record['last_tick'] = end
    native.original_worker_close_binding(job, process)
    return dict(before=copy.deepcopy(sample), after=copy.deepcopy(after), owner=owner, worker=worker)


def issue_owned_stop(job, original_popen, context, *, namespace, root=ROOT):
    """One explicit original owner issuance; no metadata or injected live providers."""
    from assets import development_sampling_native_custody_v4 as native
    # The exact type/private registration check is first, before native or I/O.
    record = native._job(job)
    require(job not in _ISSUANCE_ATTEMPTS, 'Original STOP issuance is already spent, including failures')
    _ISSUANCE_ATTEMPTS[job] = True
    require(os.name == 'nt', 'Original Windows producer only')
    require(type(context) is dict and set(context) == CONTEXT_KEYS
            and context['schema'] == CONTEXT_SCHEMA, 'Closed current actor context')
    _owner(context['owner'], context['descriptor'])
    _process_identity(context['worker'])
    native.validate_caps(context['caps'])
    require(record['descriptor'] == context['descriptor'] and record['descriptor']['owner_pid'] == os.getpid()
            and record['attached'] is True and record['process'] is original_popen
            and context['job_name'] == record['name']
            and type(context['query_handle']) is int and context['query_handle'] == record['duplicate'],
            'Original owner, attached held Popen, Job name and duplicated query join')
    native.original_worker_close_binding(job, original_popen)
    require(type(context['command']) is list and list(original_popen.args) == context['command']
            and context['worker']['pid'] == record['process_pid']
            and context['worker']['parent_pid'] == context['owner']['pid']
            and context['worker']['native_create_time_100ns'] == record['process_birth'],
            'Original command, direct child and held native birth')
    require(Path(root).absolute() == ROOT, 'Canonical workspace only')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    profile = runtime.validate_profile(context['runtime_profile'])
    require(context['runtime_snapshot']['profile'] == profile, 'Original runtime snapshot/profile join')
    # Observe the original clock before any runtime or namespace file I/O.
    native._job_sample(record)
    require(record['last_tick'] < record['descriptor']['owner_start_tick'] + 240 * record['descriptor']['frequency_hz'],
            'Original initialization deadline before runtime observations')
    psutil, unused = runtime.load_psutil(profile, context['runtime_snapshot'])
    observations = []
    def check():
        observations.append(_live_recheck(native, job, original_popen, context, record, psutil))
    check()
    directory = _namespace(namespace, root)
    request = _read_raw(directory / 'request_v1.json', MAX_REQUEST_BYTES)
    require(_strict_json(request['raw']) == context, 'Namespace request belongs to the same original owner/context')
    check()
    value = dict(schema=STOP_SCHEMA, owner_nonce=context['descriptor']['owner_nonce'],
                 owner_pid=context['owner']['pid'],
                 owner_native_create_time_100ns=context['owner']['native_create_time_100ns'], stop=True)
    validate_stop_payload(value, descriptor=context['descriptor'], owner=context['owner'])
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    pending, final = directory / 'STOP.pending.json', directory / 'STOP.json'
    def absent():
        try:
            final.lstat()
        except FileNotFoundError:
            return True
        return False
    from assets import development_sampling_export_size_v2 as export
    publication = _publish_once(raw, check=check, operations=dict(final_absent=absent,
        export_bytes=lambda: export.export_bytes(directory),
        write_pending=lambda data: _write_pending(pending, data),
        read_pending=lambda: _read_raw(pending, MAX_STOP_BYTES),
        rename=lambda: _rename_nonreplace(pending, final),
        read_final=lambda: _read_raw(final, MAX_STOP_BYTES)))
    return dict(schema=SCHEMA, status='ORIGINAL_NATIVE_OWNER_STOP_ISSUED', stop=value,
                publication=publication, original_observations=observations,
                binding=dict(path=namespace + '/STOP.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                issue_attempts=1, automatic_retries=0, native_authority_issued=False,
                original_owner_extended=False, cleanup_authority_issued=False)


def consume_stop_file(namespace, *, descriptor, owner, root=ROOT):
    """Single-use outer file capture; pinned metadata is not live ownership proof."""
    _owner(owner, descriptor)
    key = (namespace, descriptor['owner_nonce'], owner['pid'], owner['native_create_time_100ns'])
    require(key not in _CONSUMPTIONS, 'Original STOP file consumption is spent, including failures')
    directory = _namespace(namespace, root)
    try:
        (directory / 'STOP.json').lstat()
    except FileNotFoundError:
        return None
    _CONSUMPTIONS[key] = True
    captured = _read_raw(directory / 'STOP.json', MAX_STOP_BYTES)
    result = consume_stop_payload(captured['raw'], descriptor=descriptor, owner=owner)
    result['identity'] = captured['identity']
    result['binding'] = dict(path=namespace + '/STOP.json', bytes=result['bytes'], sha256=result['sha256'])
    result['consumptions'] = 1
    return result


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', source_prepared=True,
                frozen_actor_wiring_changed=False, native_calls=0, process_launches=0,
                model_calls=0, gpu_queries=0, optimizer_updates=0, native_authority_issued=False,
                original_owner_extended=False, automatic_retries=0,
                stop_fields=sorted(STOP_KEYS), cleanup_authority_issued=False)


def main(argv=None):
    args = [] if argv is None else argv
    if type(args) is not list or args not in ([], ['--describe']):
        raise OwnedStopError('Description only; no CLI issuance or consumption')
    print(json.dumps(describe(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
