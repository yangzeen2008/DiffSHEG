"""Explicit E230 Windows CPU system ABI and owned Job preflight.

Default describe performs no IO. This independent probe does not activate an
E229 actor or grant GPU, model, framework, training, or research authority.
All time limits are observed wall time; synchronous OS calls cannot be made
hard time limited by this process.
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
NAMESPACE = 'logs/e230_windows_runtime_preflight_cpu_20261012'
OUT = ROOT / NAMESPACE
SOURCE_PATH = 'assets/development_sampling_windows_runtime_preflight_v1.py'
SYSTEM32 = Path(r'C:\Windows\System32')
SCHEMA = 'e230_windows_runtime_preflight_v1'
WALL_SECONDS = 20
WORKER_SECONDS = 15
CLEANUP_SECONDS = 2
TREE_RSS_CAP = 128 << 20
OUTPUT_CAP = 1 << 20
OUTPUT_RESERVE = 64 << 10
MAX_CALLS = 256
NORMAL_CALLS = 224
BASE_EXE = r'C:\Users\yangz\AppData\Local\Programs\Python\Python39\python.exe'
BASE_RUNTIME_IMAGES = (
    dict(path=BASE_EXE, bytes=103416,
         sha256='07c96337729e3c4c986e8f5660a97cb475c4c04842606be2654b37892af57de9'),
    dict(path=r'C:\Users\yangz\AppData\Local\Programs\Python\Python39\python39.dll', bytes=4527096,
         sha256='324963a39b8fd045ff634bb3271508dab5098b4d99e85e7648d0b47c32dc85c3'))

# This code is passed directly to the original base interpreter with -c. It
# executes the verified held helper bytes; the child never executes a source
# path before checking its parent's fixed protocol and reviewed raw snapshot.
CHILD_BOOTSTRAP = r'''
import hashlib,json,os,stat,sys
from pathlib import Path
def need(value,message):
    if not value: raise ValueError(message)
def ident(info):
    return dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
def plain(path):
    for member in (*reversed(path.parents),path):
        info=member.lstat()
        need(not stat.S_ISLNK(info.st_mode) and not getattr(info,'st_file_attributes',0)&0x400,'plain bootstrap ancestry')
    need(stat.S_ISREG(info.st_mode),'plain bootstrap input')
    return ident(info)
def read(path,cap):
    before=plain(path);need(0<before['size']<=cap,'bounded bootstrap input')
    with path.open('rb') as stream:
        need(ident(os.fstat(stream.fileno()))==before,'bootstrap held identity')
        raw=stream.read(cap+1)
        need(ident(os.fstat(stream.fileno()))==before,'bootstrap stable handle')
    need(plain(path)==before and len(raw)==before['size'],'bootstrap stable raw')
    return raw,before
def pairs(items):
    value={}
    for key,item in items:
        need(key not in value,'no duplicate bootstrap key');value[key]=item
    return value
def parse(raw):
    return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,parse_constant=lambda value: (_ for _ in ()).throw(ValueError('no nonfinite bootstrap JSON')))
protocol_raw,_=read(root/'logs/e230_windows_runtime_preflight_cpu_20261012/protocol_v1.json',1<<20)
protocol=parse(protocol_raw)
attempt_raw,_=read(root/'logs/e230_windows_runtime_preflight_cpu_20261012/runtime_attempt_v1.json',64<<10)
attempt=parse(attempt_raw);snapshot=attempt['source_snapshot'];binding=snapshot['binding']
need(type(binding) is dict and set(binding)=={'path','bytes','sha256'} and binding['path']=='assets/development_sampling_windows_runtime_preflight_v1.py','fixed bootstrap source')
need(type(binding['bytes']) is int and 0<binding['bytes']<=1<<20 and type(binding['sha256']) is str,'typed bootstrap binding')
need(type(snapshot['identity']) is dict and set(snapshot['identity'])=={'device','inode','size','mtime_ns','ctime_ns'} and all(type(value) is int and value>=0 for value in snapshot['identity'].values()),'typed bootstrap identity')
need(type(protocol.get('sources')) is list,'bootstrap source catalog')
rows=[row for row in protocol['sources'] if type(row) is dict and row.get('binding',row).get('path')==binding['path']]
need(len(rows)==1 and rows[0].get('binding',rows[0])==binding,'bootstrap parent source join')
if 'identity' in rows[0]: need(rows[0]['identity']==snapshot['identity'],'bootstrap parent identity join')
need(attempt['protocol_binding']==dict(path='logs/e230_windows_runtime_preflight_cpu_20261012/protocol_v1.json',bytes=len(protocol_raw),sha256=hashlib.sha256(protocol_raw).hexdigest()) and attempt['runtime_profile']==protocol['runtime_profile'],'bootstrap original parent protocol')
source=root/'assets/development_sampling_windows_runtime_preflight_v1.py'
held,identity=read(source,1<<20)
need(identity==snapshot['identity'] and len(held)==binding['bytes'] and hashlib.sha256(held).hexdigest()==binding['sha256'],'bootstrap verified held source')
namespace={'__name__':'_e230_verified_held_child','__file__':str(source)}
exec(compile(held,str(source),'exec'),namespace)
raise SystemExit(namespace['_worker'](role))
'''


def require(value, message):
    if not value:
        raise ValueError(message)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        namespace=NAMESPACE, wall_seconds=WALL_SECONDS,
        worker_seconds=WORKER_SECONDS, shared_cleanup_seconds=CLEANUP_SECONDS,
        child_tree_rss_cap=TREE_RSS_CAP, output_cap=OUTPUT_CAP,
        output_reserve=OUTPUT_RESERVE, cpu_only=True,
        maximum_call_rows=MAX_CALLS, maximum_normal_call_rows=NORMAL_CALLS,
        native_activation_enabled=False, framework_dependency_closure=False,
        gpu_queries=0, model_calls=0, optimizer_updates=0,
        training_authorized=False, hard_os_time_limit=False)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, directory=False):
    path = Path(path).absolute()
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain path ancestry without symlink or reparse point')
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Expected plain directory/file')
    return _identity(info)


def _raw(path, maximum):
    before = _plain(path)
    require(0 < before['size'] <= maximum, 'Bounded positive raw file')
    with Path(path).open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == before, 'Opened original identity')
        raw = stream.read(maximum + 1)
        require(_identity(os.fstat(stream.fileno())) == before, 'Stable held file')
    require(_plain(path) == before and len(raw) == before['size'], 'Stable path and bytes')
    return raw, before


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'No duplicate JSON key')
            result[key] = value
        return result
    return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('No nonfinite JSON')))


def _encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode('utf8')


def _publish(name, value, terminal=False):
    require(name in ('runtime_attempt_v1.json', 'worker_ready_v1.json',
        'descendant_ready_v1.json', 'runtime_actual_v1.json'), 'Fixed helper publication')
    _plain(OUT, directory=True)
    raw = _encoded(value)
    used = sum(_plain(path)['size'] for path in OUT.iterdir() if path.is_file())
    require(used + len(raw) <= OUTPUT_CAP - (0 if terminal else OUTPUT_RESERVE),
            'Shared small output budget and terminal reserve')
    path = OUT / name
    temporary = OUT / (name + '.writing')
    with temporary.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # Hard-link creation has exclusive destination semantics and publishes only
    # the complete held bytes. No replace operation can overwrite an artifact.
    os.link(temporary, path)
    temporary.unlink()
    return dict(path=NAMESPACE + '/' + name, bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def _source(snapshot):
    require(type(snapshot) is dict and set(snapshot) == {'binding', 'identity'},
            'Explicit reviewed source snapshot')
    bound = snapshot['binding']
    require(type(bound) is dict and set(bound) == {'path', 'bytes', 'sha256'}
        and bound['path'] == SOURCE_PATH and type(bound['bytes']) is int
        and 0 < bound['bytes'] <= 1 << 20 and type(bound['sha256']) is str
        and len(bound['sha256']) == 64 and all(value in '0123456789abcdef' for value in bound['sha256']),
        'Fixed reviewed helper source binding')
    require(type(snapshot['identity']) is dict and set(snapshot['identity']) ==
        {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns'}
        and all(type(value) is int and value >= 0 for value in snapshot['identity'].values()),
        'Exact typed five-field reviewed source identity')
    raw, identity = _raw(ROOT / SOURCE_PATH, 1 << 20)
    require(identity == snapshot['identity'] and len(raw) == bound['bytes']
        and hashlib.sha256(raw).hexdigest() == bound['sha256'], 'Reviewed helper raw and identity')
    return snapshot


def _protocol_source():
    protocol_raw, unused = _raw(OUT / 'protocol_v1.json', 1 << 20)
    protocol = _json(protocol_raw)
    require(type(protocol) is dict and type(protocol.get('sources')) is list,
            'Fixed parent protocol source list')
    rows = [row for row in protocol['sources'] if type(row) is dict
            and (row.get('binding', row)).get('path') == SOURCE_PATH]
    require(len(rows) == 1, 'Exactly one fixed helper source in parent protocol')
    return rows[0], dict(path=NAMESPACE + '/protocol_v1.json', bytes=len(protocol_raw),
                        sha256=hashlib.sha256(protocol_raw).hexdigest()), protocol['runtime_profile']


def _runtime_profile(profile):
    require(type(profile) is dict and profile.get('base_executable') == BASE_EXE
        and profile.get('base_version') == [3, 9, 13]
        and all(type(value) is int for value in profile['base_version'])
        and profile.get('launch_flags') == ['-I', '-S', '-B']
        and profile.get('image_bindings') == list(BASE_RUNTIME_IMAGES)
        and profile.get('fixture_only') is True and profile.get('execution_ready') is False,
        'Original base runtime profile remains fixture metadata, no E229 authority')
    return profile


def _join_source(snapshot):
    row, protocol_binding, profile = _protocol_source()
    require(row.get('binding', row) == snapshot['binding'], 'Parent protocol source binding join')
    if 'identity' in row:
        require(row['identity'] == snapshot['identity'], 'Parent protocol source identity join')
    return protocol_binding, _runtime_profile(profile)


def _runtime_images(expected=None):
    snapshots = []
    for bound in BASE_RUNTIME_IMAGES:
        raw, identity = _raw(Path(bound['path']), 8 << 20)
        require(len(raw) == bound['bytes'] and hashlib.sha256(raw).hexdigest() == bound['sha256'],
                'Original bound CPython 3.9.13 base image, not venv redirector')
        snapshots.append(dict(binding=bound, identity=identity))
    if expected is not None:
        require(snapshots == expected, 'Original base runtime raw and five-field identity unchanged')
    return snapshots


def _child_command(profile, role):
    require(role in ('worker', 'descendant'), 'Fixed CPU child role')
    code = 'root=__import__("pathlib").Path(' + repr(str(ROOT)) + ')\nrole=' + repr(role) + '\n' + CHILD_BOOTSTRAP
    return [profile['base_executable'], *profile['launch_flags'], '-c', code]


def _worker(role):
    started = time.perf_counter_ns()
    require(role in ('worker', 'descendant') and os.name == 'nt'
        and sys.flags.isolated == sys.flags.no_site == sys.flags.dont_write_bytecode == 1,
        'Explicit isolated CPU worker')
    # The child takes no source path argument. Its first IO joins the fixed parent
    # protocol to the parent's reviewed snapshot and captures its own raw bytes.
    row, protocol_binding, profile = _protocol_source()
    profile = _runtime_profile(profile)
    attempt_raw, unused = _raw(OUT / 'runtime_attempt_v1.json', 64 << 10)
    attempt = _json(attempt_raw)
    snapshot = attempt['source_snapshot']
    require(row.get('binding', row) == snapshot['binding']
        and attempt['protocol_binding'] == protocol_binding
        and attempt['runtime_profile'] == profile, 'Original fixed parent protocol')
    _source(snapshot)
    if 'identity' in row:
        require(row['identity'] == snapshot['identity'], 'Original parent source identity')
    require(tuple(sys.version_info[:3]) == (3, 9, 13)
        and os.path.normcase(sys.executable) == os.path.normcase(profile['base_executable'])
        and os.path.normcase(getattr(sys, '_base_executable', '')) == os.path.normcase(profile['base_executable']),
        'Direct original CPython base worker, no redirector')
    _runtime_images(attempt['base_runtime_snapshots'])
    value = dict(schema=SCHEMA, role=role, pid=os.getpid(), parent_pid=os.getppid(),
        source_snapshot=snapshot, protocol_binding=protocol_binding,
        source_raw_current_verified=True, cpu_only=True, runtime_profile=profile,
        base_runtime_snapshots=attempt['base_runtime_snapshots'])
    child = None
    if role == 'worker':
        import subprocess
        child = subprocess.Popen(_child_command(profile, 'descendant'), cwd=str(ROOT),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True, creationflags=0x08000000)
        value['descendant_pid'] = child.pid
    _publish('worker_ready_v1.json' if role == 'worker' else 'descendant_ready_v1.json', value)
    deadline = started + WORKER_SECONDS * 1_000_000_000
    while time.perf_counter_ns() < deadline:
        time.sleep(.05)
    # Normal parent cleanup stops the Job before this fallback self deadline.
    # Keep the descendant Popen handle strongly held until this process exits.
    # Only the parent Job owns termination; no unchecked manual child close is
    # used as evidence for the parent's checked-handle cleanup.
    return 0


def _types(c):
    D, P, S, Q = c.c_uint32, c.c_void_p, c.c_size_t, c.c_int64
    class FILETIME(c.Structure):
        _fields_ = [('low', D), ('high', D)]
    class STARTUP(c.Structure):
        _fields_ = [('cb', D), ('reserved', P), ('desktop', P), ('title', P),
            ('x', D), ('y', D), ('xsize', D), ('ysize', D), ('xchars', D), ('ychars', D),
            ('fill', D), ('flags', D), ('show', c.c_uint16), ('reserved_bytes', c.c_uint16),
            ('reserved2', P), ('stdin', P), ('stdout', P), ('stderr', P)]
    class PI(c.Structure):
        _fields_ = [('process', P), ('thread', P), ('pid', D), ('tid', D)]
    class BASIC(c.Structure):
        _fields_ = [('exit_status', c.c_int32), ('peb', P), ('affinity', S),
                   ('priority', c.c_int32), ('pid', S), ('parent_pid', S)]
    class LIMIT(c.Structure):
        _fields_ = [('process_time', Q), ('job_time', Q), ('flags', D),
            ('min_working_set', S), ('max_working_set', S), ('active_processes', D),
            ('affinity', S), ('priority_class', D), ('scheduling_class', D)]
    class IO(c.Structure):
        _fields_ = [(name, c.c_uint64) for name in
                    ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]
    class EXTENDED(c.Structure):
        _fields_ = [('basic', LIMIT), ('io', IO), ('process_memory_limit', S),
            ('job_memory_limit', S), ('peak_process_memory', S), ('peak_job_memory', S)]
    class IDS(c.Structure):
        _fields_ = [('assigned', D), ('count', D), ('ids', S * 16)]
    class MEMORY(c.Structure):
        _fields_ = [('cb', D), ('page_faults', D)] + [(name, S) for name in
            ('peak_working_set', 'working_set', 'peak_paged', 'paged',
             'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile', 'private_usage')]
    definitions = dict(FILETIME=FILETIME, STARTUP=STARTUP, PI=PI, BASIC=BASIC,
                       LIMIT=LIMIT, IO=IO, EXTENDED=EXTENDED, IDS=IDS, MEMORY=MEMORY)
    sizes = {name: c.sizeof(value) for name, value in definitions.items()}
    require(c.sizeof(c.c_void_p) == c.sizeof(c.c_size_t) == 8
        and c.sizeof(c.c_long) == c.sizeof(c.c_ulong) == 4 and c.sizeof(c.c_wchar) == 2
        and sizes == dict(FILETIME=8, STARTUP=104, PI=24, BASIC=48, LIMIT=64,
                          IO=48, EXTENDED=144, IDS=136, MEMORY=80)
        and BASIC.parent_pid.offset == 40 and EXTENDED.process_memory_limit.offset == 112
        and IDS.ids.offset == 8 and MEMORY.working_set.offset == 16,
        'Natural x64 Windows LLP64 structure sizes and offsets')
    return definitions, dict(pointer_bits=64, long_bytes=4, wchar_bytes=2,
        sizes=sizes, basic_parent_offset=40, extended_memory_offset=112,
        member_ids_offset=8, working_set_offset=16)


def run_probe(*, source_snapshot):
    started = time.perf_counter_ns()
    deadline = started + WALL_SECONDS * 1_000_000_000
    result = dict(describe(), status='FAILED_WINDOWS_CPU_RUNTIME_PREFLIGHT',
        actual_attempt=True, started_perf_ns=started, absolute_deadline_perf_ns=deadline,
        source_snapshot=source_snapshot, calls=[], failures=[], images=[],
        forwarded_implementation_images=[], process_observations=[], member_observations=[],
        ready_observations=[], cleanup={}, native_jobs_created=0, process_launches=0,
        planned_terminate_attempts=0, fallback_terminate_process_attempts=0,
        actual_authority=False, e229_authority_issued=False,
        physical_release_within_2s=False, peak_child_tree_rss=0)
    require(os.name == 'nt' and sys.flags.isolated == sys.flags.no_site == sys.flags.dont_write_bytecode == 1,
            'Explicit isolated no-site Windows parent')
    _plain(ROOT, directory=True)
    _plain(OUT, directory=True)
    _source(source_snapshot)
    protocol_binding, profile = _join_source(source_snapshot)
    runtime_snapshots = _runtime_images()
    result['protocol_binding'] = protocol_binding
    result['base_runtime_snapshots'] = runtime_snapshots
    result['runtime_profile'] = profile
    result['source_before_attempt_raw_current_verified'] = True
    _publish('runtime_attempt_v1.json', dict(schema=SCHEMA, attempt=1, automatic_retries=0,
        source_snapshot=source_snapshot, protocol_binding=protocol_binding, base_runtime_snapshots=runtime_snapshots,
        runtime_profile=profile,
        independent_cpu_sub_budget_seconds=WALL_SECONDS, e229_authority_issued=False))
    c = k = n = p = types = None
    job = worker_handle = thread_handle = descendant_handle = None
    assigned = False
    worker_pid = descendant_pid = None
    positive = False
    cleanup_failed = False
    closed = []

    def fail(stage, error):
        result['failures'].append(dict(stage=stage, type=type(error).__name__,
                                      message=str(error)[:2048]))

    def guard():
        require(time.perf_counter_ns() < deadline, 'Observed total CPU preflight wall budget')

    def call(name, function, args, arguments=None, cleanup=False):
        nonlocal cleanup_failed
        if not cleanup:
            guard()
            require(len(result['calls']) < NORMAL_CALLS, 'Bounded normal API call ledger with 32 cleanup rows reserved')
        row = dict(api=name, arguments={} if arguments is None else arguments,
                   cleanup=cleanup, before_perf_ns=time.perf_counter_ns())
        if len(result['calls']) < MAX_CALLS:
            result['calls'].append(row)
        else:
            # A ledger limit never blocks physical cleanup. This is a failed
            # evidence receipt rather than a claim of complete call logging.
            cleanup_failed = True
            if not result.get('cleanup_call_ledger_overflow'):
                fail('cleanup_call_ledger_overflow', ValueError('Cleanup call ledger full; physical calls still attempted'))
            result['cleanup_call_ledger_overflow'] = True
            result['cleanup_unlogged_calls'] = result.get('cleanup_unlogged_calls', 0) + 1
        c.set_last_error(0)
        try:
            returned = function(*args)
            row.update(return_value=int(returned or 0), last_error=int(c.get_last_error()), status='RETURNED')
            return returned
        except BaseException as error:
            row.update(status='RAISED', error=dict(type=type(error).__name__, message=str(error)[:1024]))
            raise
        finally:
            row['after_perf_ns'] = time.perf_counter_ns()
            # Ownership of a successful handle result is captured by the caller
            # before its next normal guard. A postcall timeout must not lose it.

    def checked(name, function, args, arguments=None, cleanup=False):
        value = call(name, function, args, arguments, cleanup)
        require(bool(value), 'Checked ' + name + ' failed')
        return value

    def members(cleanup=False):
        value = types['IDS']()
        length = c.c_uint32()
        checked('QueryInformationJobObject.members', k.QueryInformationJobObject,
            [job, 3, c.byref(value), c.sizeof(value), c.byref(length)],
            dict(job=job, information_class=3, buffer_bytes=c.sizeof(value)), cleanup)
        require(value.assigned == value.count and 0 <= value.count <= 16
            and 8 + 8 * value.count <= length.value <= c.sizeof(value),
            'Complete bounded Job membership and returned byte length')
        ids = sorted(int(value.ids[index]) for index in range(value.count))
        require(ids == sorted(set(ids)) and all(pid > 0 for pid in ids), 'Unique positive complete Job members')
        result['member_observations'].append(dict(ids=ids, assigned=int(value.assigned),
            returned_length=int(length.value), cleanup=cleanup, perf_ns=time.perf_counter_ns()))
        return ids

    def observe(handle, pid, expected_parent):
        require(int(call('GetProcessId', k.GetProcessId, [handle], dict(handle=handle))) == pid,
                'Original held process PID')
        value = types['BASIC'](); length = c.c_uint32()
        status = int(call('NtQueryInformationProcess.basic', n.NtQueryInformationProcess,
            [handle, 0, c.byref(value), c.sizeof(value), c.byref(length)], dict(handle=handle, information_class=0)))
        require(status == 0 and length.value == c.sizeof(value)
            and int(value.pid) == pid and int(value.parent_pid) == expected_parent
            and value.exit_status == 259,
            'Original same held native PID and direct parent')
        times = [types['FILETIME']() for unused in range(4)]
        checked('GetProcessTimes', k.GetProcessTimes,
            [handle] + [c.byref(item) for item in times], dict(handle=handle))
        birth = (int(times[0].high) << 32) | int(times[0].low)
        require(birth > 0 and not times[1].high and not times[1].low, 'Current held birth and no native exit')
        buffer = c.create_unicode_buffer(32768); count = c.c_uint32(len(buffer))
        checked('QueryFullProcessImageNameW', k.QueryFullProcessImageNameW,
            [handle, 0, buffer, c.byref(count)], dict(handle=handle, flags=0, buffer_characters=len(buffer)))
        image = buffer.value
        require(os.path.normcase(os.path.abspath(image)) == os.path.normcase(profile['base_executable']),
                'Current isolated interpreter image')
        in_job = c.c_int32()
        checked('IsProcessInJob', k.IsProcessInJob, [handle, job, c.byref(in_job)], dict(handle=handle, job=job))
        require(in_job.value == 1, 'Held original process belongs to original Job')
        value = dict(pid=pid, parent_pid=expected_parent, handle=handle, native_exit_status=259,
                     native_create_time_100ns=birth, image=image, in_original_job=True)
        result['process_observations'].append(value)
        return value

    def rss(handle):
        value = types['MEMORY'](); value.cb = c.sizeof(value)
        checked('GetProcessMemoryInfo', p.GetProcessMemoryInfo,
            [handle, c.byref(value), c.sizeof(value)], dict(handle=handle, buffer_bytes=c.sizeof(value)))
        return int(value.working_set)

    try:
        import ctypes as c
        types, layout = _types(c)
        result['observed_layout'] = layout
        guard()
        k = c.WinDLL(str(SYSTEM32 / 'kernel32.dll'), use_last_error=True, winmode=0x00000800)
        n = c.WinDLL(str(SYSTEM32 / 'ntdll.dll'), use_last_error=True, winmode=0x00000800)
        p = c.WinDLL(str(SYSTEM32 / 'psapi.dll'), use_last_error=True, winmode=0x00000800)
        D, H, V, B = c.c_uint32, c.c_void_p, c.c_void_p, c.c_int32
        signatures = {
            'GetSystemDirectoryW': ([c.c_wchar_p, D], D),
            'GetModuleFileNameW': ([H, c.c_wchar_p, D], D),
            'GetModuleHandleExW': ([D, V, c.POINTER(H)], B),
            'CreateJobObjectW': ([V, c.c_wchar_p], H),
            'SetInformationJobObject': ([H, c.c_int32, V, D], B),
            'QueryInformationJobObject': ([H, c.c_int32, V, D, c.POINTER(D)], B),
            'CreateProcessW': ([c.c_wchar_p, c.c_wchar_p, V, V, B, D, V, c.c_wchar_p,
                               c.POINTER(types['STARTUP']), c.POINTER(types['PI'])], B),
            'AssignProcessToJobObject': ([H, H], B), 'ResumeThread': ([H], D),
            'OpenProcess': ([D, B, D], H), 'GetProcessId': ([H], D),
            'GetProcessTimes': ([H, V, V, V, V], B),
            'QueryFullProcessImageNameW': ([H, D, c.c_wchar_p, c.POINTER(D)], B),
            'IsProcessInJob': ([H, H, c.POINTER(B)], B),
            'TerminateJobObject': ([H, D], B), 'TerminateProcess': ([H, D], B),
            'WaitForSingleObject': ([H, D], D), 'GetExitCodeProcess': ([H, c.POINTER(D)], B),
            'CloseHandle': ([H], B)}
        for name, (arguments, returned) in signatures.items():
            function = getattr(k, name); function.argtypes = arguments; function.restype = returned
        n.NtQueryInformationProcess.argtypes = [H, c.c_int32, V, D, c.POINTER(D)]
        n.NtQueryInformationProcess.restype = c.c_int32
        p.GetProcessMemoryInfo.argtypes = [H, V, D]; p.GetProcessMemoryInfo.restype = B
        buffer = c.create_unicode_buffer(32768)
        count = int(call('GetSystemDirectoryW', k.GetSystemDirectoryW, [buffer, len(buffer)], dict(buffer_characters=len(buffer))))
        require(0 < count < len(buffer) and os.path.normcase(buffer.value) == os.path.normcase(str(SYSTEM32)),
                'Actual fixed System32 directory')
        result['observed_system_directory'] = buffer.value
        images = {}

        def image(handle):
            buffer = c.create_unicode_buffer(32768)
            count = int(call('GetModuleFileNameW', k.GetModuleFileNameW, [handle, buffer, len(buffer)], dict(module_handle=handle)))
            require(0 < count < len(buffer), 'Actual loaded image path')
            path = Path(buffer.value).absolute()
            require(os.path.normcase(str(path.parent)) == os.path.normcase(str(SYSTEM32)), 'Loaded image stays directly in System32')
            key = os.path.normcase(str(path))
            if key not in images:
                raw, identity = _raw(path, 8 << 20)
                require(sum(item['binding']['bytes'] for item in images.values()) + len(raw) <= 16 << 20,
                        'Independent system image input cap')
                require(raw[:2] == b'MZ' and len(raw) > 64, 'Observed loaded PE image')
                offset = int.from_bytes(raw[60:64], 'little')
                require(0 < offset <= len(raw) - 26 and raw[offset:offset+4] == b'PE\0\0'
                    and int.from_bytes(raw[offset+4:offset+6], 'little') == 0x8664
                    and int.from_bytes(raw[offset+24:offset+26], 'little') == 0x20b,
                    'Observed AMD64 PE32+ header only')
                images[key] = dict(binding=dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                                   identity=identity, pe_machine='AMD64', pe_optional_magic='PE32_PLUS')
            guard()
            return images[key]

        for name, library in (('kernel32.dll', k), ('ntdll.dll', n), ('psapi.dll', p)):
            observed = image(int(library._handle))
            require(os.path.normcase(observed['binding']['path']) == os.path.normcase(str(SYSTEM32 / name)), 'Named loaded image path')
            result['images'].append(dict(requested_absolute_path=str(SYSTEM32 / name), observed=observed))
        for name, function in [('kernel32.' + name, getattr(k, name)) for name in signatures] + [
                ('ntdll.NtQueryInformationProcess', n.NtQueryInformationProcess),
                ('psapi.GetProcessMemoryInfo', p.GetProcessMemoryInfo)]:
            address = int(c.cast(function, c.c_void_p).value)
            implementation = H()
            checked('GetModuleHandleExW.from_address', k.GetModuleHandleExW,
                [6, address, c.byref(implementation)], dict(flags=6, function=name, address=address))
            result['forwarded_implementation_images'].append(dict(function=name,
                address=address, module_handle=int(implementation.value),
                observed=image(int(implementation.value)), unchanged_refcount=True))
        result['system_image_snapshots'] = list(images.values())
        _source(source_snapshot)
        job = int(checked('CreateJobObjectW', k.CreateJobObjectW, [None, None], dict(unnamed=True)))
        result['native_jobs_created'] = 1
        limits = types['EXTENDED'](); limits.basic.flags = 0x2000
        checked('SetInformationJobObject.kill_on_close', k.SetInformationJobObject,
            [job, 9, c.byref(limits), c.sizeof(limits)], dict(job=job, information_class=9, limit_flags=0x2000))
        observed_limits = types['EXTENDED'](); length = D()
        checked('QueryInformationJobObject.limits', k.QueryInformationJobObject,
            [job, 9, c.byref(observed_limits), c.sizeof(observed_limits), c.byref(length)], dict(job=job, information_class=9))
        require(observed_limits.basic.flags & 0x2000, 'Actual Job KillOnClose flag')
        import subprocess
        _runtime_images(runtime_snapshots)
        command = _child_command(profile, 'worker')
        startup = types['STARTUP'](); startup.cb = c.sizeof(startup)
        pi = types['PI']()
        result['worker_command'] = command
        result['worker_creation_flags'] = 0x08000004
        try:
            returned = call('CreateProcessW', k.CreateProcessW,
                [command[0], c.create_unicode_buffer(subprocess.list2cmdline(command)), None, None,
                 False, 0x08000004, None, str(ROOT), c.byref(startup), c.byref(pi)],
                dict(command=command, inherit_handles=False, creation_flags=0x08000004))
        finally:
            worker_handle, thread_handle = int(pi.process or 0) or None, int(pi.thread or 0) or None
            worker_pid = int(pi.pid or 0) or None
        require(returned and worker_handle and thread_handle and worker_pid, 'Original complete PI handles')
        result['process_launches'] = 1
        checked('AssignProcessToJobObject', k.AssignProcessToJobObject, [job, worker_handle], dict(job=job, process=worker_handle))
        assigned = True
        require(members() == [worker_pid], 'Suspended original singleton Job before resume')
        first_worker = observe(worker_handle, worker_pid, os.getpid())
        require(int(call('ResumeThread', k.ResumeThread, [thread_handle], dict(thread_handle=thread_handle))) == 1,
                'Original suspended thread resumed exactly once from count one')
        while True:
            ids = members()
            require(worker_pid in ids and len(ids) in (1, 2), 'Bounded expected CPU child tree')
            if len(ids) == 2:
                candidate = next(pid for pid in ids if pid != worker_pid)
                if descendant_handle is None:
                    descendant_pid = candidate
                    descendant_handle = int(checked('OpenProcess.descendant', k.OpenProcess,
                        [0x00101410, False, descendant_pid], dict(pid=descendant_pid, access=0x00101410)))
                    first_descendant = observe(descendant_handle, descendant_pid, worker_pid)
                require(candidate == descendant_pid, 'Same original Job descendant, no replacement')
            total_rss = rss(worker_handle) + (rss(descendant_handle) if descendant_handle else 0)
            result['peak_child_tree_rss'] = max(result['peak_child_tree_rss'], total_rss)
            require(total_rss <= TREE_RSS_CAP, 'Observed child-tree RSS cap')
            if descendant_handle is not None and all((OUT / name).exists() for name in ('worker_ready_v1.json', 'descendant_ready_v1.json')):
                break
            require(int(call('WaitForSingleObject.worker_active', k.WaitForSingleObject,
                [worker_handle, 0], dict(handle=worker_handle, milliseconds=0))) == 258, 'Original worker remains active before ready')
            guard(); time.sleep(.1)
        for role, pid, parent_pid in (('worker', worker_pid, os.getpid()), ('descendant', descendant_pid, worker_pid)):
            raw, identity = _raw(OUT / (role + '_ready_v1.json'), 64 << 10)
            ready = _json(raw)
            require(ready['role'] == role and type(ready['pid']) is int and ready['pid'] == pid
                and type(ready['parent_pid']) is int and ready['parent_pid'] == parent_pid
                and ready['source_snapshot'] == source_snapshot and ready['protocol_binding'] == protocol_binding
                and ready['runtime_profile'] == profile and ready['base_runtime_snapshots'] == runtime_snapshots
                and ready['source_raw_current_verified'] is True and ready['cpu_only'] is True, 'Original CPU ready source and native identity join')
            if role == 'worker':
                require(type(ready['descendant_pid']) is int and ready['descendant_pid'] == descendant_pid, 'Original worker-owned descendant')
            result['ready_observations'].append(dict(value=ready, identity=identity,
                binding=dict(path=NAMESPACE + '/' + role + '_ready_v1.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())))
        require(observe(worker_handle, worker_pid, os.getpid()) == first_worker
            and observe(descendant_handle, descendant_pid, worker_pid) == first_descendant,
            'Same held native PID/birth/parent/image after ready')
        require(members() == sorted([worker_pid, descendant_pid]), 'Complete exact ready two-process Job')
        _source(source_snapshot)
        positive = True
    except BaseException as error:
        fail('normal', error)
    finally:
        cleanup_started = time.perf_counter_ns()
        cleanup_deadline = cleanup_started + CLEANUP_SECONDS * 1_000_000_000
        cleanup = result['cleanup']
        cleanup.update(started_perf_ns=cleanup_started, absolute_deadline_perf_ns=cleanup_deadline,
                       deadline_count=1, process_exits=[], closes=[], job_empty=False)

        def attempt(stage, operation):
            nonlocal cleanup_failed
            try:
                return operation()
            except BaseException as error:
                cleanup_failed = True
                fail(stage, error)
                return None

        if job is not None:
            result['planned_terminate_attempts'] += 1
            attempt('terminate_original_job', lambda: checked('TerminateJobObject', k.TerminateJobObject,
                [job, 231], dict(job=job, exit_code=231), cleanup=True))
        if worker_handle is not None and not assigned:
            result['fallback_terminate_process_attempts'] += 1
            attempt('terminate_unassigned_original', lambda: checked('TerminateProcess', k.TerminateProcess,
                [worker_handle, 232], dict(handle=worker_handle, exit_code=232), cleanup=True))
        for role, handle, pid in (('worker', worker_handle, worker_pid), ('descendant', descendant_handle, descendant_pid)):
            if handle is None:
                continue
            def exit_observation(role=role, handle=handle, pid=pid):
                remaining = max(0, (cleanup_deadline - time.perf_counter_ns()) // 1_000_000)
                returned = int(call('WaitForSingleObject.cleanup', k.WaitForSingleObject,
                    [handle, int(remaining)], dict(role=role, handle=handle, milliseconds=int(remaining)), cleanup=True))
                require(returned == 0, 'Original held process must be signaled')
                code = c.c_uint32()
                checked('GetExitCodeProcess.cleanup', k.GetExitCodeProcess, [handle, c.byref(code)], dict(role=role, handle=handle), cleanup=True)
                require(code.value != 259, 'Original process has actual terminal exit code')
                cleanup['process_exits'].append(dict(role=role, handle=handle, pid=pid,
                    signaled=True, exit_code=int(code.value), observed_perf_ns=time.perf_counter_ns()))
                if positive:
                    require(code.value == 231, 'Positive planned Job termination has exact exit code 231')
            attempt('wait_' + role, exit_observation)
        if job is not None:
            value = attempt('original_job_empty', lambda: members(cleanup=True))
            cleanup['job_empty'] = value == []
            if value is not None and value != []:
                cleanup_failed = True
                fail('original_job_empty', ValueError('Original Job remains nonempty'))
        for role, handle in (('descendant_query', descendant_handle), ('original_pi_thread', thread_handle),
                             ('original_pi_process', worker_handle), ('original_job', job)):
            if handle is None:
                continue
            def close(role=role, handle=handle):
                checked('CloseHandle.cleanup', k.CloseHandle, [handle], dict(role=role, handle=handle), cleanup=True)
                cleanup['closes'].append(dict(role=role, handle=handle, checked_closed=True,
                                             observed_perf_ns=time.perf_counter_ns()))
                closed.append(role)
            attempt('close_' + role, close)
        ended = time.perf_counter_ns()
        cleanup.update(ended_perf_ns=ended, observed_seconds=(ended - cleanup_started) / 1e9,
            observed_within_2s=ended <= cleanup_deadline, no_per_operation_deadline_reset=True,
            hard_os_time_limit=False)
        expected_closed = [role for role, handle in (('descendant_query', descendant_handle), ('original_pi_thread', thread_handle),
            ('original_pi_process', worker_handle), ('original_job', job)) if handle is not None]
        result['physical_release_within_2s'] = bool(positive and not cleanup_failed
            and ended <= cleanup_deadline and cleanup['job_empty']
            and len(cleanup['process_exits']) == 2 and closed == expected_closed)
    try:
        _source(source_snapshot)
        result['source_after_cleanup_snapshot'] = source_snapshot
        result['base_runtime_after_cleanup_snapshots'] = _runtime_images(runtime_snapshots)
        for observed in result.get('system_image_snapshots', []):
            raw, identity = _raw(Path(observed['binding']['path']), 8 << 20)
            require(identity == observed['identity'] and len(raw) == observed['binding']['bytes']
                and hashlib.sha256(raw).hexdigest() == observed['binding']['sha256'],
                'Original named system image raw and identity after cleanup')
        result['system_images_after_cleanup_raw_current_verified'] = True
    except BaseException as error:
        fail('terminal_raw_recheck', error)
    ended = time.perf_counter_ns()
    if ended > deadline:
        fail('observed_wall_budget', ValueError('Observed total CPU wall time exceeds 20 seconds'))
    if not result['cleanup']['observed_within_2s']:
        fail('observed_cleanup_budget', ValueError('Observed shared cleanup exceeds 2 seconds'))
    result.update(ended_perf_ns=ended, observed_wall_seconds=(ended - started) / 1e9,
        observed_wall_within_20s=ended <= deadline, first_error=result['failures'][0] if result['failures'] else None,
        secondary_errors=result['failures'][1:], automatic_retries=0,
        original_runtime_caps_changed=False, named_system_images_observed_only=True,
        framework_dependency_closure=False, framework_imports=0, gpu_queries=0, model_calls=0,
        checkpoint_reads=0, material_reads=0,
        source_raw_current_verified=result.get('source_after_cleanup_snapshot') == source_snapshot,
        source_after_cleanup_raw_current_verified=result.get('source_after_cleanup_snapshot') == source_snapshot,
        child_execution_mode='HELD_RAW_BOOTSTRAP_REQUIRED',
        children_execute_verified_held_source=len(result['ready_observations']) == 2,
        loaded_image_memory_hash_verified=False,
        physical_release_scope=dict(processes=[worker_pid, descendant_pid],
            owned_handles=['original_pi_process', 'original_pi_thread', 'descendant_query', 'original_job'],
            excludes_framework_DLL_memory_and_VRAM=True))
    if positive and not result['failures'] and result['physical_release_within_2s'] and ended <= deadline:
        result['status'] = 'PASS_WINDOWS_CPU_SYSTEM_ABI_AND_OWNED_TREE_STOP'
    _publish('runtime_actual_v1.json', result, terminal=True)
    return result


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True))
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
