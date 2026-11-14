"""E199 raw source bootstrap; one owned STOP, no model admission."""
from pathlib import Path
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
import stat
import sys
import types

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e199_native_forced_stop_20261011'
OUT = ROOT / NAMESPACE
SOURCE = 'assets/development_sampling_native_forced_stop_bootstrap_v1.py'
SCHEMA = 'e199_native_forced_stop_protocol_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
DIAGNOSTIC_CAPS = dict(wall_seconds=60, host_rss_bytes=512 << 20)
OUTER_WATCHDOG = dict(wall_seconds=90, host_rss_bytes=512 << 20,
                     poll_seconds=.01, cleanup_seconds=2)
FORCED_STOP = dict(ready_required=True, requests_allowed=1, cooperative_grace_seconds=5,
    deadline_anchor='original_publish_before_qpc_tick', termination_exit_code=2,
    worker_behavior='IGNORE_STOP_AFTER_READY', cleanup_seconds=2, atomic_publication=True)
PARENT = 'assets/development_sampling_native_forced_stop_parent_v1.py'
WORKER = 'assets/development_sampling_native_forced_stop_worker_v1.py'
CONTEXT_SCHEMA = 'e199_original_native_forced_stop_context_v1'
READY_SCHEMA = 'e199_native_forced_stop_ready_v1'
STOP_SCHEMA = 'e199_native_forced_stop_request_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def read_raw(path, maximum):
    path = Path(path)
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain bootstrap ancestry')
    before = identity(path.lstat())
    require(stat.S_ISREG(path.lstat().st_mode) and 0 < before['size'] <= maximum,
            'Bounded positive bootstrap file')
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Original bootstrap open handle')
        raw = stream.read(before['size']+1)
        require(identity(os.fstat(stream.fileno())) == before, 'Original bootstrap handle unchanged')
    require(identity(path.lstat()) == before and len(raw) == before['size'], 'Original bootstrap path unchanged')
    return raw, before


def strict_json(raw):
    def pairs(rows):
        value = {}
        for key, item in rows:
            require(key not in value, 'Duplicate metadata key')
            value[key] = item
        return value
    value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite metadata')))
    json.dumps(value, allow_nan=False)
    return value


def capture_metadata(name):
    require(name in ('request_v1.json', 'worker_ready_v1.json', 'STOP.json'),
            'Fixed original diagnostic metadata only')
    raw, current = read_raw(OUT/name, 2 << 20)
    return dict(value=strict_json(raw), identity=current,
        binding=dict(path=NAMESPACE+'/'+name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))


def publish_atomic(name, value):
    pending_names = {'request_v1.json':'request.pending.json',
        'worker_ready_v1.json':'worker_ready.pending.json', 'STOP.json':'STOP.pending.json'}
    require(os.name == 'nt' and name in pending_names, 'Fixed Windows non-replacing publication')
    from assets import development_sampling_native_reference_support_v2 as support
    raw = (support.canonical(value)+'\n').encode('utf8')
    require(0 < len(raw) <= 2 << 20 and support.export_bytes(OUT)+len(raw)+support.SEAL_RESERVE
        <= CAPS['raw_export_bytes'], 'Bounded one metadata publication')
    final, pending = OUT/name, OUT/pending_names[name]
    try: final.lstat()
    except FileNotFoundError: pass
    else: raise RuntimeError('Final original metadata already exists')
    facts = dict(accepted=False, publication_attempts=1, automatic_retries=0,
        publication_method='EXCLUSIVE_PENDING_FSYNC_WINDOWS_NONREPLACING_RENAME',
        pending_path=pending.relative_to(ROOT).as_posix(), final_path=final.relative_to(ROOT).as_posix(),
        pending_fd_before_identity=None, pending_fd_after_identity=None,
        pending_source_capture=None, final_capture=None, directory_fsync_observed=False)
    try:
        with pending.open('xb', buffering=0) as stream:
            before = identity(os.fstat(stream.fileno())); facts['pending_fd_before_identity'] = before
            require(stream.write(raw) == len(raw), 'Complete original pending write')
            stream.flush(); os.fsync(stream.fileno())
            after = identity(os.fstat(stream.fileno())); facts['pending_fd_after_identity'] = after
            require((before['device'],before['inode']) == (after['device'],after['inode']),
                    'Original pending fd remains unchanged')
        pending_raw, pending_identity = read_raw(pending, 2 << 20)
        require(pending_raw == raw and (pending_identity['device'],pending_identity['inode'],pending_identity['size'])
            == (after['device'],after['inode'],len(raw)), 'Pending path joins original written fd')
        facts['pending_source_capture'] = dict(value=strict_json(pending_raw), identity=pending_identity,
            binding=dict(path=pending.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        os.rename(pending, final)
        captured = capture_metadata(name); facts['final_capture'] = captured
        require(captured['value'] == value and captured['binding']['sha256'] == hashlib.sha256(raw).hexdigest()
            and (captured['identity']['device'],captured['identity']['inode'],captured['identity']['size'])
            == (after['device'],after['inode'],len(raw)), 'Final name joins the original pending inode and bytes')
        facts['accepted'] = True
        return facts
    except BaseException as error:
        error.atomic_publication_observation = facts
        raise


def validate_context(value, protocol):
    keys = {'schema','descriptor','owner','worker','command','job_name','query_handle',
        'source_bindings','source_snapshot','runtime_profile','runtime_snapshot','caps'}
    require(type(value) is dict and set(value) == keys and value['schema'] == CONTEXT_SCHEMA,
            'Exact resource-only original context metadata')
    require(value['source_snapshot'] == protocol['sources']
        and value['source_bindings'] == [row['binding'] for row in protocol['sources']]
        and value['runtime_profile'] == protocol['runtime_profile']
        and value['runtime_snapshot'] == protocol['runtime_snapshot'] and value['caps'] == CAPS,
        'Same exact original source/runtime/resource contracts')
    d, owner, worker = value['descriptor'], value['owner'], value['worker']
    descriptor_keys={'schema','backend','host_id','boot_id','frequency_hz','owner_nonce','owner_pid',
        'owner_create_time','owner_start_tick','owner_deadline_tick','wall_seconds'}
    require(type(d) is dict and set(d)==descriptor_keys and d['schema']=='development_sampling_owned_qpc_clock_v1'
        and d['backend']=='WINDOWS_QPC_RAW_V1' and all(type(d[k]) is str and d[k] for k in ('host_id','boot_id'))
        and type(d['frequency_hz']) is int and d['frequency_hz']>0
        and type(d['wall_seconds']) is int and d['wall_seconds']==900
        and all(type(d[k]) is int and d[k]>0 for k in ('owner_pid','owner_start_tick','owner_deadline_tick'))
        and d['owner_deadline_tick']==d['owner_start_tick']+900*d['frequency_hz']
        and type(d['owner_create_time']) is float and math.isfinite(d['owner_create_time'])
        and type(d['owner_nonce']) is str and len(d['owner_nonce'])==32
        and all(c in '0123456789abcdef' for c in d['owner_nonce']), 'Exact typed original native owner descriptor')
    require(type(d) is dict and d['wall_seconds'] == 900 and d['owner_pid'] == owner['pid']
        and d['owner_create_time'] == owner['create_time']
        and worker['parent_pid'] == owner['pid'] and worker['pid'] != owner['pid']
        and value['job_name'] == 'DUPLICATED_ORIGINAL_JOB_'+d['owner_nonce']
        and type(value['query_handle']) is int and value['query_handle'] > 0,
        'Original producer, direct worker and query-handle metadata join')
    expected = [protocol['runtime_profile']['base_executable'],'-I','-S','-B',str(ROOT/WORKER),
                '--native-forced-stop-worker']
    require(value['command'] == expected, 'One direct original isolated worker command')
    for observed in (owner,worker):
        require(type(observed) is dict and set(observed) ==
            {'pid','create_time','executable','parent_pid','native_create_time_100ns'}
            and all(type(observed[key]) is int and observed[key] > 0
                for key in ('pid','parent_pid','native_create_time_100ns'))
            and type(observed['create_time']) is float and math.isfinite(observed['create_time'])
            and os.path.normcase(observed['executable']) == os.path.normcase(expected[0]),
            'Original complete native process identity')
    return value


def observe_active(api, process_handle, job_handle, expected, original_binding):
    """Saved raw observations only; never constructs an execution capability."""
    c,w,k = api
    facts = dict(active=False, exit_code=None, pid=None, native_create_time_100ns=None,
        in_job=False, member_ids=None, original_binding=original_binding, calls=[])
    def call(name, args, arguments, values):
        c.set_last_error(0)
        returned = getattr(k,name)(*args); last = int(c.get_last_error())
        facts['calls'].append(dict(api=name,arguments=arguments,status='RETURNED',
            return_value=int(returned),last_error=last,values=values()))
        require(bool(returned), 'Original native API failed: '+name)
        return returned
    try:
        flags = w.DWORD()
        call('GetHandleInformation',[w.HANDLE(process_handle),c.byref(flags)],
             dict(handle=process_handle),lambda:dict(flags=int(flags.value)))
        call('GetHandleInformation',[w.HANDLE(job_handle),c.byref(flags)],
             dict(handle=job_handle),lambda:dict(flags=int(flags.value)))
        pid = call('GetProcessId',[w.HANDLE(process_handle)],dict(handle=process_handle),lambda:{})
        facts['pid'] = int(pid)
        birth,exit_time,kernel,user = w.FILETIME(),w.FILETIME(),w.FILETIME(),w.FILETIME()
        call('GetProcessTimes',[w.HANDLE(process_handle),c.byref(birth),c.byref(exit_time),c.byref(kernel),c.byref(user)],
            dict(handle=process_handle),lambda:dict(native_create_time_100ns=(int(birth.dwHighDateTime)<<32)|int(birth.dwLowDateTime)))
        facts['native_create_time_100ns']=(int(birth.dwHighDateTime)<<32)|int(birth.dwLowDateTime)
        code=w.DWORD()
        call('GetExitCodeProcess',[w.HANDLE(process_handle),c.byref(code)],dict(handle=process_handle),lambda:dict(exit_code=int(code.value)))
        facts['exit_code']=int(code.value)
        belongs=w.BOOL()
        call('IsProcessInJob',[w.HANDLE(process_handle),w.HANDLE(job_handle),c.byref(belongs)],
            dict(process_handle=process_handle,job_handle=job_handle),lambda:dict(in_job=bool(belongs.value)))
        facts['in_job']=bool(belongs.value)
        raw=c.create_string_buffer(8+c.sizeof(c.c_size_t)*64)
        call('QueryInformationJobObject',[w.HANDLE(job_handle),3,raw,c.sizeof(raw),None],
            dict(job_handle=job_handle,information_class=3),lambda:dict(assigned=int(c.c_ulong.from_buffer(raw,0).value),count=int(c.c_ulong.from_buffer(raw,4).value)))
        assigned,count=int(c.c_ulong.from_buffer(raw,0).value),int(c.c_ulong.from_buffer(raw,4).value)
        require(assigned==count and count<=64,'Complete bounded original Job members')
        facts['member_ids']=sorted(int(pid) for pid in (c.c_size_t*count).from_buffer(raw,8))
        call('GetExitCodeProcess',[w.HANDLE(process_handle),c.byref(code)],dict(handle=process_handle),lambda:dict(exit_code=int(code.value)))
        require(facts['pid']==expected['pid'] and facts['native_create_time_100ns']==expected['native_create_time_100ns']
            and facts['exit_code']==int(code.value)==259 and facts['in_job'] is True
            and facts['member_ids']==[expected['pid']], 'Original same birth ACTIVE direct single Job worker')
        facts['active']=True
        return facts
    except BaseException as error:
        error.original_active_observation=facts
        raise


def read_source(row):
    binding = row['binding']
    raw, current = read_raw(ROOT / binding['path'], 1 << 20)
    require(current == row['identity'] and len(raw) == binding['bytes']
        and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Original frozen source bytes/inode')
    return raw


def install_sources(rows):
    require(type(rows) is list and 1 <= len(rows) <= 128, 'Bounded complete project source rows')
    modules = {}
    for row in rows:
        path = row['binding']['path']
        require(type(path) is str and ':' not in path and '\\' not in path and not path.startswith('/')
                and all(part not in ('', '.', '..') for part in path.split('/')), 'Confined source path')
        if path.startswith('assets/') and path.endswith('.py'):
            name = path[:-3].replace('/', '.')
            require(name not in modules, 'One source per declared module')
            modules[name] = row
    require(not any(name in sys.modules for name in ('assets', 'models', 'datasets', 'utils', 'torch', 'numpy')),
            'Fresh isolated project/framework namespace')
    owned = {}
    class Loader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            require(self.name not in owned, 'No project reload')
            module.__file__, module.__cached__ = str(ROOT / self.row['binding']['path']), None
            raw = read_source(self.row)
            exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
            read_source(self.row)
            owned[self.name] = self.row['binding']
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            head = fullname.split('.')[0]
            require(head not in ('models', 'datasets', 'utils', 'trainers', 'torch', 'numpy',
                'cv2', 'pynvml', 'nvidia', 'requests', 'paramiko'), 'Model/device/network import refused')
            if head != 'assets':
                return None
            require(target is None and fullname in modules, 'Only declared project leaves without reload')
            return importlib.util.spec_from_file_location(fullname,
                str(ROOT / modules[fullname]['binding']['path']), loader=Loader(fullname, modules[fullname]))
    package = types.ModuleType('assets')
    package.__path__, package.__package__ = [], 'assets'
    sys.modules['assets'] = package
    finder = Finder()
    finder.owned_modules = owned
    sys.meta_path.insert(0, finder)
    return finder


def load():
    require(os.name == 'nt' and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,
            'Direct isolated no-site Windows process required')
    raw, unused = read_raw(OUT / 'protocol_v1.json', 2 << 20)
    protocol = strict_json(raw)
    protocol_binding = dict(path=NAMESPACE+'/protocol_v1.json', bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest())
    require(protocol['schema'] == SCHEMA and protocol['caps'] == CAPS
        and protocol['diagnostic_caps'] == DIAGNOSTIC_CAPS
        and all(type(value) is int for value in protocol['caps'].values())
        and all(type(value) is int for value in protocol['diagnostic_caps'].values()),
        'Exact typed native resource-only protocol')
    require(type(protocol['forced_stop']) is dict and set(protocol['forced_stop']) == set(FORCED_STOP)
        and all(type(protocol['forced_stop'][key]) is type(value)
            and protocol['forced_stop'][key] == value for key, value in FORCED_STOP.items())
        and type(protocol['outer_watchdog']) is dict
        and set(protocol['outer_watchdog']) == set(OUTER_WATCHDOG)
        and all(type(protocol['outer_watchdog'][key]) is type(value)
            and protocol['outer_watchdog'][key] == value for key, value in OUTER_WATCHDOG.items()),
        'Immutable typed one-request STOP and original outer watchdog limits')
    require(type(protocol['sources']) is list and len(protocol['sources']) == 36
        and len({row['binding']['path'] for row in protocol['sources']}) == 36
        and {SOURCE,PARENT,WORKER,'assets/probe_development_sampling_native_forced_stop_v1.py',
             'tests/regression/development_sampling_native_forced_stop_v1_checks.py'}
            <= {row['binding']['path'] for row in protocol['sources']}, 'Exact fresh thirty-six-source closure')
    require(os.environ.get('E199_NATIVE_FORCED_STOP_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed forced-stop-only environment')
    for row in protocol['sources']:
        read_source(row)
    own = [row for row in protocol['sources'] if row['binding']['path'] == SOURCE]
    require(len(own) == 1, 'Bound bootstrap original source')
    read_source(own[0])
    actors = {'--native-forced-stop-parent': 'assets/development_sampling_native_forced_stop_parent_v1.py',
              '--native-forced-stop-worker': 'assets/development_sampling_native_forced_stop_worker_v1.py'}
    require(len(sys.argv) == 2 and sys.argv[1] in actors
            and str(Path(sys.argv[0]).absolute()) == str(ROOT / actors[sys.argv[1]]),
            'Exact direct original parent or worker entry')
    actor = [row for row in protocol['sources'] if row['binding']['path'] == actors[sys.argv[1]]]
    require(len(actor) == 1, 'One original direct actor source')
    read_source(actor[0])
    finder = install_sources(protocol['sources'])
    from assets import development_sampling_native_reference_support_v2 as support
    review = support.read_json(OUT / 'source_peer_review_v1.json')
    require(review['status'] == 'PASS' and not review['blocking_findings']
            and review['sources'] == protocol['sources']
            and review['protocol_binding'] == protocol_binding, 'Exact completed source review')
    controls = support.read_json(OUT / 'control_receipt_v1.json')
    marker = support.read_json(OUT / 'controls_consumed_v1.json')
    require(marker == dict(attempt=1, automatic_retries=0, protocol_binding=protocol_binding)
            and type(marker['attempt']) is int and type(marker['automatic_retries']) is int,
            'One original protocol-bound controls attempt')
    marker_raw, unused = read_raw(OUT / 'controls_consumed_v1.json', 128 << 10)
    marker_binding = dict(path=NAMESPACE+'/controls_consumed_v1.json', bytes=len(marker_raw),
                          sha256=hashlib.sha256(marker_raw).hexdigest())
    require(controls['status'] == 'PASS' and controls['tests'] == 10
            and controls['failures'] == controls['errors'] == controls['skipped'] == 0
            and all(type(controls[key]) is int for key in ('tests','failures','errors','skipped'))
            and controls['protocol_binding'] == protocol_binding
            and controls['control_marker_binding'] == marker_binding
            and controls['sources'] == protocol['sources'], 'Unique exact complete source controls first')
    return support, protocol, finder


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False)
