"""E225 staged reader candidate: bound full worker checks with secondary diagnostic timing.

Native activation remains disabled until a fresh, reviewed execution protocol exists.
The comparison clone is a source contract reference; real candidate checks use the
instrumented body with the same fresh resource observations and order.
"""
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
import copy
import ast
import struct
import time
import weakref

def _stable_code_key(code):
    """Compare content, including locations; immutable reference sharing is irrelevant."""
    nodes = 0
    size = 0
    def value(item, depth):
        nonlocal nodes, size
        nodes += 1
        if depth > 64 or nodes > 100000:
            raise ValueError("Code-content traversal budget")
        kind = type(item)
        if item is None:
            return ("none",)
        if item is Ellipsis:
            return ("ellipsis",)
        if kind is bool:
            return ("bool", item)
        if kind is int:
            size += max(1, (item.bit_length()+7)//8)
            result = ("int", item)
        elif kind is float:
            result = ("float", struct.pack("!d", item))
            size += 8
        elif kind is complex:
            result = ("complex", struct.pack("!dd", item.real, item.imag))
            size += 16
        elif kind in (str, bytes):
            size += len(item.encode("utf8", "surrogatepass")) if kind is str else len(item)
            result = ("str" if kind is str else "bytes", item)
        elif kind in (tuple, frozenset):
            children = tuple(value(part, depth+1) for part in item)
            result = ("tuple", children) if kind is tuple else ("frozenset", tuple(sorted(children)))
        elif kind is types.CodeType:
            result = ("code", tuple(value(getattr(item, name), depth+1) for name in (
                "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
                "co_stacksize", "co_flags", "co_code", "co_consts", "co_names", "co_varnames",
                "co_filename", "co_name", "co_firstlineno", "co_lnotab", "co_freevars", "co_cellvars")))
        else:
            raise ValueError("Unsupported compiled constant type: "+kind.__name__)
        if size > 4 << 20:
            raise ValueError("Code-content byte budget")
        return result
    if type(code) is not types.CodeType:
        raise ValueError("Original CodeType required")
    return value(code, 0)



ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e247_native_entry_candidate_20261013'
NATIVE_ACTIVATION_ENABLED = False
OUT = ROOT / NAMESPACE
SOURCE = 'assets/development_sampling_native_model_init_bootstrap_v24.py'
SCHEMA = 'e229_staged_native_protocol_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
DIAGNOSTIC_CAPS = dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0)
OUTER_WATCHDOG = dict(wall_seconds=270, host_rss_bytes=4 << 30,
                     poll_seconds=.01, cleanup_seconds=2)
MODEL_INIT = dict(stage_initial='TARGET_QUERY_ONLY', stage_model='MODEL_INIT_ONLY', field_calls=0,
    expires_from_original_owner_start_seconds=240, full_job_authority=False,
    reference_authority=False, scientific_journal_authority=False)
DEBUG_LAUNCH_POLICY = dict(worker_creation_flags=13, parent_creation_flags=12,
    debugger='ORIGINAL_PARENT_CREATING_THREAD', job='BORROW_ORIGINAL_REGISTERED_JOB',
    create_gate='FULL_NATIVE_IDENTITY_BEFORE_CONTINUE', worker_boundary='WAIT_FOR_ORIGINAL_SINGLETON',
    maximum_roles=3, maximum_events=10000, maximum_normal_events=9000, maximum_cleanup_events=1000,
    maximum_member_queries=64000, maximum_cleanup_member_queries=4096, maximum_saved_member_samples=64,
    observed_tree_rss_bytes=4 << 30,
    kernel_commit_limit_added=False, actual_authority=False)

PARENT = 'assets/development_sampling_native_model_init_parent_v24.py'
WORKER = 'assets/development_sampling_native_model_init_worker_v24.py'
CONTEXT_SCHEMA = 'e200_original_native_model_init_context_v1'
READY_SCHEMA = 'e200_native_model_init_ready_v1'
STOP_SCHEMA = 'e200_native_model_init_stop_v1'
PROCESS_PARENT_QUERY_RECEIPT_CAP = 64
EXPORT_OBSERVATION_POLICY = dict(
    helper='assets/development_sampling_export_size_v2.py', namespace=NAMESPACE,
    directory_cache_scope='ONE_CALL_FIRST_USE_ONLY', persistent_cache=False,
    lexical_cache='ONE_WALK_BASE_WITHIN_ONE_CALL_METADATA_FREE',
    file_observations=['lstat','stat_follow_symlinks_false','final_stat'],
    pending_disappearance_rule='FILENAME_CONTAINS_PENDING_FILE_NOT_FOUND_ANY_ORIGIN',
    atomic_snapshot=False, repeated_directory_observation_equivalent=False,
    observation_only=True, actual_authority=False)



GATE_SOURCE = 'assets/development_sampling_native_activation_gate_v7.py'
GATE_MODULE = 'assets.development_sampling_native_activation_gate_v7'


def _read_activation_source(path, maximum):
    path = Path(path).absolute()
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise RuntimeError('Plain activation input ancestry required')
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= maximum:
        raise RuntimeError('Finite ordinary activation input required')
    def identity(value):
        return dict(device=value.st_dev,inode=value.st_ino,size=value.st_size,
                    mtime_ns=value.st_mtime_ns,ctime_ns=value.st_ctime_ns)
    before = identity(info)
    with path.open('rb') as stream:
        if identity(os.fstat(stream.fileno())) != before:
            raise RuntimeError('Original held activation input identity required')
        raw = stream.read(maximum+1)
        if identity(os.fstat(stream.fileno())) != before:
            raise RuntimeError('Stable activation input handle required')
    if identity(path.lstat()) != before or len(raw) != before['size']:
        raise RuntimeError('Stable complete activation input bytes required')
    return raw,before


def _activation_json(raw):
    def pairs(items):
        value = {}
        for key,item in items:
            if key in value: raise RuntimeError('Duplicate activation metadata key')
            value[key] = item
        return value
    return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(RuntimeError('Nonfinite activation metadata')))


def _verify_activation_gate_namespace(module, raw, row):
    if (type(module) is not types.ModuleType or sys.modules.get(GATE_MODULE) is not module
            or module.__name__ != GATE_MODULE or module.__file__ != str(ROOT/GATE_SOURCE)
            or vars(module).get('__held_source_namespace__') is not vars(module)
            or vars(module).get('__held_source_binding__') != row['binding']
            or vars(module).get('__held_source_identity__') != row['identity']):
        raise RuntimeError('Original raw canonical activation gate ownership required')
    compiled = compile(raw,str(ROOT/GATE_SOURCE),'exec',dont_inherit=True)
    held = vars(module).get('__held_source_code__')
    if type(held) is not types.CodeType or _stable_code_key(held) != _stable_code_key(compiled):
        raise RuntimeError('Activation gate original held module code required')
    codes = {}
    def collect(code):
        for value in code.co_consts:
            if type(value) is types.CodeType:
                codes.setdefault((value.co_name,value.co_firstlineno),[]).append(_stable_code_key(value))
                collect(value)
    collect(compiled)
    def check(function):
        if (type(function) is not types.FunctionType or function.__globals__ is not vars(module)
                or _stable_code_key(function.__code__) not in codes.get(
                    (function.__code__.co_name,function.__code__.co_firstlineno),())):
            raise RuntimeError('Current activation gate function code differs from held source')
    for node in ast.parse(raw,filename=str(ROOT/GATE_SOURCE)).body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            check(vars(module).get(node.name))
        elif isinstance(node,ast.ClassDef):
            owner = vars(module).get(node.name)
            if not isinstance(owner,type) or owner.__module__ != GATE_MODULE:
                raise RuntimeError('Original activation gate class identity required')
            for member in node.body:
                if isinstance(member,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    value = vars(owner).get(member.name)
                    if isinstance(value,(classmethod,staticmethod)): value = value.__func__
                    if isinstance(value,property):
                        for function in (value.fget,value.fset,value.fdel):
                            if function is not None: check(function)
                    else: check(value)
    anchors = vars(module).get('__held_source_ownership__')
    if type(anchors) is not dict or anchors.get('namespace') is not vars(module):
        raise RuntimeError('Original activation namespace ownership anchor required')
    original = anchors.get('originals')
    if (type(original) is not dict or not {'_KEY','_TOKENS','NativeEntryToken'} <= set(original)
            or any(vars(module).get(name) is not value for name,value in original.items())):
        raise RuntimeError('Activation private issuer/registry/function identities changed')
    return module


def _load_canonical_activation_gate():
    if 'assets' in sys.modules or any(name.startswith('assets.') for name in sys.modules):
        raise RuntimeError('Explicit native CLI requires a fresh raw gate namespace')
    protocol_raw,unused = _read_activation_source(OUT/'protocol_v1.json',2 << 20)
    protocol = _activation_json(protocol_raw)
    if (type(protocol) is not dict or protocol.get('schema') != 'e229_staged_native_protocol_v1'
            or protocol.get('native_execution_authorized') is not True
            or protocol.get('execution_scope') != 'MODEL_INIT_ZERO_FORWARD'
            or type(protocol.get('sources')) is not list or not 0 < len(protocol['sources']) <= 128):
        raise RuntimeError('Explicit bounded original native protocol required before raw gate load')
    rows = [row for row in protocol['sources'] if type(row) is dict
        and type(row.get('binding')) is dict and row['binding'].get('path') == GATE_SOURCE]
    if len(rows) != 1: raise RuntimeError('One protocol-bound activation gate source required')
    row = rows[0]
    if (set(row) != {'binding','identity'} or set(row['binding']) != {'path','bytes','sha256'}
            or type(row['binding']['bytes']) is not int or not 0 < row['binding']['bytes'] <= 1 << 20
            or type(row['binding']['sha256']) is not str or len(row['binding']['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in row['binding']['sha256'])
            or type(row['identity']) is not dict
            or set(row['identity']) != {'device','inode','size','mtime_ns','ctime_ns'}
            or any(type(value) is not int for value in row['identity'].values())):
        raise RuntimeError('Exact typed bound gate row required before code load')
    raw,identity = _read_activation_source(ROOT/GATE_SOURCE,1 << 20)
    if (identity != row['identity'] or len(raw) != row['binding']['bytes']
            or hashlib.sha256(raw).hexdigest() != row['binding']['sha256']):
        raise RuntimeError('Current activation gate raw source and identity required')
    compiled = compile(raw,str(ROOT/GATE_SOURCE),'exec',dont_inherit=True)
    module = types.ModuleType(GATE_MODULE)
    module.__package__,module.__cached__,module.__file__ = 'assets',None,str(ROOT/GATE_SOURCE)
    sys.modules[GATE_MODULE] = module
    exec(compiled,module.__dict__)
    after,after_identity = _read_activation_source(ROOT/GATE_SOURCE,1 << 20)
    if after != raw or after_identity != identity:
        raise RuntimeError('Activation gate raw source changed during execution')
    module.__held_source_binding__ = copy.deepcopy(row['binding'])
    module.__held_source_identity__ = copy.deepcopy(identity)
    module.__held_source_namespace__ = module.__dict__
    module.__held_source_code__ = compiled
    original_names = {'_KEY','_TOKENS','NativeEntryToken'} | {node.name for node in
        ast.parse(raw).body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
    module.__held_source_ownership__ = dict(namespace=module.__dict__,
        originals={name:vars(module)[name] for name in original_names})
    return _verify_activation_gate_namespace(module,raw,row)


def _require_candidate_activation(activation_token=None, operation='load', consume=False):
    gate = sys.modules.get(GATE_MODULE)
    if type(gate) is not types.ModuleType:
        raise RuntimeError('Original canonical activation gate and bound native entry token required')
    role = gate.role_of(activation_token)
    if role not in ('parent','worker') or operation == 'register' and role != 'worker':
        raise RuntimeError('Original native bootstrap role required')
    return gate.require_entry(activation_token, role=role, operation=operation,
        actor_source=SOURCE, consume=consume, root=ROOT)

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def read_raw(path, maximum, *, allow_empty=False):
    path = Path(path)
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain bootstrap ancestry')
    before = identity(path.lstat())
    require(stat.S_ISREG(path.lstat().st_mode) and (before['size'] > 0 or allow_empty) and before['size'] <= maximum,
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


def export_bytes():
    """Observe the fixed namespace afresh under the declared first-use policy."""
    from assets import development_sampling_export_size_v2 as metadata
    return metadata.export_bytes(OUT)


def publish_atomic(name, value):
    pending_names = {'request_v1.json':'request.pending.json',
        'worker_ready_v1.json':'worker_ready.pending.json', 'STOP.json':'STOP.pending.json'}
    require(os.name == 'nt' and name in pending_names, 'Fixed Windows non-replacing publication')
    from assets import development_sampling_native_reference_support_v5 as support
    raw = (support.canonical(value)+'\n').encode('utf8')
    require(0 < len(raw) <= 2 << 20 and export_bytes()+len(raw)+support.SEAL_RESERVE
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
                '--native-model-init-worker']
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
    raw, current = read_raw(ROOT / binding['path'], 1 << 20, allow_empty=binding['path']=='utils/__init__.py' and binding['bytes']==0)
    require(current == row['identity'] and len(raw) == binding['bytes']
        and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Original frozen source bytes/inode')
    return raw


MINIMUM_SOURCES = {
    'assets/development_sampling_preservation_scope_v1.py',
    'assets/development_sampling_native_custody_v4.py',
    'assets/development_sampling_owned_stop_v10.py',
    'assets/development_sampling_owned_job_construction_v1.py',
    'assets/development_sampling_native_execution_bridge_v1.py',
    'assets/development_sampling_current_native_protocol_v14.py',
    'assets/development_sampling_native_reader_adapter_v12.py',
    'assets/development_sampling_native_protocol_producer_v10.py',
    'assets/development_sampling_native_admission_plan_v1.py',
    'assets/development_sampling_guard_timing_v1.py',
    'assets/development_sampling_diagnostic_spans_v1.py',
    'assets/development_sampling_cleanup_ledger_shield_v1.py',
    SOURCE, PARENT, WORKER, GATE_SOURCE,
    'assets/development_sampling_preconstruction_forward_guard_v1.py',
    'assets/development_sampling_platform_shell_probe_guard_v1.py',
    'assets/probe_development_sampling_native_model_init_v24.py',
    'assets/development_sampling_identity_pass_v1.py',
    'assets/development_sampling_identity_plan_v1.py',
    'assets/development_sampling_process_observer_v2.py',
    'assets/development_sampling_export_size_v1.py',
    'assets/development_sampling_export_size_v2.py',
    'assets/development_sampling_model_init_admission_v24.py',
    'assets/development_sampling_actual_model_monitor_v24.py',
    'assets/development_sampling_native_gpu_target_v24.py',
    'assets/development_sampling_native_custody_v4.py',
    'assets/development_sampling_native_reference_support_v5.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_source_bound_model_init_backend_v25.py',
    'assets/development_sampling_inference_source_loader_v26.py',
    'assets/development_sampling_model_init_debug_pump_v3.py',
    'assets/development_sampling_native_process_roles_v2.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
    'assets/prepare_development_sampling_v1.py',
    'assets/development_sampling_full_material_v2.py',
    'models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py',
}
NATIVE_PROTOCOL_PRODUCER_READY = True
_CURRENT_READER_CPU_NAMESPACE = 'logs/e247_parent_receipt_cpu_20261013'
_CURRENT_READER_SOURCE = SOURCE
_BOOT = None
_REGISTER_ATTEMPTED = False
_ENTRY = None
_KEY = object()
_ENTRIES = weakref.WeakKeyDictionary()
PHASE_NAMES = frozenset({
    'worker_ready', 'material_capture', 'material_recheck_before_init', 'material_recheck_after_init',
    'model_material_read', 'model_cuda_postcheck', 'torch_import', 'bank_decode', 'model_state_dict_snapshot', 'target_verify',
    'inference_source_import', 'encoder_construct', 'checkpoint_load', 'model_cuda_transfer',
    'checkpoint_encoder_hash', 'model_state_tensor_hash', 'model_state_load', 'backend_initialized',
    'backend_cleanup', 'entry_retire', 'query_close', 'model_terminal_state_hash',
})
PHASE_STAGES = ('BEFORE', 'AFTER')
PHASE_EVENT_CAP = len(PHASE_NAMES) * len(PHASE_STAGES)
PHASE_LINE_CAP_BYTES = 2048


def validate_phase_request(name, stage):
    require(type(name) is str and name in PHASE_NAMES
        and type(stage) is str and stage in PHASE_STAGES, 'Exact bounded observation phase')
    return name, stage


def phase_contract():
    return dict(schema='e201_native_worker_phase_v1', names=sorted(PHASE_NAMES), stages=list(PHASE_STAGES),
        maximum_events=PHASE_EVENT_CAP, line_cap_bytes=PHASE_LINE_CAP_BYTES, output_fd=2,
        unbuffered_fd_write=True, fsync_claimed=False, observation_only=True, actual_authority=False,
        duplicate_behavior='RETURN_ORIGINAL_EVENT_WITHOUT_SAMPLING_OR_IO',
        errors_behavior='SAVE_FAILURE_WITHOUT_BLOCKING_CLEANUP', native_birth_freshly_requeried=False)


def validate_source_rows(rows):
    require(type(rows) is list and 0 < len(rows) <= 128, 'Bounded explicit source closure')
    paths = []
    for row in rows:
        require(type(row) is dict and set(row) == {'binding','identity'}, 'Exact source row')
        b, i = row['binding'], row['identity']
        require(type(b) is dict and set(b) == {'path','bytes','sha256'}
            and type(b['path']) is str and b['path'].endswith('.py')
            and '\\' not in b['path'] and not Path(b['path']).is_absolute()
            and '..' not in Path(b['path']).parts and Path(b['path']).as_posix() == b['path']
            and type(b['bytes']) is int and 0 <= b['bytes'] <= 1 << 20
            and (b['bytes'] > 0 or b['path'] == 'utils/__init__.py')
            and type(b['sha256']) is str and len(b['sha256']) == 64
            and all(c in '0123456789abcdef' for c in b['sha256']), 'Typed bounded source binding')
        require(type(i) is dict and set(i) == {'device','inode','size','mtime_ns','ctime_ns'}
            and all(type(i[k]) is int and i[k] > 0 for k in ('device','inode','mtime_ns','ctime_ns'))
            and type(i['size']) is int and i['size'] == b['bytes'], 'Original source identity')
        paths.append(b['path'])
    require(paths == sorted(set(paths)) and MINIMUM_SOURCES <= set(paths), 'Sorted unique mandatory source closure')
    require(sum(row['binding']['bytes'] for row in rows) <= 16 << 20,'Separate source raw input cap')
    return rows


def install_sources(rows):
    validate_source_rows(rows)
    name = 'assets.development_sampling_native_model_init_bootstrap_v24'
    original = sys.modules.get(name)
    gate = sys.modules.get(GATE_MODULE)
    require(type(original) is types.ModuleType and original.__dict__ is globals() and 'assets' not in sys.modules
        and type(gate) is types.ModuleType
        and not any(n.startswith('assets.') and n not in (name,GATE_MODULE) for n in sys.modules),
        'Only original raw bootstrap and gate in the fresh project namespace')
    gate_rows = [row for row in rows if row['binding']['path'] == GATE_SOURCE]
    require(len(gate_rows) == 1,'One original gate in the held source graph')
    _verify_activation_gate_namespace(gate,read_source(gate_rows[0]),gate_rows[0])
    modules = {r['binding']['path'][:-3].replace('/','.'):r for r in rows
               if r['binding']['path'].startswith('assets/') and not r['binding']['path'].endswith('/__init__.py')}
    owned = {name:copy.deepcopy(modules[name]['binding']),
        GATE_MODULE:copy.deepcopy(modules[GATE_MODULE]['binding'])}
    state = dict(frameworks_enabled=False, failure=None)
    def rejected(message):
        if state['failure'] is None:
            state['failure'] = dict(type='ImportError',message=message)
        raise ImportError(message)
    class Loader(importlib.abc.Loader):
        def __init__(self, module_name, row): self.name,self.row = module_name,row
        def create_module(self, spec): return None
        def exec_module(self, module):
            if state['failure'] is not None or self.name in owned:
                rejected('Original project source cannot restart after failure or reload')
            module.__file__,module.__cached__ = str(ROOT/self.row['binding']['path']),None
            try:
                raw = read_source(self.row)
                exec(compile(raw,module.__file__,'exec',dont_inherit=True),module.__dict__)
                read_source(self.row)
                require(state['failure'] is None,'Caught source denial remains terminal')
                owned[self.name] = copy.deepcopy(self.row['binding'])
            except BaseException as error:
                if state['failure'] is None:
                    state['failure'] = dict(type=type(error).__name__,message=str(error))
                raise
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            head = fullname.split('.')[0]
            if head in ('models','datasets','utils','trainers','requests','paramiko'):
                rejected('Unbound project/training/network import refused; inference has its own raw finder')
            if head in ('torch','numpy','cv2','tqdm','pynvml','nvidia','scipy','sklearn','einops') and not state['frameworks_enabled']:
                rejected('Framework import requires the canonical original native worker')
            if head != 'assets': return None
            if state['failure'] is not None or target is not None or fullname not in modules or fullname in owned:
                rejected('Only declared unused raw project leaves without reload')
            return importlib.util.spec_from_file_location(fullname,str(ROOT/modules[fullname]['binding']['path']),
                loader=Loader(fullname,modules[fullname]))
    package = types.ModuleType('assets'); package.__path__,package.__package__ = [],'assets'
    setattr(package,name.rsplit('.',1)[1],original)
    setattr(package,GATE_MODULE.rsplit('.',1)[1],gate); sys.modules['assets'] = package
    finder = Finder(); finder.owned_modules,finder.state = owned,state
    sys.meta_path.insert(0,finder)
    return finder


def _capture_current_reader_evidence(binding, filename, maximum):
    require(type(binding) is dict and set(binding) == {'path','bytes','sha256'}
        and binding['path'] == _CURRENT_READER_CPU_NAMESPACE+'/'+filename
        and type(binding['bytes']) is int and 0 < binding['bytes'] <= maximum
        and type(binding['sha256']) is str and len(binding['sha256']) == 64
        and all(c in '0123456789abcdef' for c in binding['sha256']),
        'Fixed bounded current reader evidence binding')
    raw, unused = read_raw(ROOT/binding['path'], maximum)
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Fresh original current reader evidence bytes and SHA')
    return raw


def _verify_current_reader_metadata(bundle, *, reader_role, payloads, bindings):
    if type(reader_role) is not str or reader_role not in ('bootstrap_load','worker_registration'):
        raise ValueError('Closed current reader role for this source')
    from assets import development_sampling_native_reader_adapter_v12 as adapter
    result = adapter.validate_reader_metadata(bundle, reader_role=reader_role,
                                              payloads=payloads, bindings=bindings)
    if not (type(result) is dict and result.get('status') == 'CURRENT_READER_METADATA_VALID_STAGED'
        and result.get('reader_role') == reader_role
        and all(result.get(name) is True for name in
            ('current_reader_proof_valid','source_catalog_verified','current_controls_verified','metadata_only'))
        and all(result.get(name) is False for name in
            ('native_authority_issued','capability_issued','can_launch','current_native_activation',
             'resource_ready','physical_inputs_observed','native_configuration_fresh_verified',
             'actor_loader_compatible','physical_resource_release_certified'))
        and result.get('native_protocol_producer_ready') is True
        and result.get('current_complete_CPU_controls_verified') is True
        and result.get('current_adapter_controls_cover_complete_native_50') is False
        and type(result.get('current_fresh_cases')) is int and result['current_fresh_cases'] == 54
        and type(result.get('retained_cases_counted')) is int and result['retained_cases_counted'] == 0):
        raise ValueError('Positive current reader metadata with no native authority is required')
    return result


def _read_current_reader_metadata(protocol, *, reader_role):
    """Recapture every current proof/source input; never cache registration evidence."""
    if type(reader_role) is not str or reader_role not in ('bootstrap_load','worker_registration'):
        raise ValueError('Closed current reader role before evidence I/O')
    from assets import development_sampling_current_native_protocol_v14 as current
    require(type(protocol) is dict, 'Typed current reader metadata input')
    descriptor = protocol if set(protocol) == {'current_reader_contract','reader_evidence','operational_envelope'} \
        else protocol.get('current_reader_descriptor')
    require(type(descriptor) is dict and set(descriptor) ==
        {'current_reader_contract','reader_evidence','operational_envelope'}, 'Closed current reader descriptor')
    contract, evidence, envelope = (descriptor[k] for k in
        ('current_reader_contract','reader_evidence','operational_envelope'))
    current.metadata._closed(evidence,
        ('protocol_binding','control_receipt_binding','marker_binding','stderr_binding','stdout_binding',
         'source_review_binding'), 'Closed current reader evidence pointers')
    if descriptor is not protocol:
        # A thin proof descriptor cannot replace the original native flat contracts.
        for name in ('schema','sources','source_count','source_count_cap','source_input_byte_cap',
            'runtime_profile','runtime_snapshot','caps','diagnostic_caps','outer_watchdog','model_init',
            'debug_launch_policy','export_observation_policy','phase_contract'):
            current.metadata._same(protocol[name], envelope[name], 'Same flat original reader field '+name)
    captured = {}
    for key, filename, maximum in (
        ('protocol_binding','protocol_v1.json',4 << 20),
        ('control_receipt_binding','control_receipt_v1.json',4 << 20),
        ('marker_binding','controls_consumed_v1.json',128 << 10),
        ('stderr_binding','controls_stderr_v1.txt',128 << 10),
        ('stdout_binding','controls_stdout_v1.txt',128 << 10),
        ('source_review_binding','source_peer_review_v1.json',512 << 10)):
        captured[key] = _capture_current_reader_evidence(evidence[key], filename, maximum)
    cpu_protocol = strict_json(captured['protocol_binding'])
    current_baseline = envelope.get('current_preservation_baseline_binding')
    current.metadata._binding(current_baseline)
    current.metadata._same(current_baseline['path'],
        _CURRENT_READER_CPU_NAMESPACE+'/preservation_baseline_v1.json','Fixed current preservation scope path')
    current.metadata._same(cpu_protocol['preservation_baseline_binding'],current_baseline,
        'Current preservation binding joins the actual CPU protocol')
    if descriptor is not protocol:
        current.metadata._same(protocol['current_preservation_baseline_binding'],current_baseline,
            'Flat current preservation binding joins reader envelope')
    current_baseline_raw = _capture_current_reader_evidence(current_baseline,
        'preservation_baseline_v1.json',4 << 20)
    control = strict_json(captured['control_receipt_binding'])
    require(type(control) is dict and {
        'status','tests','fresh_tests','retained_tests','control_attempts','failures','errors','skipped',
        'protocol_binding','raw_log_binding','raw_stdout_binding','control_marker_binding','source_review_binding',
        'current_contract_sha256','sources','case_facts','exact_named_headers','case_facts_match_named_methods',
        'native_jobs_created','native_process_launches','native_worker_launches','gpu_queries',
        'model_calls','optimizer_updates','issued_live_capabilities','torch_imported','arrays_decoded',
        'checkpoint_read','sealed_outputs_read','physical_inputs_observed','default_execution_changed',
        'actual_authority','can_launch','native_activation_enabled','native_execution_authorized',
        'native_protocol_producer_ready','real_native_completion_verified','actor_loader_compatible',
        'native_configuration_fresh_verified','physical_resource_release_certified',
        'current_adapter_controls_cover_complete_native_50'} <= set(control),
        'Original actual control receipt includes all unnormalized evidence fields')
    require(type(control['case_facts']) is dict and control['exact_named_headers'] is True
        and control['case_facts_match_named_methods'] is True and set(control['case_facts']) ==
        {name.split(' ',1)[0] for name in contract['control_contract']['cases']},
        'Original saved case facts match the current source catalog')
    current.metadata._same(cpu_protocol['frozen_probe_sources'], contract['blueprint']['frozen_probe_sources'],
                           'Same selected current reader source snapshots')
    rows = contract['blueprint']['frozen_probe_sources']
    current.metadata._source_rows(rows)
    payloads, bindings = {}, {}
    for row in rows:
        path = row['binding']['path']
        raw = read_source(row)
        require(type(raw) is bytes and len(raw) == row['binding']['bytes']
            and hashlib.sha256(raw).hexdigest() == row['binding']['sha256'], 'Fresh selected reader source bytes')
        payloads[path], bindings[path] = raw, copy.deepcopy(row['binding'])
    for key, expected in (('protocol_binding','protocol_binding'),('raw_log_binding','stderr_binding'),
        ('raw_stdout_binding','stdout_binding'),('control_marker_binding','marker_binding'),
        ('source_review_binding','source_review_binding')):
        current.metadata._same(control[key], evidence[expected], 'Actual control evidence pointer '+key)
    require(all(type(control[k]) is int and control[k] == expected for k, expected in
        (('tests',54),('fresh_tests',54),('retained_tests',0),('control_attempts',1)))
        and all(type(control[k]) is int for k in ('failures','errors','skipped')),
        'Actual typed current counts; retained controls cannot become fresh')
    current.metadata._same(control['current_contract_sha256'], current.canonical_contract_sha256(contract),
                           'Actual control receipt belongs to this current contract')
    current.metadata._same(control['sources'], contract['sources'], 'Actual current native source bindings')
    require(all(type(control[k]) is int and control[k] == 0 for k in
        ('native_jobs_created','native_process_launches','native_worker_launches','gpu_queries',
         'model_calls','optimizer_updates','issued_live_capabilities'))
        and all(control[k] is False for k in
        ('torch_imported','arrays_decoded','checkpoint_read','sealed_outputs_read','physical_inputs_observed',
         'default_execution_changed','actual_authority','can_launch','native_activation_enabled',
         'native_execution_authorized','real_native_completion_verified',
         'actor_loader_compatible','native_configuration_fresh_verified','physical_resource_release_certified',
         'current_adapter_controls_cover_complete_native_50')),
        'Actual saved controls retain all zero resource and no authority observations')
    require(control['native_protocol_producer_ready'] is True,
        'Native producer function is source-prepared; CPU evidence grants no execution authority')
    observations = dict(actual_native_jobs=control['native_jobs_created'],
        actual_native_processes=control['native_process_launches'],actual_gpu_queries=control['gpu_queries'],
        model_calls=control['model_calls'],optimizer_updates=control['optimizer_updates'],
        issued_live_capabilities=control['issued_live_capabilities'],arrays_decoded=control['arrays_decoded'],
        torch_imported=control['torch_imported'],checkpoint_payload_read=control['checkpoint_read'],
        sealed_outputs_read=control['sealed_outputs_read'],native_authority=control['actual_authority'],
        can_launch=control['can_launch'])
    receipt = dict(schema=current.RECEIPT_SCHEMA, status=control['status'],
        tests=control['tests'], fresh_tests=control['fresh_tests'], retained_tests=control['retained_tests'],
        failures=control['failures'], errors=control['errors'], skipped=control['skipped'],
        control_attempts=control['control_attempts'], protocol_binding=control['protocol_binding'],
        contract_sha256=control['current_contract_sha256'], sources=copy.deepcopy(control['sources']),
        log_binding=control['raw_log_binding'], stdout_binding=control['raw_stdout_binding'],
        marker_binding=control['control_marker_binding'], source_review_binding=control['source_review_binding'],
        observations=observations)
    require(_CURRENT_READER_SOURCE in bindings, 'Current reader source is explicitly captured')
    bundle = dict(current_contract=contract, control_receipt=receipt,
        marker_raw=captured['marker_binding'], stderr_raw=captured['stderr_binding'],
        stdout_raw=captured['stdout_binding'], protocol_binding=evidence['protocol_binding'],
        stderr_binding=evidence['stderr_binding'], stdout_binding=evidence['stdout_binding'],
        marker_binding=evidence['marker_binding'], source_review_raw=captured['source_review_binding'],
        source_review_binding=evidence['source_review_binding'], operational_envelope=envelope,
        reader_source_binding=copy.deepcopy(bindings[_CURRENT_READER_SOURCE]),
        cpu_protocol_raw=captured['protocol_binding'],
        current_preservation_baseline_raw=current_baseline_raw)
    return _verify_current_reader_metadata(bundle, reader_role=reader_role,
                                           payloads=payloads, bindings=bindings)


def load(activation_token=None):
    activation_gate_receipt = _require_candidate_activation(activation_token, operation='load', consume=False)
    global _BOOT
    require(_BOOT is None and os.name == 'nt' and sys.flags.isolated == 1
        and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1,
        'One direct isolated no-site Windows bootstrap')
    raw,unused = read_raw(OUT/'protocol_v1.json',2 << 20); protocol = strict_json(raw)
    require(protocol.get('native_execution_authorized') is True
        and protocol.get('execution_scope') == 'MODEL_INIT_ZERO_FORWARD',
        'CPU repair evidence cannot start a native actor or create a Job')
    closed_shell_environment = protocol.get('closed_shell_environment')
    require(type(closed_shell_environment) is dict and set(closed_shell_environment) == {'COMSPEC'}
        and type(closed_shell_environment['COMSPEC']) is str
        and closed_shell_environment['COMSPEC'] == r'C:\Windows\System32\cmd.exe'
        and type(protocol.get('debug_system_directory')) is str
        and closed_shell_environment['COMSPEC'] == protocol['debug_system_directory']+r'\cmd.exe',
        'Closed explicit System32 shell environment joins the bound debug directory')
    require(os.environ.get('COMSPEC') == closed_shell_environment['COMSPEC'],
        'Current native actor has the exact bound System32 COMSPEC')
    protocol_binding = dict(path=NAMESPACE+'/protocol_v1.json',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    require(protocol['schema'] == SCHEMA and protocol['caps'] == CAPS
        and protocol['diagnostic_caps'] == DIAGNOSTIC_CAPS
        and all(type(v) is int for v in protocol['caps'].values())
        and all(type(v) is int for v in protocol['diagnostic_caps'].values()), 'Exact original and narrow typed caps')
    for key,expected in (('outer_watchdog',OUTER_WATCHDOG),('model_init',MODEL_INIT)):
        require(type(protocol[key]) is dict and set(protocol[key]) == set(expected)
            and all(type(protocol[key][k]) is type(v) and protocol[key][k] == v for k,v in expected.items()),
            'Immutable staged initialization and outer limits')
    require(type(protocol['control_tests']) is int and protocol['control_tests'] == 54
        and type(protocol['fresh_control_tests']) is int and protocol['fresh_control_tests'] == 54
        and type(protocol['retained_control_tests']) is int and protocol['retained_control_tests'] == 0
        and protocol['default_execution_changed'] is False and protocol['training_admission'] == 'NO_GO'
        and protocol['full_gradient_scientific_completions'] == '0/2', 'No research authority or default mutation')
    require(type(protocol['debug_launch_policy']) is dict and set(protocol['debug_launch_policy'])==set(DEBUG_LAUNCH_POLICY)
        and all(type(protocol['debug_launch_policy'][key]) is type(value)
            and protocol['debug_launch_policy'][key]==value for key,value in DEBUG_LAUNCH_POLICY.items()),
        'Separate closed actual debug launch policy; original runtime profile remains unchanged')
    validate_source_rows(protocol['sources'])
    require(os.environ.get('E200_NATIVE_MODEL_INIT_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed initial model-init-only environment')
    for row in protocol['sources']: read_source(row)
    actors = {'--native-model-init-parent':PARENT,'--native-model-init-worker':WORKER}
    require(len(sys.argv) == 2 and sys.argv[1] in actors
        and str(Path(sys.argv[0]).absolute()) == str(ROOT/actors[sys.argv[1]]), 'Exact direct original actor command')
    finder = install_sources(protocol['sources'])
    reader_metadata = _read_current_reader_metadata(protocol, reader_role='bootstrap_load')
    from assets import development_sampling_native_reference_support_v5 as support
    from assets import development_sampling_cpu_runtime_v1 as runtime
    runtime.validate_isolated_worker(protocol['runtime_profile'])
    require(protocol['runtime_snapshot']['profile'] == protocol['runtime_profile']
        and runtime.recheck_runtime(protocol['runtime_snapshot']), 'Original eight-file base runtime raw custody')
    _BOOT = dict(support=support,protocol=copy.deepcopy(protocol),finder=finder,protocol_binding=protocol_binding,
        activation_token=activation_token,activation_gate_receipt=copy.deepcopy(activation_gate_receipt),
        initial_sys_path=tuple(sys.path),reader_metadata=copy.deepcopy(reader_metadata),
        native_protocol_producer_ready=True)
    return support,copy.deepcopy(protocol),finder


def _record(entry, *, live=False):
    require(type(entry) is NativeWorkerObservation and entry in _ENTRIES and entry is _ENTRY,
        'Exact registered original current worker observation')
    r = _ENTRIES[entry]
    require(r['pid'] == os.getpid(), 'Original local worker process')
    if live: require(not r['closed'] and r['failure'] is None,'Original worker observation is terminal')
    return r


def _identity_checks(r):
    from assets import development_sampling_identity_plan_v1 as metadata
    observed = metadata.check_plan(r['identity_plan'])
    r['identity_pass_invocations'] += 1
    r['identity_pass_last_result'] = observed


def _process_observation(r,pid,*,role):
    """Same explicit API/ownership as the original, with a bounded NT query ledger."""
    from assets import development_sampling_process_observer_v2 as observer
    r['process_observer_invocations'] += 1
    try:
        observed,query = observer.observe_process_with_receipt(r['psutil'],r['api'],pid)
    except BaseException as error:
        facts = dict(role=role,pid=pid,returned=False,
            process_basic_information_receipt=getattr(error,'process_basic_information_receipt',None),
            process_observer_parent_receipt=getattr(error,'process_observer_parent_receipt',None),
            native_observer_close_failure=getattr(error,'native_observer_close_failure',None),
            failure_type=type(error).__name__,failure_message=str(error)[:1024])
        r['process_parent_query_receipts'].append(copy.deepcopy(facts))
        r['process_parent_query_receipts'] = r['process_parent_query_receipts'][-PROCESS_PARENT_QUERY_RECEIPT_CAP:]
        raise
    r['process_parent_query_receipts'].append(dict(role=role,pid=pid,returned=True,query=copy.deepcopy(query)))
    r['process_parent_query_receipts'] = r['process_parent_query_receipts'][-PROCESS_PARENT_QUERY_RECEIPT_CAP:]
    return observed


def _sample(r,label):
    value = r['clock'].sample(); r['qpc'].require_domain(r['context']['descriptor'],value)
    require(value['tick'] >= r['last_tick'],'Original worker QPC cannot regress')
    r['last_tick'],r['last_sample'] = value['tick'],value
    r['clock_api'] = r['native']._clock_receipt(r['clock'],value)
    r['trace'].append(dict(stage=label,sample=copy.deepcopy(value))); r['trace'] = r['trace'][-64:]
    deadline = min(r['context']['descriptor']['owner_deadline_tick'],
        r['context']['descriptor']['owner_start_tick']+240*value['frequency_hz'])
    require(value['tick'] < deadline,'Original inclusive model-init deadline expired; never renewed')
    return value


def _stop(r):
    if r['stop_observation'] is not None: return True
    try: (OUT/'STOP.json').lstat()
    except FileNotFoundError: return False
    captured = capture_metadata('STOP.json'); value = captured['value']; d = r['context']['descriptor']
    require(type(value) is dict and set(value) == {'schema','owner_nonce','owner_pid','owner_native_create_time_100ns','stop'}
        and value['schema'] == STOP_SCHEMA and value['owner_nonce'] == d['owner_nonce']
        and type(value['owner_pid']) is int and value['owner_pid'] == r['context']['owner']['pid']
        and type(value['owner_native_create_time_100ns']) is int
        and value['owner_native_create_time_100ns'] == r['context']['owner']['native_create_time_100ns']
        and value['stop'] is True, 'Exact original owner typed STOP')
    r['stop_observation'] = dict(capture=captured,observed_sample=copy.deepcopy(r['last_sample']))
    return True


def _guard_timing_note(r, stage, error):
    try:
        if r.get('guard_timing_failure') is None:
            try: message = str(error)[:1024]
            except BaseException: message = '<exception message unavailable>'
            r['guard_timing_failure'] = dict(stage=stage, type=type(error).__name__, message=message)
    except BaseException:
        pass


def _guard_timing_for(r):
    value = r.get('guard_timing')
    if value is not None: return value
    try:
        from assets.development_sampling_guard_timing_v1 import GuardTiming
        value = GuardTiming(time.perf_counter_ns)
        r['guard_timing'] = value
        return value
    except BaseException as error:
        _guard_timing_note(r, 'guard_timing_setup', error)
        return None


def _guard_timing_receipt(r):
    value = r.get('guard_timing')
    try:
        if value is None: raise RuntimeError('Guard timing unavailable')
        result = value.receipt()
        require(type(result) is dict and type(result.get('diagnostic_healthy')) is bool,
                'Typed guard timing health')
        if r.get('guard_timing_failure') is not None:
            result = dict(result, diagnostic_healthy=False, adapter_failure=r['guard_timing_failure'])
        return result
    except BaseException as error:
        _guard_timing_note(r, 'guard_timing_receipt', error)
        return dict(schema='development_sampling_guard_timing_adapter_partial_v1',
                    diagnostic_healthy=False, adapter_failure=r.get('guard_timing_failure'),
                    complete=False, elapsed_ns=None, elapsed_ns_known=False)


def _timed_guard_call(r, stage, parent, operation):
    # Instrumentation is secondary. Even a setup failure must run the fresh gate once.
    timing = _guard_timing_for(r)
    if timing is None: return operation()
    entered = returned = False
    value = original_error = None
    def once():
        nonlocal entered, returned, value, original_error
        require(not entered, 'No guard operation retry')
        entered = True
        try: value = operation()
        except BaseException as error:
            original_error = error
            raise
        returned = True
        return value
    try:
        observed_value = timing.observe(stage, parent, once)
    except BaseException as error:
        if original_error is not None: raise original_error
        _guard_timing_note(r, 'guard_timing_adapter:'+stage, error)
        if not entered: return once()
        if returned: return value
        raise
    if original_error is not None:
        _guard_timing_note(r, 'guard_timing_swallowed_failure:'+stage,
                          RuntimeError('Diagnostic adapter swallowed original guard failure'))
        raise original_error
    if not entered:
        _guard_timing_note(r, 'guard_timing_missing_operation:'+stage,
                          RuntimeError('Diagnostic adapter skipped original guard operation'))
        return once()
    if not returned:
        error = RuntimeError('Original guard operation completion is unknown')
        _guard_timing_note(r, 'guard_timing_unknown_operation:'+stage, error)
        raise error
    if observed_value is not value:
        _guard_timing_note(r, 'guard_timing_replaced_value:'+stage,
                          RuntimeError('Diagnostic adapter replaced original guard facts'))
    return value


def _check(r, label):
    try:
        gate = sys.modules.get(GATE_MODULE)
        require(type(gate) is types.ModuleType and _BOOT is not None,'Original live activation gate required')
        gate.verify_entry_token(_BOOT['activation_token'],role='worker',root=ROOT)
    except BaseException as error:
        if r['failure'] is None:
            r['failure']=dict(type=type(error).__name__,message=str(error),stage=label)
        raise
    try:
        remaining = _timed_guard_call(r, 'worker_check_total', None,
                                      lambda: _check_instrumented(r, label))
    except BaseException:
        # The original failure and its prefix remain primary; receipt failure is secondary.
        r['guard_timing_last_receipt'] = _guard_timing_receipt(r)
        raise
    r['guard_timing_last_returned_remaining_seconds'] = remaining
    receipt = _guard_timing_receipt(r)
    r['guard_timing_last_receipt'] = receipt
    if not receipt['diagnostic_healthy']:
        error = RuntimeError('Guard timing incomplete after original worker gate returned')
        if r['failure'] is None:
            r['failure'] = dict(type=type(error).__name__, message=str(error), stage=label,
                returned_remaining_seconds=remaining, diagnostic_only=True)
        error.guard_timing_partial = dict(returned_remaining_seconds=remaining, receipt=receipt)
        raise error
    return remaining


def _check_unobserved(r, label):
    require(type(label) is str and 0 < len(label) <= 160, 'Bounded resource observation label')
    try:
        _sample(r, label + '_before')
        _identity_checks(r)
        allowed_paths = {*_BOOT['initial_sys_path'], str(ROOT)}
        if r['frameworks_enabled']:
            allowed_paths.add(str(ROOT / '.venv/Lib/site-packages'))
        require(all((path in allowed_paths for path in sys.path)), 'Only original base, canonical repository and enabled framework search paths')
        (native, api, ctx) = (r['native'], r['api'], r['context'])
        (c, w, k) = api
        (owner, argv, unused) = _process_observation(r, ctx['owner']['pid'], role='OWNER')
        expected_owner = [r['protocol']['runtime_profile']['base_executable'], '-I', '-S', '-B', str(ROOT / PARENT), '--native-model-init-parent']
        (worker, worker_argv, rss) = _process_observation(r, os.getpid(), role='WORKER')
        require(owner == ctx['owner'] and argv == expected_owner and (worker == ctx['worker']) and (worker_argv == ctx['command']), 'Original live owner/worker native births/images/argv')
        native._in_job(api, int(k.GetCurrentProcess()), r['query'])
        from assets import development_sampling_worker_singleton_barrier_v1 as barrier

        def budget():
            _sample(r, label + '_singleton_wait')
            require(not _stop(r), 'OWNED_STOP')
            current_rss = int(r['psutil'].Process(os.getpid()).memory_info().rss)
            require(current_rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker RSS cap while waiting for helpers')
            r['peak_rss_bytes'] = max(r['peak_rss_bytes'], current_rss)
            require(export_bytes() + r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original export cap while waiting')
        r['singleton_barrier_last'] = barrier.wait_singleton(os.getpid(), lambda : native._member_ids(api, r['query']), budget, time.sleep)
        r['singleton_barrier_calls'] = r.get('singleton_barrier_calls', 0) + 1
        flags = w.DWORD()
        c.set_last_error(0)
        returned = k.GetHandleInformation(w.HANDLE(r['query']), c.byref(flags))
        require(returned and int(flags.value) == 0, 'Original non-inheritable query handle')
        require(rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker Job RSS diagnostic cap')
        r['peak_rss_bytes'] = max(r['peak_rss_bytes'], rss)
        require(export_bytes() + r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original aggregate export cap')
        _sample(r, label + '_after')
        require(not _stop(r), 'OWNED_STOP')
        return max(0.0, (r['context']['descriptor']['owner_start_tick'] + 240 * r['last_sample']['frequency_hz'] - r['last_sample']['tick']) / r['last_sample']['frequency_hz'])
    except BaseException as error:
        if r['failure'] is None:
            r['failure'] = dict(type=type(error).__name__, message=str(error), stage=label)
        raise

def _check_instrumented(r, label):
    require(type(label) is str and 0 < len(label) <= 160, 'Bounded resource observation label')
    try:
        _timed_guard_call(r, 'worker_qpc_before', 'worker_check_total', lambda : _sample(r, label + '_before'))
        _timed_guard_call(r, 'worker_identity', 'worker_check_total', lambda : _identity_checks(r))
        allowed_paths = {*_BOOT['initial_sys_path'], str(ROOT)}
        if r['frameworks_enabled']:
            allowed_paths.add(str(ROOT / '.venv/Lib/site-packages'))
        require(all((path in allowed_paths for path in sys.path)), 'Only original base, canonical repository and enabled framework search paths')
        (native, api, ctx) = (r['native'], r['api'], r['context'])
        (c, w, k) = api
        (owner, argv, unused) = _timed_guard_call(r, 'owner_process_observer', 'worker_check_total', lambda : _process_observation(r, ctx['owner']['pid'], role='OWNER'))
        expected_owner = [r['protocol']['runtime_profile']['base_executable'], '-I', '-S', '-B', str(ROOT / PARENT), '--native-model-init-parent']
        (worker, worker_argv, rss) = _timed_guard_call(r, 'worker_process_observer', 'worker_check_total', lambda : _process_observation(r, os.getpid(), role='WORKER'))
        require(owner == ctx['owner'] and argv == expected_owner and (worker == ctx['worker']) and (worker_argv == ctx['command']), 'Original live owner/worker native births/images/argv')
        _timed_guard_call(r, 'in_job', 'worker_check_total', lambda : native._in_job(api, int(k.GetCurrentProcess()), r['query']))
        from assets import development_sampling_worker_singleton_barrier_v1 as barrier

        def budget():
            _sample(r, label + '_singleton_wait')
            require(not _stop(r), 'OWNED_STOP')
            current_rss = int(r['psutil'].Process(os.getpid()).memory_info().rss)
            require(current_rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker RSS cap while waiting for helpers')
            r['peak_rss_bytes'] = max(r['peak_rss_bytes'], current_rss)
            require(export_bytes() + r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original export cap while waiting')
        r['singleton_barrier_last'] = _timed_guard_call(r, 'singleton_total', 'worker_check_total', lambda : barrier.wait_singleton(os.getpid(), lambda : _timed_guard_call(r, 'singleton_member_query', 'singleton_total', lambda : native._member_ids(api, r['query'])), lambda : _timed_guard_call(r, 'singleton_budget', 'singleton_total', lambda : budget()), lambda seconds: _timed_guard_call(r, 'singleton_wait', 'singleton_total', lambda : time.sleep(seconds))))
        r['singleton_barrier_calls'] = r.get('singleton_barrier_calls', 0) + 1
        flags = w.DWORD()
        c.set_last_error(0)
        returned = _timed_guard_call(r, 'query_flags', 'worker_check_total', lambda : k.GetHandleInformation(w.HANDLE(r['query']), c.byref(flags)))
        require(returned and int(flags.value) == 0, 'Original non-inheritable query handle')
        _timed_guard_call(r, 'worker_RSS', 'worker_check_total', lambda : require(rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker Job RSS diagnostic cap'))
        r['peak_rss_bytes'] = max(r['peak_rss_bytes'], rss)
        _timed_guard_call(r, 'worker_export', 'worker_check_total', lambda : require(export_bytes() + r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original aggregate export cap'))
        _timed_guard_call(r, 'worker_qpc_after', 'worker_check_total', lambda : _sample(r, label + '_after'))
        require(not _timed_guard_call(r, 'worker_STOP', 'worker_check_total', lambda : _stop(r)), 'OWNED_STOP')
        return max(0.0, (r['context']['descriptor']['owner_start_tick'] + 240 * r['last_sample']['frequency_hz'] - r['last_sample']['tick']) / r['last_sample']['frequency_hz'])
    except BaseException as error:
        if r['failure'] is None:
            r['failure'] = dict(type=type(error).__name__, message=str(error), stage=label)
        raise


def _budget_check(r, label):
    """Inner-loop safety on the same registered worker; full identity at action gates.

    No new deadline, callback authority, input hash or admission is introduced.
    Original QPC, typed STOP, Job membership, RSS and export caps remain live.
    """
    require(type(label) is str and 0 < len(label) <= 160, 'Bounded inner observation label')
    try:
        gate = sys.modules[GATE_MODULE]
        gate.verify_entry_token(_BOOT['activation_token'], role='worker', root=ROOT)
        _sample(r, label+'_budget_before')
        require(not _stop(r), 'OWNED_STOP')
        native, api = r['native'], r['api']
        c, w, k = api
        native._in_job(api, int(k.GetCurrentProcess()), r['query'])
        rss = int(r['psutil'].Process(r['pid']).memory_info().rss)
        require(rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker RSS budget')
        r['peak_rss_bytes'] = max(r['peak_rss_bytes'], rss)
        require(export_bytes()+r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original export budget')
        _sample(r, label+'_budget_after')
        r['inner_budget_checks'] = r.get('inner_budget_checks', 0)+1
        return max(0., (min(r['context']['descriptor']['owner_deadline_tick'],
            r['context']['descriptor']['owner_start_tick']+240*r['last_sample']['frequency_hz'])
            -r['last_sample']['tick'])/r['last_sample']['frequency_hz'])
    except BaseException as error:
        if r['failure'] is None:
            r['failure'] = dict(type=type(error).__name__, message=str(error), stage=label)
        raise


class NativeWorkerObservation:
    __slots__ = ('__weakref__',)
    def __new__(cls,key=None):
        require(cls is NativeWorkerObservation and key is _KEY,'Only canonical current native worker registration')
        return super().__new__(cls)
    @property
    def context(self): return copy.deepcopy(_record(self)['context'])
    @property
    def descriptor(self): return copy.deepcopy(_record(self)['context']['descriptor'])
    @property
    def protocol(self): return copy.deepcopy(_record(self)['protocol'])
    def check(self,label): return _check(_record(self,live=True),label)
    def budget_check(self,label): return _budget_check(_record(self,live=True),label)
    def budget_sample(self):
        self.budget_check('fixed_inner_qpc_reader'); return copy.deepcopy(_record(self)['last_sample'])
    def budget_host_rss(self):
        self.budget_check('fixed_inner_rss_reader'); return _record(self)['peak_rss_bytes']
    def sample(self):
        self.check('fixed_qpc_reader'); return copy.deepcopy(_record(self)['last_sample'])
    def cleanup_sample(self,label):
        # This is original-clock observation only. It cannot admit a normal
        # action, clear a failure, renew a lifetime or reopen a closed QUERY.
        r = _record(self)
        require(type(label) is str and 0 < len(label) <= 160,'Bounded cleanup observation label')
        try:
            value = r['clock'].sample(); r['qpc'].require_domain(r['context']['descriptor'],value)
            require(value['tick'] >= r['last_tick'],'Original cleanup QPC cannot regress')
            r['clock_api'] = r['native']._clock_receipt(r['clock'],value)
            r['last_tick'],r['last_sample'] = value['tick'],value
            r['trace'].append(dict(stage=label,sample=copy.deepcopy(value),cleanup_clock_observation_only=True))
            r['trace'] = r['trace'][-64:]
            return copy.deepcopy(value)
        except BaseException as error:
            fact = dict(type=type(error).__name__,message=str(error),stage=label)
            r['cleanup_clock_failures'].append(fact)
            if r['failure'] is None: r['failure'] = copy.deepcopy(fact)
            raise
    def phase(self,name,*,stage):
        # Logging is a bounded observation, including after failure or close.
        # It cannot re-admit an action, clear a first failure or renew a deadline.
        key = validate_phase_request(name,stage)
        r = _record(self)
        if key in r['phase_index']:
            return copy.deepcopy(r['phase_index'][key])
        require(len(r['phase_events']) < PHASE_EVENT_CAP,'Bounded one event per exact phase pair')
        fact = dict(name=name,stage=stage,event=None,raw_bytes=0,raw_sha256=None,
            output_fd=2,write_attempted=False,bytes_written=None,status='OBSERVATION_PENDING')
        r['phase_index'][key] = fact
        r['phase_events'].append(fact)
        def failed(label,error):
            saved = dict(stage=label,type=type(error).__name__,message=str(error)[:1024])
            r['phase_failures'].append(saved)
            return saved
        sample = None
        clock_failure = None
        try:
            sample = self.cleanup_sample('phase_'+name+'_'+stage)
        except BaseException as error:
            clock_failure = failed('phase_clock_'+name+'_'+stage,error)
        ctx = r['context']
        event = dict(schema='e201_native_worker_phase_v1',sequence=len(r['phase_events']),name=name,stage=stage,
            current_pid=os.getpid(),original_worker_pid=ctx['worker']['pid'],
            original_worker_native_create_time_100ns=ctx['worker']['native_create_time_100ns'],
            owner_nonce=ctx['descriptor']['owner_nonce'],job_name=ctx['job_name'],sample=sample,
            protocol_binding=copy.deepcopy(_BOOT['protocol_binding']),source_count=len(r['protocol']['sources']),
            source_manifest_sha256=r['source_manifest_sha256'],entry_closed=r['closed'],
            entry_failure_present=r['failure'] is not None,clock_observed=sample is not None,
            clock_failure_type=None if clock_failure is None else clock_failure['type'],
            observation_only=True,actual_authority=False,scientific_completion=False,
            native_birth_freshly_requeried=False)
        fact['event'] = event
        try:
            raw = (json.dumps(event,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)+'\n').encode('ascii')
            require(len(raw) <= PHASE_LINE_CAP_BYTES,'Bounded one-line phase metadata')
            require(export_bytes()+len(raw)+r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'],
                'Original namespace cap includes the next phase line')
            fact['raw_bytes'],fact['raw_sha256'] = len(raw),hashlib.sha256(raw).hexdigest()
            fact['write_attempted'] = True
            # os.write uses the original fixed descriptor without a Python buffer.
            # No fsync, replacement stream, callback, retry or new publication path.
            written = os.write(2,raw)
            fact['bytes_written'] = written
            require(type(written) is int and written == len(raw),'Complete original stderr phase write')
            fact['status'] = 'WRITTEN' if clock_failure is None else 'WRITTEN_WITH_CLOCK_FAILURE'
        except BaseException as error:
            failed('phase_write_'+name+'_'+stage,error)
            fact['status'] = 'FAILED_PHASE_WRITE'
        return copy.deepcopy(fact)
    def host_rss(self):
        self.check('fixed_job_rss_reader'); return _record(self)['peak_rss_bytes']
    def stop_requested(self):
        r = _record(self,live=True); self.check('fixed_stop_reader'); return r['stop_observation'] is not None
    def recheck_inputs(self):
        r = _record(self,live=True); self.check('terminal_original_raw_before')
        for row in r['protocol']['sources']:
            self.check('terminal_source_raw'); read_source(row)
        require(r['runtime'].recheck_runtime(r['protocol']['runtime_snapshot']),'Terminal original runtime raw SHA')
        self.check('terminal_original_raw_after'); r['terminal_raw_rechecked'] = True
        return True
    def receipt(self):
        r = _record(self)
        return copy.deepcopy(dict(schema='e200_native_worker_observation_v1',context=r['context'],
            request_capture=r['request_capture'],registered=True,registration_attempts=1,
            activation_gate=copy.deepcopy(_BOOT['activation_gate_receipt']),
            protocol_binding=copy.deepcopy(_BOOT['protocol_binding']),
            failure=r['failure'],closed=r['closed'],query_close=r['query_close'],
            original_query_observation=r['query_observation'],process_observation=r['process_observation'],
            runtime_load_receipt=r['runtime_load_receipt'],first_sample=r['first_sample'],last_sample=r['last_sample'],
            clock_api=r['clock_api'],clock_trace=r['trace'],temporary_close_failure=r.get('temporary_close_failure'),
            cleanup_clock_failures=r['cleanup_clock_failures'],
            guard_timing=_guard_timing_receipt(r), candidate_only=True, activation_pending=True,
            phase_events=r['phase_events'],phase_failures=r['phase_failures'],phase_contract=phase_contract(),
            periodic_identity_pass_invocations=r['identity_pass_invocations'],
            periodic_identity_pass_last_result=r['identity_pass_last_result'],
            identity_plan=r['identity_plan_receipt'],identity_plan_compile_attempts=r['identity_plan_compile_attempts'],
            identity_plan_compilations=r['identity_plan_compilations'],
            process_observer_invocations=r['process_observer_invocations'],
            process_parent_query_receipts=r['process_parent_query_receipts'],
            process_parent_query_receipt_cap=PROCESS_PARENT_QUERY_RECEIPT_CAP,
            process_parent_query_receipt_scope='LAST_64_OBSERVATIONS_NOT_A_COMPLETE_API_LEDGER',
            export_observation_policy=EXPORT_OBSERVATION_POLICY,
            peak_host_rss_bytes=r['peak_rss_bytes'],stop_observation=r['stop_observation'],
            frameworks_enabled=r['frameworks_enabled'],source_runtime_full_sha_at_registration=True,
            inner_budget_checks=r.get('inner_budget_checks',0),
            inner_budget_scope='QPC_STOP_JOB_RSS_EXPORT_FULL_IDENTITY_AT_ACTION_BOUNDARIES',
            singleton_barrier_calls=r.get('singleton_barrier_calls',0),
            singleton_barrier_last=r.get('singleton_barrier_last'),
            periodic_source_identity_fields=['device','inode','size','mtime_ns','ctime_ns'],
            periodic_runtime_identity_fields=['device','inode','size','mtime_ns'],
            terminal_raw_rechecked=r['terminal_raw_rechecked'],base_runtime_only=True,
            framework_dll_abi_closure_complete=False,model_authority=False,full_job_authority=False,
            reference_authority=False,scientific_journal_authority=False,lifetime_renewed=False))


def register_current_worker(activation_token=None):
    activation_gate_receipt = _require_candidate_activation(activation_token, operation='register', consume=False)
    global _REGISTER_ATTEMPTED,_ENTRY
    require(_BOOT is not None and not _REGISTER_ATTEMPTED and len(sys.argv) == 2
        and sys.argv[1] == '--native-model-init-worker','One canonical current worker registration')
    require(activation_token is _BOOT['activation_token'],'Same original bootstrap/registration role token')
    _BOOT['activation_gate_receipt'] = copy.deepcopy(activation_gate_receipt)
    _REGISTER_ATTEMPTED = True
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v4 as native
    support,protocol = _BOOT['support'],_BOOT['protocol']
    _read_current_reader_metadata(protocol, reader_role='worker_registration')
    clock = qpc.clock_module().NativeQPC(); first = clock.sample(); last = first['tick']
    while True:
        value = clock.sample()
        require(all(value[k] == first[k] for k in ('backend','host_id','boot_id','frequency_hz'))
            and last <= value['tick'] < first['tick']+15*first['frequency_hz'],'Original 15-second request startup')
        last = value['tick']
        try: (OUT/'request_v1.json').lstat()
        except FileNotFoundError: time.sleep(.01); continue
        break
    support.publish(OUT/'worker_attempt_consumed_v1.json',dict(attempt=1,retries=0,model_init_only=True,field_calls=0))
    captured = capture_metadata('request_v1.json'); context = captured['value']; validate_context(context,protocol)
    require(context['worker']['pid'] == os.getpid() and context['worker']['parent_pid'] == os.getppid(),
        'Original same direct current worker request')
    for row in protocol['sources']: read_source(row)
    profile = runtime.validate_isolated_worker(protocol['runtime_profile'])
    require(runtime.recheck_runtime(protocol['runtime_snapshot']),'Original complete base runtime capture')
    psutil,runtime_receipt = runtime.load_psutil(profile,protocol['runtime_snapshot'])
    api = native._windows(); c,w,k = api; query = context['query_handle']; current = k.GetCurrentProcess()
    # A foreign candidate never owns cleanup. Single current worker membership is verified first.
    members = native._member_ids(api,query); native._in_job(api,int(current),query)
    require(members == [os.getpid()],'Verified original single-worker query candidate')
    entry = NativeWorkerObservation(_KEY); _ENTRY = entry
    r = dict(pid=os.getpid(),support=support,protocol=copy.deepcopy(protocol),context=copy.deepcopy(context),
        request_capture=captured,native=native,runtime=runtime,psutil=psutil,api=api,clock=clock,qpc=qpc,query=query,
        first_sample=first,last_sample=value,last_tick=value['tick'],clock_api=native._clock_receipt(clock,value),trace=[],failure=None,closed=False,
        query_close=None,query_observation=None,process_observation=None,runtime_load_receipt=runtime_receipt,cleanup_clock_failures=[],
        guard_timing=None,guard_timing_failure=None,
        phase_events=[],phase_index={},phase_failures=[],identity_pass_invocations=0,identity_pass_last_result=None,
        identity_plan=None,identity_plan_receipt=None,identity_plan_compile_attempts=0,identity_plan_compilations=0,
        process_observer_invocations=0,process_parent_query_receipts=[],
        source_manifest_sha256=hashlib.sha256(support.canonical(protocol['sources']).encode('ascii')).hexdigest(),
        peak_rss_bytes=0,stop_observation=None,frameworks_enabled=False,terminal_raw_rechecked=False)
    _ENTRIES[entry] = r
    observer = None
    try:
        from assets import development_sampling_identity_plan_v1 as metadata
        r['identity_plan_compile_attempts'] += 1
        r['identity_plan'] = metadata.compile_plan(protocol['sources'],protocol['runtime_snapshot']['files'],root=ROOT)
        r['identity_plan_compilations'] += 1
        r['identity_plan_receipt'] = r['identity_plan'].receipt()
        flags = w.DWORD(); c.set_last_error(0)
        returned = k.GetHandleInformation(w.HANDLE(query),c.byref(flags)); error = int(c.get_last_error())
        r['query_observation'] = dict(handle=query,member_ids=members,in_job=True,flags=int(flags.value),
            non_inheritable=int(flags.value) == 0,access_source='PARENT_ORIGINAL_DUPLICATE_HANDLE_QUERY_4',
            independently_queried_access_rights=False,api_call=dict(api='GetHandleInformation',
                arguments=dict(handle=query),return_value=int(returned),last_error=error,status='RETURNED'))
        require(returned and int(flags.value) == 0,'Original query non-inheritable')
        _check(r,'native_registration')
        c.set_last_error(0); observer = native._checked(k.OpenProcess(0x1000,False,os.getpid()),c)
        r['process_observation'] = observe_active(api,int(observer),query,context['worker'],None)
        native._checked(k.CloseHandle(w.HANDLE(observer)),c); observer = None
        return entry
    except BaseException as error:
        if r['failure'] is None: r['failure'] = dict(type=type(error).__name__,message=str(error),stage='registration')
        if observer is not None:
            try: native._checked(k.CloseHandle(w.HANDLE(observer)),c)
            except BaseException as secondary: r['temporary_close_failure'] = dict(type=type(secondary).__name__,message=str(secondary))
        raise


def require_current_worker():
    require(_ENTRY is not None,'Original current worker is not registered')
    _ENTRY.check('require_original_current_worker'); return _ENTRY


def current_worker_receipt():
    return None if _ENTRY is None else _ENTRY.receipt()


def phase_current_worker(name,*,stage):
    validate_phase_request(name,stage)
    require(_ENTRY is not None,'Only the original registered worker can emit a phase')
    return _ENTRY.phase(name,stage=stage)


def enable_frameworks(entry):
    r = _record(entry,live=True); entry.check('enable_frameworks_before')
    require(not r['frameworks_enabled'],'One explicit framework path enable')
    path = ROOT/'.venv/Lib/site-packages'
    for member in (path,*path.parents):
        info = member.lstat()
        require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and not getattr(info,'st_file_attributes',0)&0x400,'Fixed plain framework directory and ancestors')
    require(str(path) not in sys.path and not any(n in sys.modules for n in ('torch','numpy','models','utils','datasets')),
        'Fresh model/framework namespace before staged path opening')
    _BOOT['finder'].state['frameworks_enabled'] = True; sys.path.append(str(path)); r['frameworks_enabled'] = True
    entry.check('enable_frameworks_after')
    return dict(path=path.relative_to(ROOT).as_posix(),pth_executed=False,framework_closure_complete=False)


def close_current_worker():
    require(_ENTRY is not None,'Only original verified query owns cleanup')
    r = _record(_ENTRY); require(not r['closed'],'Original worker query closes once'); r['closed'] = True
    c,w,k = r['api']; handle = r['query']; calls=[]; failures=[]
    facts = dict(original_handle=handle,before_query_checked=False,close_attempted=False,closed=False,
        after_query_invalid_handle=False,after_query_last_error=None,api_calls=calls,secondary_failures=failures)
    r['query_close'] = facts
    def observe(name,args,arguments,values):
        c.set_last_error(0); result = getattr(k,name)(*args); error = int(c.get_last_error())
        calls.append(dict(api=name,arguments=arguments,status='RETURNED',return_value=int(result),last_error=error,values=values()))
        return result,error
    primary = None
    try:
        flags=w.DWORD(); returned,unused = observe('GetHandleInformation',[w.HANDLE(handle),c.byref(flags)],dict(handle=handle),lambda:dict(flags=int(flags.value)))
        require(returned and int(flags.value) == 0,'Original query handle before close'); facts['before_query_checked'] = True
    except BaseException as error: primary = error
    try:
        facts['close_attempted'] = True
        returned,unused = observe('CloseHandle',[w.HANDLE(handle)],dict(handle=handle),lambda:{})
        require(bool(returned),'Original query checked CloseHandle'); facts['closed'] = True
    except BaseException as error:
        if primary is None: primary = error
        else: failures.append(dict(type=type(error).__name__,message=str(error)))
    try:
        flags=w.DWORD(); returned,error = observe('GetHandleInformation',[w.HANDLE(handle),c.byref(flags)],dict(handle=handle),lambda:dict(flags=int(flags.value)))
        facts['after_query_last_error'] = error
        require(not returned and error == 6,'Original closed query invalid-handle six'); facts['after_query_invalid_handle'] = True
    except BaseException as error:
        if primary is None: primary = error
        else: failures.append(dict(type=type(error).__name__,message=str(error)))
    if primary is not None:
        primary.native_query_close_receipt = copy.deepcopy(facts); raise primary
    return copy.deepcopy(facts)


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False,
        candidate_only=True,activation_pending=True,native_activation_enabled=False,
        native_protocol_issued=False,native_protocol_producer_ready=True,source_prepared_only=True)

