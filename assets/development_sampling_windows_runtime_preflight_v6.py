"""Explicit E235 Windows CPU system ABI and owned Job preflight.

Default describe performs no IO. This independent probe does not activate an
E229 actor or grant project model, GPU, training, or research authority.
The worker explicitly imports the installed Torch runtime for tiny CPU fixtures.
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
NAMESPACE = 'logs/e235_guarded_backend_wiring_cpu_20261012'
OUT = ROOT / NAMESPACE
SOURCE_PATH = 'assets/development_sampling_windows_runtime_preflight_v6.py'
SYSTEM32 = Path(r'C:\Windows\System32')
SCHEMA = 'e235_preconstruction_forward_guard_cpu_v1'
WALL_SECONDS = 20
WORKER_SECONDS = 15
CLEANUP_SECONDS = 2
TREE_RSS_CAP = 1 << 30
OUTPUT_CAP = 2 << 20
OUTPUT_RESERVE = 64 << 10
MAX_CALLS = 512
NORMAL_CALLS = 384
PRIMARY_CREATION_FLAGS = 0x0000000c
DESCENDANT_CREATION_FLAGS = 0x00000008
CONSOLE_POLICY_REFERENCES = (
    'https://learn.microsoft.com/en-us/windows/win32/procthread/process-creation-flags',
    'https://learn.microsoft.com/en-us/windows/console/creation-of-a-console')
CONSOLE_POLICY = dict(primary_flags=PRIMARY_CREATION_FLAGS,
    descendant_flags=DESCENDANT_CREATION_FLAGS,
    strategy='DETACHED_PROCESS_WITHOUT_NEW_CONSOLE_OR_NO_WINDOW',
    previous_primary_flags=134217732, previous_descendant_flags=134217728,
    old_unknown_member_cause_inferred=False)
PLATFORM_SOURCE = r'C:\Users\yangz\AppData\Local\Programs\Python\Python39\Lib\platform.py'
IMPORT_POLICY = dict(schema='platform_shell_probe_fallback_v1', active_process_limit=2,
    deny_unclassified_members=True, disable_platform_shell_version_probe=True,
    native_windows_version_fallback=True, fabricate_uname_cache=False, exact_restore_required=True,
    does_not_prove_no_transient_unassociated_process=True)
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
protocol_raw,_=read(root/'logs/e235_guarded_backend_wiring_cpu_20261012/protocol_v1.json',1<<20)
protocol=parse(protocol_raw)
attempt_raw,_=read(root/'logs/e235_guarded_backend_wiring_cpu_20261012/runtime_attempt_v1.json',64<<10)
attempt=parse(attempt_raw);snapshot=attempt['source_snapshot'];binding=snapshot['binding']
need(type(binding) is dict and set(binding)=={'path','bytes','sha256'} and binding['path']=='assets/development_sampling_windows_runtime_preflight_v6.py','fixed bootstrap source')
need(type(binding['bytes']) is int and 0<binding['bytes']<=1<<20 and type(binding['sha256']) is str,'typed bootstrap binding')
need(type(snapshot['identity']) is dict and set(snapshot['identity'])=={'device','inode','size','mtime_ns','ctime_ns'} and all(type(value) is int and value>=0 for value in snapshot['identity'].values()),'typed bootstrap identity')
need(type(protocol.get('sources')) is list,'bootstrap source catalog')
rows=[row for row in protocol['sources'] if type(row) is dict and row.get('binding',row).get('path')==binding['path']]
need(len(rows)==1 and rows[0].get('binding',rows[0])==binding,'bootstrap parent source join')
if 'identity' in rows[0]: need(rows[0]['identity']==snapshot['identity'],'bootstrap parent identity join')
need(attempt['protocol_binding']==dict(path='logs/e235_guarded_backend_wiring_cpu_20261012/protocol_v1.json',bytes=len(protocol_raw),sha256=hashlib.sha256(protocol_raw).hexdigest()) and attempt['runtime_profile']==protocol['runtime_profile'] and attempt['console_launch_policy']==protocol['console_launch_policy'],'bootstrap original parent protocol')
source=root/'assets/development_sampling_windows_runtime_preflight_v6.py'
held,identity=read(source,1<<20)
need(identity==snapshot['identity'] and len(held)==binding['bytes'] and hashlib.sha256(held).hexdigest()==binding['sha256'],'bootstrap verified held source')
namespace={'__name__':'_e235_verified_held_child','__file__':str(source)}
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
        primary_creation_flags=PRIMARY_CREATION_FLAGS,
        descendant_creation_flags=DESCENDANT_CREATION_FLAGS,
        console_policy='DETACHED_NO_ALLOC_CONSOLE_CPU_CHILDREN',
        console_policy_references=list(CONSOLE_POLICY_REFERENCES),
        console_policy_is_an_explicit_new_variant=True, old_second_member_identity_inferred=False,
        console_launch_policy=CONSOLE_POLICY,
        native_activation_enabled=False, framework_dependency_closure=False,
        import_policy=IMPORT_POLICY, gpu_queries=0, model_calls=0, optimizer_updates=0,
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
    require(0 <= before['size'] <= maximum and (before['size'] > 0 or
        Path(path).absolute() == (ROOT/'utils/__init__.py').absolute()), 'Bounded raw file; only canonical empty utils initializer allowed')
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
        'descendant_ready_v1.json', 'runtime_actual_v1.json', 'guard_checks_result_v1.json', 'framework_import_admitted_v1.json'), 'Fixed helper publication')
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
                        sha256=hashlib.sha256(protocol_raw).hexdigest()), protocol['runtime_profile'], protocol['console_launch_policy']


def _console_policy(value):
    require(type(value) is dict and set(value) == set(CONSOLE_POLICY)
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in CONSOLE_POLICY.items()), 'Exact declared independent console launch variant')
    return value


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
    row, protocol_binding, profile, policy = _protocol_source()
    require(row.get('binding', row) == snapshot['binding'], 'Parent protocol source binding join')
    if 'identity' in row:
        require(row['identity'] == snapshot['identity'], 'Parent protocol source identity join')
    return protocol_binding, _runtime_profile(profile), _console_policy(policy)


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


def validate_import_admission(value, *, protocol_binding, source_snapshot, worker_pid, descendant_pid):
    require(type(value) is dict and value.get('protocol_binding') == protocol_binding
        and value.get('source_snapshot') == source_snapshot
        and type(value.get('worker_pid')) is type(value.get('descendant_pid')) is int
        and value['worker_pid'] == worker_pid and value['descendant_pid'] == descendant_pid
        and value.get('import_policy') == IMPORT_POLICY and value.get('both_ready_bound') is True,
        'Original parent both-READY framework admission')
    limits = value.get('observed_job_limits')
    require(type(limits) is dict and type(limits.get('flags')) is type(limits.get('active_process_limit')) is int
        and limits['flags'] & 0x2008 == 0x2008 and not limits['flags'] & 0x1800
        and limits['active_process_limit'] == 2 and limits.get('no_breakaway') is True
        and type(limits.get('returned_bytes')) is int and limits['returned_bytes'] == 144
        and type(limits.get('raw_hex')) is str and len(limits['raw_hex']) == 288,
        'Typed observed parent Job limits')
    raw = bytes.fromhex(limits['raw_hex'])
    require(raw.hex() == limits['raw_hex'] and len(raw) == 144
        and int.from_bytes(raw[16:20], 'little') == limits['flags']
        and int.from_bytes(raw[40:44], 'little') == limits['active_process_limit'],
        'Raw Job limits join explicit LLP64 flags/active offsets')


def _framework_checks(protocol_binding):
    import types
    result = dict(status='FAIL_FRAMEWORK_CPU_FIXTURE_WORKER', protocol_binding=protocol_binding,
        pid=os.getpid(), parent_pid=os.getppid(), torch_imported=False, source_after_verified=False,
        framework_dependency_closure=False, gpu_queries=0, project_model_calls=0, optimizer_updates=0)
    platform_guard = None
    try:
        protocol_raw, unused = _raw(OUT / 'protocol_v1.json', 1 << 20)
        require(dict(path=NAMESPACE+'/protocol_v1.json', bytes=len(protocol_raw),
            sha256=hashlib.sha256(protocol_raw).hexdigest()) == protocol_binding, 'Fixture original protocol raw')
        protocol = _json(protocol_raw)
        require(protocol['import_policy'] == IMPORT_POLICY, 'Original declared framework import policy')
        held = {}
        targets = ('assets/development_sampling_preconstruction_forward_guard_v1.py',
            'assets/development_sampling_platform_shell_probe_guard_v1.py',
            'assets/development_sampling_inference_source_loader_v19.py',
            'assets/development_sampling_source_bound_model_init_backend_v18.py',
            'tests/regression/development_sampling_guarded_backend_wiring_v2_checks.py')
        rows = protocol['framework_source_observations'] + [row for row in protocol['sources']
            if row['binding']['path'] in targets]
        require(len(rows) == len(protocol['framework_source_observations']) + 5,
            'Observed framework/project/authority source catalog plus five held execution targets')
        def verify(row):
            raw, observed = _raw(ROOT / row['binding']['path'], 1 << 20)
            require(observed == row['identity'] and len(raw) == row['binding']['bytes'] and
                hashlib.sha256(raw).hexdigest() == row['binding']['sha256'], 'Bound framework/fixture raw and identity')
            return raw
        for row in rows:
            held[row['binding']['path']] = verify(row)
        result['source_before_verified'] = True
        def load_held(path, name):
            module = types.ModuleType(name); module.__file__ = str(ROOT/path)
            module.__cached__ = None; sys.modules[name] = module
            if name.startswith('assets.'):
                parent = sys.modules.get('assets')
                if parent is None:
                    parent = types.ModuleType('assets'); parent.__path__ = []; sys.modules['assets'] = parent
                setattr(parent, name.split('.', 1)[1], module)
            exec(compile(held[path], module.__file__, 'exec', dont_inherit=True), module.__dict__)
            return module
        shell_guard_module = load_held(targets[1], 'assets.development_sampling_platform_shell_probe_guard_v1')
        import platform
        import marshal
        require(Path(platform.__file__).absolute() == Path(PLATFORM_SOURCE).absolute(), 'Bound platform module origin')
        canonical = compile(held[PLATFORM_SOURCE], str(Path(PLATFORM_SOURCE)), 'exec', dont_inherit=True)
        canonical_functions = [code for code in canonical.co_consts
            if isinstance(code, types.CodeType) and code.co_name == '_syscmd_ver']
        require(len(canonical_functions) == 1 and platform._syscmd_ver.__code__ == canonical_functions[0],
            'Original platform probe code equals held source declaration')
        result['original_platform_probe_code_bound'] = True
        result['original_platform_probe_code_sha256'] = hashlib.sha256(marshal.dumps(platform._syscmd_ver.__code__)).hexdigest()
        require(platform._uname_cache is None, 'Fresh uncached platform inquiry; no fabricated or prewarmed metadata')
        site = ROOT / '.venv/Lib/site-packages'; _plain(site, directory=True)
        require('torch' not in sys.modules, 'Only worker performs one fresh Torch import')
        sys.path.insert(0, str(site))
        platform_guard = shell_guard_module.PlatformShellProbeGuard(platform)
        try:
            with platform_guard:
                import torch
                result['torch_imported'] = True
                result['torch_version'] = str(torch.__version__)
                result['platform_system_under_import_policy'] = platform.system()
                result['native_windows_version_fallback'] = list(sys.getwindowsversion().platform_version)
        finally:
            result['platform_shell_probe_guard'] = platform_guard.receipt()
        receipt = result['platform_shell_probe_guard']
        result['restored_platform_probe_code_bound'] = platform._syscmd_ver.__code__ == canonical_functions[0]
        require(result['restored_platform_probe_code_bound'] is True and receipt['restoration_complete'] is True and not receipt['restore_conflicts']
            and receipt['calls'] > 0, 'Real platform shell probe suppressed and original function exactly restored')
        require(str(torch.__version__) == '2.1.0+cu121', 'Observed fixed Torch version')
        require(Path(torch.__file__).absolute() == (site/'torch/__init__.py').absolute()
            and Path(sys.modules['torch.nn.modules.module'].__file__).absolute() ==
                (site/'torch/nn/modules/module.py').absolute(), 'Observed fixed Torch module origins')
        result['cuda_initialized_before_fixtures'] = torch.cuda._initialized
        require(result['cuda_initialized_before_fixtures'] is False, 'No CUDA context initialization before CPU fixtures')
        guard_module = load_held(targets[0], 'assets.development_sampling_preconstruction_forward_guard_v1')
        loader_module = load_held(targets[2], 'assets.development_sampling_inference_source_loader_v19')
        checks_module = load_held(targets[4], 'e235_held_wiring_checks')
        require(len(checks_module.CASE_NAMES) == 14 and list(checks_module.CASE_NAMES) == protocol['cpu_controls'],
            'Exactly fourteen preregistered CPU wiring controls')
        result['project_source_policy_observations'] = []
        for row in protocol['framework_source_observations']:
            path = row['binding']['path']
            if path in loader_module.LEAVES.values():
                fact = loader_module._definition_policy(held[path], str(ROOT/path))
                result['project_source_policy_observations'].append(dict(binding=row['binding'], **fact,
                    project_source_executed=False))
        require(len(result['project_source_policy_observations']) == 6, 'All six actual project leaves reviewed as AST only')
        result['checks'] = checks_module.run_checks(torch, guard_module, loader_module, held[targets[3]],
            next(row['binding'] for row in protocol['sources'] if row['binding']['path'] == targets[3]))
        result['actual_project_leaf_executions'] = 0
        result['actual_project_model_initialized'] = False
        result['native_candidate_actor_connected'] = False
        result['synthetic_candidate_body_dispatch_only'] = True
        result['cuda_initialized_after_fixtures'] = torch.cuda._initialized
        require(result['cuda_initialized_after_fixtures'] is False, 'CPU fixtures made no CUDA context')
        require(result['checks']['case_names'] == protocol['cpu_controls'], 'Exact preregistered forward fixture names')
        for row in rows:
            verify(row)
        result['source_after_verified'] = True
        result['framework_source_observations'] = protocol['framework_source_observations']
        result['import_policy'] = IMPORT_POLICY
        result['status'] = ('PASS_FRAMEWORK_CPU_FIXTURE_WORKER' if result['checks']['successful']
            else 'FAIL_FRAMEWORK_CPU_FIXTURE_WORKER')
    except BaseException as error:
        import traceback
        result['worker_error'] = dict(type=type(error).__name__, message=str(error)[:2048],
            traceback=traceback.format_exc()[-8192:])
        if platform_guard is not None:
            result['platform_shell_probe_guard'] = platform_guard.receipt()
    require(len(_encoded(result)) <= 128 << 10, 'Bounded saved fixture result')
    _publish('guard_checks_result_v1.json', result)


def _worker(role):
    started = time.perf_counter_ns()
    require(role in ('worker', 'descendant') and os.name == 'nt'
        and sys.flags.isolated == sys.flags.no_site == sys.flags.dont_write_bytecode == 1,
        'Explicit isolated CPU worker')
    # The child takes no source path argument. Its first IO joins the fixed parent
    # protocol to the parent's reviewed snapshot and captures its own raw bytes.
    row, protocol_binding, profile, policy = _protocol_source()
    profile = _runtime_profile(profile)
    policy = _console_policy(policy)
    attempt_raw, unused = _raw(OUT / 'runtime_attempt_v1.json', 64 << 10)
    attempt = _json(attempt_raw)
    snapshot = attempt['source_snapshot']
    require(row.get('binding', row) == snapshot['binding']
        and attempt['protocol_binding'] == protocol_binding
        and attempt['runtime_profile'] == profile and attempt['console_launch_policy'] == policy,
        'Original fixed parent protocol')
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
        base_runtime_snapshots=attempt['base_runtime_snapshots'], console_launch_policy=policy)
    child = None
    if role == 'worker':
        import subprocess
        child = subprocess.Popen(_child_command(profile, 'descendant'), cwd=str(ROOT),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True, creationflags=policy['descendant_flags'])
        value['descendant_pid'] = child.pid
    _publish('worker_ready_v1.json' if role == 'worker' else 'descendant_ready_v1.json', value)
    if role == 'worker':
        admission_deadline = started + WORKER_SECONDS * 1_000_000_000
        while not (OUT / 'framework_import_admitted_v1.json').exists():
            require(time.perf_counter_ns() < admission_deadline, 'Parent admission observed worker budget')
            time.sleep(.02)
        admitted_raw, unused = _raw(OUT / 'framework_import_admitted_v1.json', 64 << 10)
        admitted = _json(admitted_raw)
        validate_import_admission(admitted, protocol_binding=protocol_binding, source_snapshot=snapshot,
            worker_pid=os.getpid(), descendant_pid=child.pid)
        _framework_checks(protocol_binding)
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
        and LIMIT.flags.offset == 16 and LIMIT.active_processes.offset == 40
        and BASIC.parent_pid.offset == 40 and EXTENDED.process_memory_limit.offset == 112
        and IDS.ids.offset == 8 and MEMORY.working_set.offset == 16,
        'Natural x64 Windows LLP64 structure sizes and offsets')
    return definitions, dict(pointer_bits=64, long_bytes=4, wchar_bytes=2,
        sizes=sizes, basic_parent_offset=40, extended_memory_offset=112,
        member_ids_offset=8, working_set_offset=16)


def capture_process_fact(observation, stage, values):
    """Pure fact storage used before predicates, including rejected images."""
    require(type(observation) is dict and type(stage) is str and type(values) is dict,
            'Typed partial process fact')
    observation.update(values)
    observation['last_completed_stage'] = stage
    observation.setdefault('captured_stages', []).append(stage)
    return observation


def validate_process_fact(observation, *, pid, parent_pid=None, base_executable=None):
    """Pure validation cannot issue a role or native capability."""
    predicates = (
        ('pid', type(observation.get('api_pid')) is int and observation['api_pid'] == pid),
        ('basic', observation.get('basic_status') == 0 and observation.get('basic_returned_bytes') == 48
         and type(observation.get('pid')) is int and observation['pid'] == pid
         and observation.get('native_exit_status') == 259),
        ('parent', parent_pid is None or (type(observation.get('parent_pid')) is int
                                       and observation['parent_pid'] == parent_pid)),
        ('birth', observation.get('times_api_return') == 1
         and type(observation.get('native_create_time_100ns')) is int
         and observation['native_create_time_100ns'] > 0 and observation.get('native_exit_time_100ns') == 0),
        ('image', observation.get('image_api_return') == 1
         and type(observation.get('image_characters')) is int and 0 < observation['image_characters'] < 32768
         and type(observation.get('image')) is str and bool(observation['image'])
         and (base_executable is None or os.path.normcase(os.path.abspath(observation['image'])) == os.path.normcase(base_executable))),
        ('in_job', observation.get('job_api_return') == 1 and observation.get('in_job_flag') == 1),
        ('rss', observation.get('rss_api_return') == 1 and type(observation.get('rss_bytes')) is int
         and observation['rss_bytes'] >= 0))
    for stage, value in predicates:
        if not value:
            observation['validation_failure'] = dict(stage=stage, message='Rejected held process ' + stage)
            observation['validated'] = False
            raise ValueError('Rejected held process ' + stage)
    observation['validated'] = True
    return observation


def validate_ready(value, *, role, pid, parent_pid, source_snapshot, protocol_binding,
                   runtime_profile, runtime_snapshots):
    """Pure READY metadata join; the native process join remains separate."""
    require(role in ('worker', 'descendant') and type(value) is dict
        and value.get('schema') == SCHEMA and value.get('role') == role
        and type(value.get('pid')) is int and value['pid'] == pid
        and type(value.get('parent_pid')) is int and value['parent_pid'] == parent_pid
        and value.get('source_snapshot') == source_snapshot and value.get('protocol_binding') == protocol_binding
        and value.get('runtime_profile') == runtime_profile and value.get('base_runtime_snapshots') == runtime_snapshots
        and value.get('console_launch_policy') == CONSOLE_POLICY
        and value.get('source_raw_current_verified') is True and value.get('cpu_only') is True,
        'Exact bound READY metadata role, source, profile and identity')
    if role == 'worker':
        declared = value.get('descendant_pid')
        require(type(declared) is int and declared > 0 and declared != pid, 'Typed distinct READY declared descendant PID')
        return declared
    return None


def classify_job_members(member_ids, worker_pid, *, bound_worker_ready=None):
    """A second/smallest PID never becomes a descendant without bound READY."""
    declared = None
    if bound_worker_ready is not None:
        require(type(bound_worker_ready) is dict and bound_worker_ready.get('bound_raw_verified') is True
            and type(bound_worker_ready.get('declared_descendant_pid')) is int,
            'Only verified worker READY supplies a descendant declaration')
        declared = bound_worker_ready['declared_descendant_pid']
    return {pid: ('ORIGINAL_WORKER' if pid == worker_pid else
                 'DECLARED_DESCENDANT_CANDIDATE' if pid == declared else 'UNCLASSIFIED_JOB_MEMBER')
            for pid in member_ids}


def stable_process_identity(observation):
    return {name: observation[name] for name in
            ('api_pid', 'pid', 'parent_pid', 'native_create_time_100ns', 'image', 'in_job_flag')}


def cleanup_release_verdict(*, positive, failures, cleanup, expected_pids, expected_handles):
    """Pure strict two-process/four-owned-handle observed release predicate."""
    try:
        start, end, deadline = (cleanup[name] for name in
                               ('started_perf_ns', 'ended_perf_ns', 'absolute_deadline_perf_ns'))
        require(positive is True and failures == [] and all(type(value) is int for value in (start, end, deadline))
            and cleanup['deadline_count'] == 1 and type(cleanup['deadline_count']) is int
            and deadline == start + CLEANUP_SECONDS * 1_000_000_000 and start <= end <= deadline
            and cleanup['job_empty'] is True and cleanup['no_per_operation_deadline_reset'] is True,
            'One original deadline with complete successful cleanup')
        require(len(expected_pids) == len(set(expected_pids)) == 2 and len(expected_handles) == 4
            and len({handle for role, handle in expected_handles}) == 4,
            'Exact distinct positive process and handle scope')
        exits, closes = cleanup['process_exits'], cleanup['closes']
        require(len(exits) == 2 and {item['pid'] for item in exits} == set(expected_pids)
            and all(item['signaled'] is True and type(item['exit_code']) is int and item['exit_code'] == 231
                    and start <= item['observed_perf_ns'] <= end for item in exits),
            'Both original processes signaled with planned code 231')
        require([(item['role'], item['handle']) for item in closes] == expected_handles
            and all(item['checked_closed'] is True and start <= item['observed_perf_ns'] <= end for item in closes),
            'Every original distinct handle checked closed inside same deadline')
        return True
    except (KeyError, TypeError, ValueError):
        return False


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
    protocol_binding, profile, policy = _join_source(source_snapshot)
    runtime_snapshots = _runtime_images()
    result['protocol_binding'] = protocol_binding
    result['base_runtime_snapshots'] = runtime_snapshots
    result['runtime_profile'] = profile
    result['console_launch_policy'] = policy
    result['source_before_attempt_raw_current_verified'] = True
    _publish('runtime_attempt_v1.json', dict(schema=SCHEMA, attempt=1, automatic_retries=0,
        source_snapshot=source_snapshot, protocol_binding=protocol_binding, base_runtime_snapshots=runtime_snapshots,
        runtime_profile=profile, console_launch_policy=policy,
        independent_cpu_sub_budget_seconds=WALL_SECONDS, e229_authority_issued=False))
    c = k = n = p = types = None
    job = worker_handle = thread_handle = None
    assigned = False
    worker_pid = declared_descendant_pid = None
    member_handles = {}
    member_first_facts = {}
    bound_worker_ready = None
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
            require(len(result['calls']) < NORMAL_CALLS, 'Bounded normal API call ledger with 128 cleanup rows reserved')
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

    def observe(handle, pid, expected_parent=None, *, role='UNCLASSIFIED_JOB_MEMBER', require_base=False):
        value = dict(handle=handle, requested_pid=pid, role=role, status='PARTIAL', captured_stages=[])
        result['process_observations'].append(value)
        stage = 'pid'
        try:
            returned = int(call('GetProcessId', k.GetProcessId, [handle], dict(handle=handle)))
            capture_process_fact(value, stage, dict(api_pid=returned))
            stage = 'basic'; basic = types['BASIC'](); length = c.c_uint32()
            status = int(call('NtQueryInformationProcess.basic', n.NtQueryInformationProcess,
                [handle, 0, c.byref(basic), c.sizeof(basic), c.byref(length)], dict(handle=handle, information_class=0)))
            capture_process_fact(value, stage, dict(basic_status=status, basic_returned_bytes=int(length.value),
                pid=int(basic.pid), parent_pid=int(basic.parent_pid), native_exit_status=int(basic.exit_status),
                basic_raw_hex=c.string_at(c.byref(basic), c.sizeof(basic)).hex()))
            stage = 'birth'; times = [types['FILETIME']() for unused in range(4)]
            returned = int(call('GetProcessTimes', k.GetProcessTimes,
                [handle] + [c.byref(item) for item in times], dict(handle=handle)))
            capture_process_fact(value, stage, dict(times_api_return=returned,
                native_create_time_100ns=(int(times[0].high) << 32) | int(times[0].low),
                native_exit_time_100ns=(int(times[1].high) << 32) | int(times[1].low),
                time_fields=[dict(low=int(item.low), high=int(item.high)) for item in times]))
            stage = 'image'; buffer = c.create_unicode_buffer(32768); count = c.c_uint32(len(buffer))
            returned = int(call('QueryFullProcessImageNameW', k.QueryFullProcessImageNameW,
                [handle, 0, buffer, c.byref(count)], dict(handle=handle, flags=0, buffer_characters=len(buffer))))
            capture_process_fact(value, stage, dict(image_api_return=returned,
                image=buffer.value, image_characters=int(count.value), image_buffer_characters=len(buffer)))
            stage = 'in_job'; in_job = c.c_int32()
            returned = int(call('IsProcessInJob', k.IsProcessInJob,
                [handle, job, c.byref(in_job)], dict(handle=handle, job=job)))
            capture_process_fact(value, stage, dict(job_api_return=returned, in_job_flag=int(in_job.value)))
            stage = 'rss'; memory = types['MEMORY'](); memory.cb = c.sizeof(memory)
            returned = int(call('GetProcessMemoryInfo', p.GetProcessMemoryInfo,
                [handle, c.byref(memory), c.sizeof(memory)], dict(handle=handle, buffer_bytes=c.sizeof(memory))))
            capture_process_fact(value, stage, dict(rss_api_return=returned, rss_bytes=int(memory.working_set),
                private_usage_bytes=int(memory.private_usage), memory_buffer_bytes=c.sizeof(memory)))
            stage = 'validate'
            validate_process_fact(value, pid=pid, parent_pid=expected_parent,
                                  base_executable=profile['base_executable'] if require_base else None)
            value['status'] = 'VALIDATED_HELD_PROCESS'
            return value
        except BaseException as error:
            value.update(status='REJECTED_PARTIAL_PROCESS', failed_stage=value.get('validation_failure', {}).get('stage', stage),
                failure=dict(type=type(error).__name__, message=str(error)[:2048]))
            raise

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
        limits = types['EXTENDED'](); limits.basic.flags = 0x2008; limits.basic.active_processes = 2
        checked('SetInformationJobObject.kill_on_close', k.SetInformationJobObject,
            [job, 9, c.byref(limits), c.sizeof(limits)], dict(job=job, information_class=9, limit_flags=0x2008, active_process_limit=2))
        observed_limits = types['EXTENDED'](); length = D()
        checked('QueryInformationJobObject.limits', k.QueryInformationJobObject,
            [job, 9, c.byref(observed_limits), c.sizeof(observed_limits), c.byref(length)], dict(job=job, information_class=9))
        require(length.value == c.sizeof(observed_limits)
            and observed_limits.basic.flags & 0x2008 == 0x2008
            and observed_limits.basic.active_processes == 2
            and not observed_limits.basic.flags & 0x1800, 'Actual Job KillOnClose, active limit two and no breakaway')
        result['observed_job_limits'] = dict(flags=int(observed_limits.basic.flags),
            active_process_limit=int(observed_limits.basic.active_processes), returned_bytes=int(length.value),
            raw_hex=c.string_at(c.byref(observed_limits), c.sizeof(observed_limits)).hex(), no_breakaway=True)
        import subprocess
        _runtime_images(runtime_snapshots)
        command = _child_command(profile, 'worker')
        startup = types['STARTUP'](); startup.cb = c.sizeof(startup)
        pi = types['PI']()
        result['worker_command'] = command
        result['worker_creation_flags'] = policy['primary_flags']
        try:
            returned = call('CreateProcessW', k.CreateProcessW,
                [command[0], c.create_unicode_buffer(subprocess.list2cmdline(command)), None, None,
                 False, policy['primary_flags'], None, str(ROOT), c.byref(startup), c.byref(pi)],
                dict(command=command, inherit_handles=False, creation_flags=policy['primary_flags']))
        finally:
            worker_handle, thread_handle = int(pi.process or 0) or None, int(pi.thread or 0) or None
            worker_pid = int(pi.pid or 0) or None
        require(returned and worker_handle and thread_handle and worker_pid, 'Original complete PI handles')
        result['process_launches'] = 1
        checked('AssignProcessToJobObject', k.AssignProcessToJobObject, [job, worker_handle], dict(job=job, process=worker_handle))
        assigned = True
        require(members() == [worker_pid], 'Suspended original singleton Job before resume')
        first_worker = observe(worker_handle, worker_pid, os.getpid(), role='ORIGINAL_WORKER', require_base=True)
        require(int(call('ResumeThread', k.ResumeThread, [thread_handle], dict(thread_handle=thread_handle))) == 1,
                'Original suspended thread resumed exactly once from count one')
        def ready_capture(role, pid, parent_pid):
            raw, identity = _raw(OUT / (role + '_ready_v1.json'), 64 << 10)
            value = _json(raw)
            declared = validate_ready(value, role=role, pid=pid, parent_pid=parent_pid,
                source_snapshot=source_snapshot, protocol_binding=protocol_binding,
                runtime_profile=profile, runtime_snapshots=runtime_snapshots)
            saved = dict(value=value, identity=identity, bound_raw_verified=True,
                binding=dict(path=NAMESPACE + '/' + role + '_ready_v1.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
            if role == 'worker':
                saved['declared_descendant_pid'] = declared
            result['ready_observations'].append(saved)
            return saved

        seen_member_ids = {worker_pid}
        joined_descendant = False
        descendant_ready_seen = False
        framework_admitted = False
        while True:
            # READY supplies a PID declaration before that PID can receive a
            # descendant role. Unclassified discovery never supplies a role.
            if bound_worker_ready is None and (OUT / 'worker_ready_v1.json').exists():
                bound_worker_ready = ready_capture('worker', worker_pid, os.getpid())
                declared_descendant_pid = bound_worker_ready['declared_descendant_pid']
                result['declared_descendant_pid'] = declared_descendant_pid
            ids = members()
            require(worker_pid in ids, 'Original active worker stays in complete Job membership')
            seen_member_ids.update(ids)
            classifications = classify_job_members(ids, worker_pid, bound_worker_ready=bound_worker_ready)
            result.setdefault('role_observations', []).append(dict(perf_ns=time.perf_counter_ns(),
                roles=[dict(pid=pid, role=classifications[pid]) for pid in ids],
                worker_ready_bound=bound_worker_ready is not None))
            for pid in ids:
                if pid == worker_pid or pid in member_handles:
                    continue
                handle = int(checked('OpenProcess.job_member', k.OpenProcess,
                    [0x00101410, False, pid], dict(pid=pid, access=0x00101410, role='UNCLASSIFIED_JOB_MEMBER')))
                member_handles[pid] = handle
                member_first_facts[pid] = observe(handle, pid)
            total_rss = rss(worker_handle) + sum(rss(member_handles[pid]) for pid in ids if pid != worker_pid)
            result['peak_child_tree_rss'] = max(result['peak_child_tree_rss'], total_rss)
            result.setdefault('tree_rss_observations', []).append(dict(ids=ids, total_bytes=total_rss,
                                                                      perf_ns=time.perf_counter_ns()))
            require(total_rss <= TREE_RSS_CAP, 'Observed complete child-tree RSS cap, including unknown members')
            if bound_worker_ready is not None:
                unexpected = sorted(seen_member_ids - {worker_pid, declared_descendant_pid})
                result['unexpected_job_member_ids'] = unexpected
                require(not unexpected, 'Recorded unclassified extra Job members forbid a positive two-process result')
                if declared_descendant_pid in ids and not joined_descendant:
                    # Requery the same already-held handle only after bound READY;
                    # role admission includes current raw PID/birth/parent/image.
                    current = observe(member_handles[declared_descendant_pid], declared_descendant_pid,
                        worker_pid, role='DECLARED_DESCENDANT_CANDIDATE', require_base=True)
                    require(stable_process_identity(current) == stable_process_identity(member_first_facts[declared_descendant_pid]),
                            'Same original held descendant birth since unclassified capture')
                    current['role'] = 'DECLARED_DESCENDANT'
                    result['descendant_role_admitted_after_worker_ready'] = True
                    joined_descendant = True
                if joined_descendant and not descendant_ready_seen and (OUT / 'descendant_ready_v1.json').exists():
                    ready_capture('descendant', declared_descendant_pid, worker_pid)
                    descendant_ready_seen = True
                if descendant_ready_seen and not framework_admitted:
                    require(ids == sorted([worker_pid, declared_descendant_pid]), 'Both known active roles before import')
                    result['framework_import_admission_binding'] = _publish('framework_import_admitted_v1.json',
                        dict(protocol_binding=protocol_binding, source_snapshot=source_snapshot,
                            worker_pid=worker_pid, descendant_pid=declared_descendant_pid, import_policy=IMPORT_POLICY,
                            both_ready_bound=True, observed_job_limits=result['observed_job_limits']))
                    framework_admitted = True
                if descendant_ready_seen and (OUT / 'guard_checks_result_v1.json').exists():
                    guard_raw, guard_identity = _raw(OUT / 'guard_checks_result_v1.json', 128 << 10)
                    fixture = _json(guard_raw)
                    result['framework_fixture_observation'] = dict(value=fixture, identity=guard_identity,
                        binding=dict(path=NAMESPACE+'/guard_checks_result_v1.json', bytes=len(guard_raw),
                            sha256=hashlib.sha256(guard_raw).hexdigest()))
                    require(fixture['pid'] == worker_pid and fixture['parent_pid'] == os.getpid()
                        and fixture['protocol_binding'] == protocol_binding, 'Saved actual fixture worker identity')
                    require(fixture['status'] == 'PASS_FRAMEWORK_CPU_FIXTURE_WORKER'
                        and fixture['torch_imported'] is True and fixture['source_after_verified'] is True
                        and fixture['checks']['successful'] is True
                        and fixture['checks']['guarded_forward_bodies_observed'] == 0
                        and fixture['platform_shell_probe_guard']['restoration_complete'] is True
                        and not fixture['platform_shell_probe_guard']['restore_conflicts']
                        and fixture['platform_shell_probe_guard']['calls'] > 0
                        and fixture['checks']['tests_run'] == fixture['checks']['expected_cases'] == 14
                        and fixture['checks']['failures'] == fixture['checks']['errors'] == fixture['checks']['skipped'] == 0
                        and fixture['actual_project_leaf_executions'] == 0 and fixture['actual_project_model_initialized'] is False
                        and fixture['native_candidate_actor_connected'] is False
                        and fixture['checks']['synthetic_dependency_facades'] is True
                        and fixture['checks']['actual_candidate_factory_calls'] == fixture['checks']['actual_gpu_calls'] == 0
                        and all(receipt['restoration_complete'] is True and not receipt['restore_conflicts'] and not receipt['restore_errors']
                            for fact in fixture['checks']['case_facts']
                            for receipt in [*(row['forward_guard'] for row in fact.get('environment_receipts', [])
                                if row.get('forward_guard') is not None),
                                *([fact['loader_guard_receipt']] if 'loader_guard_receipt' in fact else [])]),
                        'All actual CPU guard fixtures pass and exactly restore')
                    break
            require(int(call('WaitForSingleObject.worker_active', k.WaitForSingleObject,
                [worker_handle, 0], dict(handle=worker_handle, milliseconds=0))) == 258, 'Original worker remains active before ready')
            guard(); time.sleep(.2)
        terminal_limits = types['EXTENDED'](); terminal_length = D()
        checked('QueryInformationJobObject.terminal_limits', k.QueryInformationJobObject,
            [job, 9, c.byref(terminal_limits), c.sizeof(terminal_limits), c.byref(terminal_length)],
            dict(job=job, information_class=9))
        result['terminal_job_limits'] = dict(flags=int(terminal_limits.basic.flags),
            active_process_limit=int(terminal_limits.basic.active_processes), returned_bytes=int(terminal_length.value),
            raw_hex=c.string_at(c.byref(terminal_limits), c.sizeof(terminal_limits)).hex(), no_breakaway=True)
        validate_import_admission(dict(protocol_binding=protocol_binding, source_snapshot=source_snapshot,
            worker_pid=worker_pid, descendant_pid=declared_descendant_pid, import_policy=IMPORT_POLICY,
            both_ready_bound=True, observed_job_limits=result['terminal_job_limits']),
            protocol_binding=protocol_binding, source_snapshot=source_snapshot,
            worker_pid=worker_pid, descendant_pid=declared_descendant_pid)
        require(all(result['terminal_job_limits'][key] == result['observed_job_limits'][key]
            for key in ('flags', 'active_process_limit', 'returned_bytes', 'no_breakaway')),
            'Same configured Job limits after CPU framework fixtures; accounting bytes may change')
        result['terminal_job_limits_semantics_unchanged'] = True
        terminal_worker = observe(worker_handle, worker_pid, os.getpid(), role='ORIGINAL_WORKER', require_base=True)
        terminal_descendant = observe(member_handles[declared_descendant_pid], declared_descendant_pid,
            worker_pid, role='DECLARED_DESCENDANT', require_base=True)
        require(stable_process_identity(terminal_worker) == stable_process_identity(first_worker)
            and stable_process_identity(terminal_descendant) == stable_process_identity(member_first_facts[declared_descendant_pid]),
            'Same held native PID/birth/parent/image after both READY joins')
        require(members() == sorted([worker_pid, declared_descendant_pid])
            and seen_member_ids == {worker_pid, declared_descendant_pid}, 'Complete exact known two-process Job with no hidden extra members')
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
        def member_role(pid):
            return ('descendant' if pid == declared_descendant_pid
                    and result.get('descendant_role_admitted_after_worker_ready') is True
                    else 'UNCLASSIFIED_JOB_MEMBER:' + str(pid))

        process_custody = [('worker', worker_handle, worker_pid)] + [
            (member_role(pid), handle, pid) for pid, handle in sorted(member_handles.items())]
        result['held_process_custody'] = [dict(role=role, handle=handle, pid=pid)
            for role, handle, pid in process_custody if handle is not None]
        for role, handle, pid in process_custody:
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
        expected_handles = [
            ('descendant_query' if member_role(pid) == 'descendant' else 'job_member_query:' + str(pid), handle)
            for pid, handle in sorted(member_handles.items())] + [
            (role, handle) for role, handle in (('original_pi_thread', thread_handle),
                ('original_pi_process', worker_handle), ('original_job', job)) if handle is not None]
        for role, handle in expected_handles:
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
        result['physical_release_within_2s'] = cleanup_release_verdict(
            positive=positive and not cleanup_failed, failures=result['failures'], cleanup=cleanup,
            expected_pids=[worker_pid, declared_descendant_pid], expected_handles=expected_handles)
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
    result['physical_release_within_2s'] = cleanup_release_verdict(
        positive=positive and not cleanup_failed, failures=result['failures'], cleanup=result['cleanup'],
        expected_pids=[worker_pid, declared_descendant_pid], expected_handles=expected_handles)
    result.update(ended_perf_ns=ended, observed_wall_seconds=(ended - started) / 1e9,
        observed_wall_within_20s=ended <= deadline, first_error=result['failures'][0] if result['failures'] else None,
        secondary_errors=result['failures'][1:], automatic_retries=0,
        original_runtime_caps_changed=False, named_system_images_observed_only=True,
        framework_dependency_closure=False, framework_imports=(int(result['framework_fixture_observation']['value']['torch_imported'] is True)
            if 'framework_fixture_observation' in result else None), gpu_queries=0, model_calls=0,
        checkpoint_reads=0, material_reads=0,
        source_raw_current_verified=result.get('source_after_cleanup_snapshot') == source_snapshot,
        source_after_cleanup_raw_current_verified=result.get('source_after_cleanup_snapshot') == source_snapshot,
        child_execution_mode='HELD_RAW_BOOTSTRAP_REQUIRED',
        children_execute_verified_held_source=len(result['ready_observations']) == 2,
        loaded_image_memory_hash_verified=False,
        physical_release_scope=dict(declared_processes=[worker_pid, declared_descendant_pid],
            observed_owned_processes=result.get('held_process_custody', []),
            owned_handles=[dict(role=role, handle=handle) for role, handle in expected_handles],
            unexpected_job_member_ids=result.get('unexpected_job_member_ids', []),
            excludes_framework_DLL_memory_and_VRAM=True))
    if positive and not result['failures'] and result['physical_release_within_2s'] and ended <= deadline:
        result['status'] = 'PASS_CPU_GUARDED_BACKEND_WIRING_AND_OWNED_TREE_STOP'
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
