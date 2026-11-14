"""E228 integrated candidate; explicit preparation is CPU-only, native remains disabled."""
from pathlib import Path
import hashlib
import copy
import json
import os
import subprocess
import sys
import time
import ast
import struct
import stat
import types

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
NATIVE_ACTIVATION_ENABLED = False
SOURCE = 'assets/probe_development_sampling_native_model_init_v24.py'
NATIVE_PROTOCOL_PRODUCER_READY = True
_CURRENT_READER_CPU_NAMESPACE = 'logs/e247_parent_receipt_cpu_20261013'
_CURRENT_READER_SOURCE = 'assets/probe_development_sampling_native_model_init_v24.py'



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


def _require_candidate_activation(activation_token=None, operation='run', consume=True):
    gate = sys.modules.get(GATE_MODULE)
    if type(gate) is not types.ModuleType:
        raise RuntimeError('Original canonical activation gate and bound native entry token required')
    return gate.require_entry(activation_token, role='outer', operation=operation,
        actor_source=SOURCE, consume=consume, root=ROOT)

def require(ok,message):
    """Pure staging/helper guard; no historical protocol can enable activation."""
    if not ok:raise ValueError(message)


OUT = ROOT / 'logs/e247_native_entry_candidate_20261013'
PREVIOUS = ROOT / 'logs/e207_native_process_roles_20261012'
ORIGINAL = ROOT / 'logs/e200_native_model_init_v2_20261011'
NATIVE_PREVIOUS = ROOT / 'logs/e204_guard_fastpath_model_init_20261012'
REPAIR_PREVIOUS = ROOT / 'logs/e208_debug_model_init_20261012'
CPU_PREVIOUS = ROOT / 'logs/e209_model_init_repair_20261012'
E210_PREVIOUS = ROOT / 'logs/e210_repaired_model_init_20261012'
E211_PREVIOUS = ROOT / 'logs/e211_comspec_model_init_20261012'
INIT_PREVIOUS = ROOT / 'logs/e212_hash_guard_model_init_20261012'
LATEST = ROOT / 'logs/e214_metadata_pair_cpu_20261012'
NEW = [
    'assets/development_sampling_preservation_scope_v1.py',
    GATE_SOURCE,
    'assets/development_sampling_preconstruction_forward_guard_v1.py',
    'assets/development_sampling_platform_shell_probe_guard_v1.py',
    'assets/development_sampling_native_custody_v4.py',
    'assets/development_sampling_owned_stop_v10.py',
    'assets/development_sampling_owned_job_construction_v1.py',
    'assets/development_sampling_native_execution_bridge_v1.py',
    'assets/development_sampling_process_observer_v2.py',
    'assets/development_sampling_current_native_protocol_v14.py',
    'assets/development_sampling_native_reader_adapter_v12.py',
    'assets/development_sampling_native_protocol_producer_v10.py',
    'assets/development_sampling_native_model_init_bootstrap_v24.py',
    'assets/development_sampling_native_model_init_parent_v24.py',
    'assets/development_sampling_native_model_init_worker_v24.py',
    'assets/development_sampling_model_init_admission_v24.py',
    'assets/development_sampling_actual_model_monitor_v24.py',
    'assets/development_sampling_native_gpu_target_v24.py',
    'assets/development_sampling_inference_source_loader_v26.py',
    'assets/development_sampling_source_bound_model_init_backend_v25.py',
    'assets/probe_development_sampling_native_model_init_v24.py',
    'assets/development_sampling_model_init_debug_pump_v3.py',
    'assets/development_sampling_native_process_roles_v2.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
    'assets/development_sampling_model_init_phase_plan_v1.py',
]

DOCS = ['paper-workbench/' + name for name in ('tasks.md','claims.md','figures.md',
    'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
TEST_MODULES = ['tests.regression.development_sampling_observed_init_v1_checks']
TEST_CLASSES = dict(zip(TEST_MODULES, ('ObservedInitChecks',)))
TEST_COUNTS = dict(zip(TEST_MODULES, (8,)))
CONTROL_TESTS = 54

def fresh_case_names():
    result = []
    for module in TEST_MODULES:
        tree = ast.parse((ROOT/(module.replace('.', '/')+'.py')).read_bytes())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
            and any(isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                and base.value.id == 'unittest' and base.attr == 'TestCase' for base in node.bases)]
        if len(classes) != 1 or classes[0].name != TEST_CLASSES[module]:
            raise RuntimeError('Exactly one fixed fresh E215 class per module')
        names = sorted(node.name for node in classes[0].body if isinstance(node, ast.FunctionDef)
                       and node.name.startswith('test_'))
        if len(names) != TEST_COUNTS[module]: raise RuntimeError('Exactly eight current CPU methods')
        result.extend(name+' ('+module+'.'+classes[0].name+')' for name in names)
    if len(result) != len(set(result)) or len(result) != 8:
        raise RuntimeError('Exactly eight distinct current CPU names')
    return result


FAILED_CASE = 'test_initializer_ast_preserves_every_other_e9_loading_and_bank_operation (tests.regression.development_sampling_model_init_backend_v1_checks.ModelInitBackendChecks)'
RETAINED_FILES = ['protocol_v1.json','source_peer_review_v1.json','control_receipt_v1.json',
                  'controls_stdout_v1.txt','controls_stderr_v1.txt','controls_consumed_v1.json',
                  'actual_outcome_v1.json','actual_independent_review_v1.json','final_receipt_v1.json']


def helpers():
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from assets import development_sampling_native_reference_support_v5 as support
    return None, support


def capture_snapshot(path):
    support = helpers()[1]
    path = Path(path).absolute()
    before = support.identity(support.plain(path))
    digest = hashlib.sha256(); count = 0
    with path.open('rb') as stream:
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Original raw binding handle')
        while True:
            raw = stream.read(1 << 20)
            if not raw: break
            count += len(raw); digest.update(raw)
        support.require(support.identity(os.fstat(stream.fileno())) == before, 'Stable raw binding handle')
    support.require(support.identity(support.plain(path)) == before and count == before['size'],
                    'Stable current raw bytes and inode')
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return dict(binding=dict(path=name, bytes=count, sha256=digest.hexdigest()), identity=before)


def binding(path):
    return capture_snapshot(path)['binding']


def resolve(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def recheck_snapshots(rows):
    support = helpers()[1]
    support.require(type(rows) is list, 'Explicit original snapshot list')
    for row in rows:
        support.require(type(row) is dict and set(row) == {'binding', 'identity'}
            and type(row['identity']) is dict and set(row['identity']) ==
                {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns'}, 'Exact five-field physical snapshot')
        support.require(capture_snapshot(resolve(row['binding']['path'])) == row,
                        'Protected raw SHA and original five-field identity: ' + row['binding']['path'])


def load(name):
    return helpers()[1].read_json(OUT/name, max_bytes=4 << 20)


def publish(name, value):
    support = helpers()[1]
    from assets import development_sampling_export_size_v2 as export
    raw = (support.canonical(value)+'\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and export.export_bytes(OUT)+len(raw)+support.SEAL_RESERVE
        <= support.CAPS['raw_export_bytes'], 'Original recursive export cap with declared scoped directory policy')
    with (OUT/name).open('xb') as stream:
        support.require(stream.write(raw) == len(raw), 'Complete exclusive evidence write')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def read_raw(path, maximum):
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    return boot.read_raw(path, maximum)


def strict_json(raw):
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    return boot.strict_json(raw)


def read_source(row):
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    return boot.read_source(row)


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
    if type(reader_role) is not str or reader_role not in ('outer_sources','outer_run'):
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
    if type(reader_role) is not str or reader_role not in ('outer_sources','outer_run'):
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


def check_sources():
    support = helpers()[1]
    protocol = load('protocol_v1.json')
    for row in protocol['sources']:
        support.require(capture_source(row['binding']['path']) == row, 'Current exact source inode and raw bytes')
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    boot.validate_source_rows(protocol['sources'])
    support.require([r['binding']['path'] for r in protocol['sources']] == source_names(),
                    'Derived current native static source inventory, separate from protected history')
    support.require(type(protocol['source_count']) is int and protocol['source_count'] == len(protocol['sources'])
        and protocol['source_count_cap'] == 128 and type(protocol['source_count_cap']) is int
        and protocol['source_input_byte_cap'] == 16 << 20 and type(protocol['source_input_byte_cap']) is int,
        'Bounded derived current source inputs without a historical source count')
    support.require(binding(ROOT/'.venv/Scripts/python.exe') == protocol['control_interpreter'], 'Bound control interpreter')
    recheck_snapshots([protocol['stdlib_shell_source_snapshot']])
    support.require(protocol['closed_shell_environment'] == {'COMSPEC': r'C:\Windows\System32\cmd.exe'},
                    'Original closed explicit shell declaration; native environment remains freshly checked')
    support.require(protocol['tensor_hash_callback_policy'] == dict(full_native_checks_per_callback=1,
        previous_full_native_checks_per_callback=3, original_hash_bytes_and_operations_unchanged=True,
        before_after_operation_callbacks_preserved=True, outer_action_guard_unchanged=True,
        sampled_observations_are_not_identical=True, inner_guard_rows_replaced_by_native_trace=True),
        'Original hash bytes, callbacks, observations and frequency')
    support.require(protocol['schema'] == boot.SCHEMA and protocol['export_observation_policy'] == boot.EXPORT_OBSERVATION_POLICY
        and protocol['phase_contract'] == boot.phase_contract() and protocol['automatic_retries'] == 0
        and type(protocol['automatic_retries']) is int and protocol['budget_extension'] is False,
        'Current source-derived initialization contract without an execution authority claim')
    _read_current_reader_metadata(protocol, reader_role='outer_sources')
    return protocol


def check_original_controls(expected=None):
    """Rejoin immutable saved CPU facts without importing or rerunning old chains."""
    support = helpers()[1]
    def old(name): return support.read_json(ORIGINAL/name, max_bytes=4 << 20)
    protocol, control, peer = (old(name) for name in ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json'))
    support.require(control['status'] == 'PASS' and control['tests'] == 20
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and type(control['fresh_tests']) is int and control['fresh_tests'] == 1
        and type(control['retained_tests']) is int and control['retained_tests'] == 19
        and control['original_suite_status'] == 'FAIL' and control['scientific_arrays_decoded'] is False,
        'Saved nineteen passing cases and unique correction preserve the failed original suite')
    support.require(control['sources'] == peer['sources'] == protocol['sources'] and peer['status'] == 'PASS'
        and peer['protocol_binding'] == control['protocol_binding'] == binding(ORIGINAL/'protocol_v1.json'),
        'Saved exact source/control raw association')
    marker = old('controls_consumed_v1.json')
    support.require(marker == dict(attempt=1, automatic_retries=0, protocol_binding=binding(ORIGINAL/'protocol_v1.json'))
        and type(marker['attempt']) is int and type(marker['automatic_retries']) is int
        and control['control_marker_binding'] == binding(ORIGINAL/'controls_consumed_v1.json'),
        'Saved one correction attempt and exact raw marker')
    fresh = old('controls_stdout_v1.txt')
    support.require(fresh['status'] == 'PASS' and type(fresh['tests']) is int and fresh['tests'] == 1
        and all(type(fresh[k]) is int and fresh[k] == 0 for k in ('failures','errors','skipped'))
        and fresh['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(ORIGINAL/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(ORIGINAL/'controls_stderr_v1.txt'),
        'Saved unique raw correction output, never rerun')
    headers = [line for line in (ORIGINAL/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
               if line.startswith('test_') and ' ... ' in line]
    case = ('test_original_bound_eval_and_readonly_encoder_are_inherited_with_observed_facts '
        '(tests.regression.development_sampling_model_init_eval_v2_checks.ModelInitEvalCorrectionChecks)')
    support.require(headers == [case+' ... ok'], 'Saved exact one corrected CPU case')
    failed = control['retained_control_evidence']
    support.require(failed == protocol['retained_control_evidence'], 'Saved raw failed-suite association')
    failed_out = ROOT/'logs/e200_native_model_init_20261011'
    support.require(type(failed['case_count']) is int and failed['case_count'] == 19
        and failed['failed_case'] == FAILED_CASE and len(failed['artifact_bindings']) == 6,
        'Original nineteen-case failed-suite declaration')
    for row in failed['artifact_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Original failed-suite raw artifact binding')
    failed_protocol, failed_control, failed_peer, failed_stdout, failed_marker = (
        support.read_json(failed_out/name, max_bytes=4 << 20) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json',
         'controls_stdout_v1.txt','controls_consumed_v1.json'))
    support.require(failed_control['status'] == failed_stdout['status'] == 'FAIL'
        and failed_control['tests'] == failed_stdout['tests'] == 20
        and failed_control['failures'] == failed_stdout['failures'] == 1
        and failed_control['errors'] == failed_control['skipped'] == failed_stdout['errors'] == failed_stdout['skipped'] == 0
        and failed_control['actual_native_jobs'] == failed_control['actual_gpu_launches'] == 0
        and failed_control['sources'] == failed_peer['sources'] == failed_protocol['sources']
        and failed_peer['status'] == 'PASS'
        and failed_peer['protocol_binding'] == failed_control['protocol_binding'] == binding(failed_out/'protocol_v1.json'),
        'Original failed CPU suite retains zero native/GPU launches and exact source association')
    support.require(failed_marker == dict(attempt=1, automatic_retries=0, protocol_binding=binding(failed_out/'protocol_v1.json'))
        and type(failed_marker['attempt']) is int and type(failed_marker['automatic_retries']) is int
        and failed_control['control_marker_binding'] == binding(failed_out/'controls_consumed_v1.json')
        and not (failed_out/'native_parent_attempt_consumed_v1.json').exists(),
        'Original failed suite never admitted native work')
    failed_headers = [line for line in (failed_out/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
                      if line.startswith('test_') and ' ... ' in line]
    support.require(len(failed_headers) == len(set(failed_headers)) == 20
        and failed_headers.count(FAILED_CASE+' ... FAIL') == 1
        and sum(line.endswith(' ... ok') for line in failed_headers) == 19,
        'Original nineteen passing cases and the unique original failed case')
    for saved_protocol in (protocol, failed_protocol):
        for row in saved_protocol['sources']:
            support.require(capture_source(row['binding']['path']) == row, 'Unchanged original control source raw/inode')
    actual, final = old('actual_outcome_v1.json'), old('final_receipt_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_attempt_succeeded'] is False and final['actual_failure_preserved'] is True
        and final['native_outcome_binding'] == binding(ORIGINAL/'actual_outcome_v1.json')
        and final['retained_control_evidence'] == failed
        and binding(ORIGINAL/'final_receipt_v1.json')['sha256'] ==
            '8432b17ae0842c44fc100d4de1ac044296b0742813dc5acca2d43f3942909f60',
        'Original actual FAIL and immutable final archive grant no new authority')
    for row in final['artifact_bindings']:
        support.require(binding(ROOT/row['path']) == row, 'Saved raw artifact drift')
    evidence = dict(case_count=20, fresh_case=case, original_suite_status='FAIL',
        original_failure_evidence=failed, artifact_bindings=[binding(ORIGINAL/name) for name in RETAINED_FILES])
    if expected is not None: support.require(evidence == expected, 'Exact saved CPU evidence')
    return evidence


def check_e209_controls(expected=None):
    """Rejoin original twenty and E209 twelve saved cases; never rerun either."""
    support = helpers()[1]
    original = check_original_controls()
    def saved(name): return support.read_json(CPU_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json', 'control_receipt_v1.json', 'source_peer_review_v1.json', 'final_receipt_v1.json'))
    protocol_binding = binding(CPU_PREVIOUS/'protocol_v1.json')
    marker_binding = binding(CPU_PREVIOUS/'controls_consumed_v1.json')
    support.require(binding(CPU_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e209_model_init_repair_20261012/final_receipt_v1.json', bytes=126043,
        sha256='1587753783353cb275a6f4efab0a77cabdf8d4dab8c0672f7251b5277ca0a9c9'),
        'Exact independently archived E209 CPU repair final')
    support.require(protocol['execution_scope'] == 'CPU_REPAIR_ONLY'
        and protocol['native_execution_authorized'] is False
        and protocol['control_tests'] == 32 and protocol['fresh_control_tests'] == 12
        and protocol['retained_control_tests'] == 20 and protocol['retained_control_evidence'] == original
        and len(protocol['fresh_control_cases']) == len(set(protocol['fresh_control_cases'])) == 12,
        'Original E209 CPU-only 12 plus saved 20 contract')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == 32 and control['fresh_tests'] == 12 and control['retained_tests'] == 20
        and control['original_suite_status'] == 'FAIL' and control['retained_control_evidence'] == original
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources']
        and control['protocol_binding'] == peer['protocol_binding'] == protocol_binding
        and control['control_marker_binding'] == marker_binding,
        'Exact immutable E209 control/source association and historical FAIL retained')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1,automatic_retries=0,
        protocol_binding=protocol_binding) and not (CPU_PREVIOUS/'native_parent_attempt_consumed_v1.json').exists(),
        'E209 consumed only one ordinary CPU control run')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and raw['tests'] == 12
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and control['fresh_stdout_binding'] == binding(CPU_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(CPU_PREVIOUS/'controls_stderr_v1.txt'),
        'Saved twelve raw complete control results')
    lines = (CPU_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(sorted(headers) == sorted(name+' ... ok' for name in protocol['fresh_control_cases'])
        and len(headers) == len(set(headers)) == 12
        and len([line for line in lines if line.startswith('Ran 12 tests in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Saved exact twelve unique headers and final OK')
    support.require(final['status'] == 'PASS_CPU_MODEL_INIT_REPAIRS_AND_DOCUMENTATION_ARCHIVED'
        and final['archive_complete'] is True and final['native_attempt_consumed'] is False
        and final['actual_native_jobs'] == final['actual_gpu_launches'] == final['actual_torch_imports'] == 0
        and final['source_snapshots'] == protocol['sources']
        and final['control_receipt_binding'] == binding(CPU_PREVIOUS/'control_receipt_v1.json'),
        'E209 final is CPU evidence only and binds this control')
    recheck_snapshots(final['source_snapshots'])
    recheck_snapshots(final['artifact_snapshots'])
    evidence = dict(case_count=32, original_suite_status='FAIL', original_twenty_evidence=original,
        e209_fresh_case_count=12, e209_fresh_cases=protocol['fresh_control_cases'],
        e209_protocol_binding=protocol_binding, e209_final_binding=binding(CPU_PREVIOUS/'final_receipt_v1.json'),
        e209_artifact_snapshots=final['artifact_snapshots'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-two CPU evidence')
    return evidence


def check_e210_controls(expected=None):
    """Join E210 one saved CPU case to E209 thirty-two; never rerun history."""
    support = helpers()[1]
    prior = check_e209_controls()
    def saved(name): return support.read_json(E210_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    protocol_binding = binding(E210_PREVIOUS/'protocol_v1.json')
    support.require(binding(E210_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e210_repaired_model_init_20261012/final_receipt_v1.json', bytes=45271,
        sha256='750eedcd8d219d370ac97fa792addb0c4221324a6fdd5e1486d534cdd55c24b8'), 'Exact E210 final raw archive')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == protocol['control_tests'] == 33
        and control['fresh_tests'] == protocol['fresh_control_tests'] == 1
        and control['retained_tests'] == protocol['retained_control_tests'] == 32
        and control['original_suite_status'] == 'FAIL'
        and control['retained_control_evidence'] == protocol['retained_control_evidence'] == prior
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources'] == final['source_snapshot']
        and control['protocol_binding'] == peer['protocol_binding'] == final['protocol_binding'] == protocol_binding,
        'Saved E210 one plus thirty-two controls and source/protocol association')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1, automatic_retries=0,
        protocol_binding=protocol_binding)
        and control['control_marker_binding'] == binding(E210_PREVIOUS/'controls_consumed_v1.json'),
        'Original one CPU control marker')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and type(raw['tests']) is int and raw['tests'] == 1
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and raw['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(E210_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(E210_PREVIOUS/'controls_stderr_v1.txt'), 'Saved unique fresh raw CPU output')
    lines = (E210_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases']) == 1
        and headers == [protocol['fresh_control_cases'][0]+' ... ok']
        and len([line for line in lines if line.startswith('Ran 1 test in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Exact saved unique test header and unittest terminal')
    actual = saved('actual_outcome_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_failure_preserved'] is True and final['actual_attempt_succeeded'] is False
        and final['native_outcome_binding'] == binding(E210_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False,
        'Saved E210 actual FAIL remains distinct from its passing CPU case')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path'])) == row, 'Original E210 immutable artifact bytes')
    evidence = dict(case_count=33, original_suite_status='FAIL', original_thirty_two_evidence=prior,
        e210_fresh_case_count=1, e210_fresh_cases=protocol['fresh_control_cases'],
        e210_protocol_binding=protocol_binding, e210_final_binding=binding(E210_PREVIOUS/'final_receipt_v1.json'),
        e210_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-three control evidence')
    return evidence


def check_e211_controls(expected=None):
    """Join E211 three saved CPU cases to thirty-three; never rerun history."""
    support = helpers()[1]
    prior = check_e210_controls()
    def saved(name): return support.read_json(E211_PREVIOUS/name, max_bytes=4 << 20)
    protocol, control, peer, final = (saved(name) for name in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    protocol_binding = binding(E211_PREVIOUS/'protocol_v1.json')
    support.require(binding(E211_PREVIOUS/'final_receipt_v1.json') == dict(
        path='logs/e211_comspec_model_init_20261012/final_receipt_v1.json', bytes=25278,
        sha256='5ec1ba889c710a6501a385b9c75f241aaa37e5a1718ff1e9739c80aac90e0d8e'), 'Exact E211 final raw archive')
    support.require(control['status'] == peer['status'] == 'PASS' and not peer['blocking_findings']
        and control['tests'] == protocol['control_tests'] == 36
        and control['fresh_tests'] == protocol['fresh_control_tests'] == 3
        and control['retained_tests'] == protocol['retained_control_tests'] == 33
        and control['original_suite_status'] == 'FAIL'
        and control['retained_control_evidence'] == protocol['retained_control_evidence'] == prior
        and all(type(control[k]) is int and control[k] == 0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources'] == peer['sources'] == protocol['sources'] == final['source_snapshot']
        and control['protocol_binding'] == peer['protocol_binding'] == final['protocol_binding'] == protocol_binding,
        'Saved E211 three plus thirty-three controls and source/protocol association')
    support.require(saved('controls_consumed_v1.json') == dict(attempt=1, automatic_retries=0,
        protocol_binding=protocol_binding)
        and control['control_marker_binding'] == binding(E211_PREVIOUS/'controls_consumed_v1.json'), 'Original one CPU control marker')
    raw = saved('controls_stdout_v1.txt')
    support.require(raw['status'] == 'PASS' and type(raw['tests']) is int and raw['tests'] == 3
        and all(type(raw[k]) is int and raw[k] == 0 for k in ('failures','errors','skipped'))
        and raw['elapsed_seconds'] == control['elapsed_seconds']
        and control['fresh_stdout_binding'] == binding(E211_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding'] == binding(E211_PREVIOUS/'controls_stderr_v1.txt'), 'Saved three-case fresh raw CPU output')
    lines = (E211_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases']) == 3
        and sorted(headers) == sorted(case+' ... ok' for case in protocol['fresh_control_cases'])
        and len(headers) == 3 and len(set(headers)) == 3
        and len([line for line in lines if line.startswith('Ran 3 tests in ')]) == 1
        and [line for line in lines if line][-1] == 'OK', 'Exact saved three test headers and unittest terminal')
    actual = saved('actual_outcome_v1.json')
    support.require(actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['status'] == 'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and final['actual_failure_preserved'] is True and final['actual_attempt_succeeded'] is False
        and final['native_outcome_binding'] == binding(E211_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries'] == 0 and actual['budget_extension'] is False,
        'Saved E211 deadline FAIL remains distinct from its passing CPU cases')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path'])) == row, 'Original E211 immutable artifact bytes')
    evidence = dict(case_count=36, original_suite_status='FAIL', original_thirty_three_evidence=prior,
        e211_fresh_case_count=3, e211_fresh_cases=protocol['fresh_control_cases'],
        e211_protocol_binding=protocol_binding, e211_final_binding=binding(E211_PREVIOUS/'final_receipt_v1.json'),
        e211_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence == expected, 'Exact saved thirty-six control evidence')
    return evidence


def check_retained_controls(expected=None):
    """Rejoin all saved E212 42 controls, including original FAIL; never rerun."""
    support=helpers()[1]; prior=check_e211_controls()
    def saved(name): return support.read_json(INIT_PREVIOUS/name,max_bytes=4 << 20)
    protocol,control,peer,final=(saved(n) for n in
        ('protocol_v1.json','control_receipt_v1.json','source_peer_review_v1.json','final_receipt_v1.json'))
    pb=binding(INIT_PREVIOUS/'protocol_v1.json')
    support.require(binding(INIT_PREVIOUS/'final_receipt_v1.json')==dict(
        path='logs/e212_hash_guard_model_init_20261012/final_receipt_v1.json',bytes=25003,
        sha256='ad3dfa202b3fc3dbf94db9224c12cffbccca22e9a2ddc04bf30b8ac280b1f205'),'Immutable E212 FAIL final')
    support.require(control['status']==peer['status']=='PASS' and not peer['blocking_findings']
        and control['tests']==protocol['control_tests']==42
        and control['fresh_tests']==protocol['fresh_control_tests']==6
        and control['retained_tests']==protocol['retained_control_tests']==36
        and control['original_suite_status']=='FAIL'
        and control['retained_control_evidence']==protocol['retained_control_evidence']==prior
        and all(type(control[k]) is int and control[k]==0 for k in
            ('errors','failures','skipped','actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and control['sources']==peer['sources']==protocol['sources']==final['source_snapshot']
        and control['protocol_binding']==peer['protocol_binding']==final['protocol_binding']==pb,
        'Exact saved E212 six plus thirty-six CPU association')
    support.require(saved('controls_consumed_v1.json')==dict(attempt=1,automatic_retries=0,protocol_binding=pb)
        and control['control_marker_binding']==binding(INIT_PREVIOUS/'controls_consumed_v1.json'),
        'Saved E212 once-only control marker')
    fresh=saved('controls_stdout_v1.txt')
    support.require(fresh['status']=='PASS' and type(fresh['tests']) is int and fresh['tests']==6
        and all(type(fresh[k]) is int and fresh[k]==0 for k in ('errors','failures','skipped'))
        and fresh['elapsed_seconds']==control['elapsed_seconds']
        and control['fresh_stdout_binding']==binding(INIT_PREVIOUS/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding']==binding(INIT_PREVIOUS/'controls_stderr_v1.txt'),'Saved six raw CPU cases')
    lines=(INIT_PREVIOUS/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    headers=[line for line in lines if line.startswith('test_')]
    support.require(len(protocol['fresh_control_cases'])==6
        and sorted(headers)==sorted(case+' ... ok' for case in protocol['fresh_control_cases'])
        and len(headers)==len(set(headers))==6
        and len([line for line in lines if line.startswith('Ran 6 tests in ')])==1
        and [line for line in lines if line][-1]=='OK','Six distinct saved raw headers')
    actual=saved('actual_outcome_v1.json')
    support.require(actual['status']=='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and final['archive_complete'] is True and final['actual_attempt_succeeded'] is False
        and final['actual_failure_preserved'] is True
        and final['native_outcome_binding']==binding(INIT_PREVIOUS/'actual_outcome_v1.json')
        and actual['automatic_retries']==0 and actual['budget_extension'] is False,
        'Actual E212 deadline FAIL stays distinct from CPU PASS')
    recheck_snapshots(final['source_snapshot'])
    for row in final['artifact_bindings']:
        support.require(binding(resolve(row['path']))==row,'Saved E212 artifact bytes')
    evidence=dict(case_count=42,original_suite_status='FAIL',original_thirty_six_evidence=prior,
        e212_fresh_case_count=6,e212_fresh_cases=protocol['fresh_control_cases'],
        e212_protocol_binding=pb,e212_final_binding=binding(INIT_PREVIOUS/'final_receipt_v1.json'),
        e212_artifact_bindings=final['artifact_bindings'])
    if expected is not None: support.require(evidence==expected,'Exact retained forty-two control evidence')
    return evidence


def capture_source(name):
    support=helpers()[1]
    path=ROOT/name
    for member in (*reversed(path.parents),path):
        info=member.lstat()
        support.require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info,'st_file_attributes',0)&0x400,'Plain captured source ancestry')
    support.require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= 1 << 20
        and (info.st_size>0 or name=='utils/__init__.py'),'Only original utils initializer may be empty')
    identity=dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,
                  mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
    bound=binding(path)
    after=path.lstat()
    support.require(identity==dict(device=after.st_dev,inode=after.st_ino,size=after.st_size,
        mtime_ns=after.st_mtime_ns,ctime_ns=after.st_ctime_ns),'Stable captured source identity')
    return dict(binding=bound,identity=identity)


def check_history():
    support = helpers()[1]
    protocol=load('protocol_v1.json')
    from assets import development_sampling_native_execution_bridge_v1 as bridge
    cpu_deadline=time.perf_counter()+180
    def check_cpu():
        support.require(time.perf_counter()<cpu_deadline,'Bounded prelaunch history observation; no native deadline renewal')
    original=bridge.capture_cpu_baseline(protocol,check=check_cpu)
    current=protocol['current_preservation_baseline_binding']
    support.require(type(current) is dict and current.get('path')==
        _CURRENT_READER_CPU_NAMESPACE+'/preservation_baseline_v1.json','Fixed current CPU preservation original')
    raw=_capture_current_reader_evidence(current,'preservation_baseline_v1.json',4<<20)
    baseline=strict_json(raw)
    support.require(type(baseline) is dict and set(baseline)==
        {'protected_files','protected_snapshots','mutable_workbench_before','formal_thesis_body'},
        'Closed current preservation scope')
    rows = baseline['protected_files']
    snapshots = baseline['protected_snapshots']
    support.require(rows == [row['binding'] for row in snapshots], 'Same sorted protected raw/physical declarations')
    support.require([b['path'] for b in rows]==sorted({b['path'] for b in rows}), 'Unique sorted current preservation scope')
    current_rows={row['binding']['path']:row for row in snapshots}
    for old in original['baseline']['protected_snapshots']:
        bridge.same(current_rows.get(old['binding']['path']),old,'Original history remains in current preservation scope')
    bridge.same(baseline['formal_thesis_body'],bridge.FORMAL,'Original formal thesis body')
    recheck_snapshots(snapshots)
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True, scientific_arrays_decoded=False,
        original_CPU_baseline_binding=original['binding'],current_CPU_baseline_binding=current,
        native_baseline_copy_created=False)


def checked_cleanup(facts):
    support = helpers()[1]
    support.require(type(facts) is dict and facts['job_empty'] is True
        and facts['failure_facts'] == facts['ledger_failure_facts'] == []
        and type(facts['job_close']) is dict and facts['job_close'].get('closed') is True
        and facts['job_close'].get('close_handle_checked') is True
        and type(facts['popen_close']) is dict
        and facts['popen_close'].get('physical_handle_closed') is True
        and facts['popen_close'].get('primary_failure') is None
        and facts['popen_close'].get('secondary_failures') == [],
        'Complete original Job and Popen physical cleanup facts')



def source_names():
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    names = set(NEW) | boot.MINIMUM_SOURCES
    # Historical source files remain separately protected raw custody; only current executable dependencies enter this closure.
    pending = list(names)
    while pending:
        path = pending.pop()
        for node in ast.walk(ast.parse((ROOT/path).read_bytes())):
            dependencies = []
            if isinstance(node, ast.ImportFrom):
                if node.module == 'assets': dependencies = ['assets/'+item.name+'.py' for item in node.names]
                elif (node.module or '').startswith(('assets.', 'utils.', 'models.', 'datasets.')):
                    dependencies = [node.module.replace('.', '/')+'.py']
            elif isinstance(node, ast.Import):
                dependencies = [item.name.replace('.', '/')+'.py' for item in node.names
                    if item.name.startswith(('assets.', 'utils.', 'models.', 'datasets.'))]
            for dependency in dependencies:
                if (ROOT/dependency).is_file() and dependency not in names:
                    names.add(dependency); pending.append(dependency)
    helpers()[1].require(len(names) <= 128, 'Actual recursive bounded source closure')
    return sorted(names)



def prepare():
    """Capture CPU prerequisites and publish only a staged, non-authorizing flat protocol."""
    from assets import development_sampling_native_protocol_producer_v10 as producer
    return producer.stage_protocol()


def verify_parent_completion(parent):
    from assets import development_sampling_native_model_init_parent_v24 as module
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    support=helpers()[1]
    protocol=check_sources()
    review=module.validate_model_init_completion(parent)
    context=parent['context']
    boot.validate_context(context,protocol)
    captures={}
    expected={'request_v1.json':parent['request_publication']['final_capture'],
              'worker_ready_v1.json':parent['worker_ready_capture'],
              'worker_done_v1.json':parent['worker_done_capture']}
    for name,saved in expected.items():
        raw,identity=boot.read_raw(OUT/name,2<<20)
        current=dict(value=boot.strict_json(raw),identity=identity,
            binding=dict(path=boot.NAMESPACE+'/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        support.require(current==saved,'Root independent original raw publication join: '+name)
        captures[name]=current
    support.require(captures['request_v1.json']['value']==context
        and captures['worker_done_v1.json']['value']['native_entry']['request_capture']==captures['request_v1.json'],
        'Root original worker request capture joins parent publication')
    review.update(root_independent_raw_captures=captures,
                  root_original_protocol_binding=binding(OUT/'protocol_v1.json'),actual_authority=False)
    return review


def capture_phase_progress(protocol):
    """Read original saved stderr after exit; partial observations grant nothing."""
    support=helpers()[1]
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    path=OUT/'worker_stderr_v1.txt'
    contract=boot.phase_contract()
    try: path.lstat()
    except FileNotFoundError:
        return dict(status='UNOBSERVED',log_binding=None,events=[],observation_only=True,actual_authority=False)
    raw,original_identity=boot.read_raw(path,contract['maximum_events']*contract['line_cap_bytes']+(32 << 10),allow_empty=True)
    bound=dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    events=[]; non_event_lines=0
    for line in raw.splitlines(keepends=True):
        try: event=boot.strict_json(line)
        except (ValueError,UnicodeError):
            non_event_lines+=1;continue
        if type(event) is not dict or event.get('schema')!=contract['schema']:
            non_event_lines+=1;continue
        support.require(len(line)<=contract['line_cap_bytes'], 'Bounded saved phase line')
        events.append(event)
    support.require(len(events)<=contract['maximum_events'],'Bounded original partial phase observations')
    context=load('request_v1.json') if events else None
    if context is not None: boot.validate_context(context,protocol)
    source_digest=hashlib.sha256(support.canonical(protocol['sources']).encode('ascii')).hexdigest()
    last_tick=None; pairs=set()
    for index,event in enumerate(events,1):
        pair=boot.validate_phase_request(event['name'],event['stage'])
        support.require(pair not in pairs and type(event['sequence']) is int and event['sequence']==index,
            'Original unique ordered phase pairs; no replay')
        pairs.add(pair)
        support.require(type(event['current_pid']) is int
            and event['current_pid']==event['original_worker_pid']==context['worker']['pid']
            and type(event['original_worker_native_create_time_100ns']) is int
            and event['original_worker_native_create_time_100ns']==context['worker']['native_create_time_100ns']
            and event['owner_nonce']==context['descriptor']['owner_nonce']
            and event['job_name']==context['job_name']
            and event['protocol_binding']==binding(OUT/'protocol_v1.json')
            and type(event['source_count']) is int and event['source_count']==len(protocol['sources'])
            and event['source_manifest_sha256']==source_digest
            and event['observation_only'] is True and event['actual_authority'] is False
            and event['scientific_completion'] is False and event['native_birth_freshly_requeried'] is False,
            'Same original protocol, source manifest, process registration and observation-only phase')
        sample=event['sample']
        if sample is not None:
            support.require(event['clock_observed'] is True and event['clock_failure_type'] is None
                and all(sample[k]==context['descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
                and type(sample['tick']) is int and sample['tick']>=context['descriptor']['owner_start_tick']
                and (last_tick is None or sample['tick']>=last_tick), 'Original monotonic phase QPC domain')
            last_tick=sample['tick']
        else:
            support.require(event['clock_observed'] is False and type(event['clock_failure_type']) is str,
                'Missing phase clock stays an explicit observation failure')
    return dict(status='PASS_SAVED_PARTIAL_PHASE_OBSERVATIONS' if events else 'NO_PHASE_EVENT_SAVED',
        log_binding=bound,log_identity=original_identity,events=events,non_event_lines=non_event_lines,
        last_saved_phase=None if not events else dict(name=events[-1]['name'],stage=events[-1]['stage']),
        observation_only=True,actual_authority=False,scientific_completion=False,
        native_birth_freshly_requeried=False,callback_return_is_not_whole_init_completion=True)


def controls():
    raise ValueError('E237 current fifty-four controls are owned by the CPU entry-wiring driver; legacy controls cannot issue current proof')


def _observe_outer_watchdog_check(original_check,guard_timing,*,parent_api):
    return parent_api._observe_parent_guard_check(original_check,guard_timing,stage='outer_watchdog_check_total')


def _guarded_outer_cleanup(original_cleanup,process,job,closer,remember,*,parent_api,
        shield_module,attempt,guard_timing):
    """Adapt the unchanged protected outer cleanup to one shield/token call."""
    def original_adapter(p,j,b,c,ledger,debug_pump=None,clock=None,descriptor=None):
        return original_cleanup(p,j,c,ledger)
    class TimingAdapter:
        def observe(self,stage,parent,operation,validate,*,critical):
            require(critical is True,'Outer cleanup is a critical operation')
            def observed():
                value=operation();validate(value);return value
            return guard_timing.observe('outer_cleanup_total',None,observed)
        def receipt(self):return guard_timing.receipt()
    return parent_api._guarded_parent_cleanup(original_adapter,process,job,None,closer,remember,
        shield_module=shield_module,attempt=attempt,collector=TimingAdapter())


def _require_outer_cleanup_guard_complete(value):
    require(type(value) is dict and value['cleanup_returned'] is True and value['cleanup_partial'] is None
        and value['secondary_failure_facts']==[] and value['attempt_consumed'] is True,
        'Original outer cleanup returned, no partial or secondary')
    require(type(value['wrapper_invocations']) is type(value['original_invocations']) is int
        and value['wrapper_invocations']==value['original_invocations']==1,'One outer original/shield invocation')
    c=value['cleanup'];l=c['ledger_shield']
    require(c['ledger_failure_facts']==[] and l['ledger_callback_failure_facts']==[]
        and l['first_observed_cleanup_failure'] is None and l['ledger_callback_attempts']==l['ledger_callback_returned']==0,
        'No hidden outer operation/ledger fault')
    t=value['diagnostic_spans'];s=t['stage_stats']['outer_cleanup_total']
    require(t['diagnostic_healthy'] is True and s['attempts']==s['returned']==s['completed']==1
        and s['unknown']==0,'One known outer cleanup interval; unknown refuses completion')
    return dict(status='OUTER_CLEANUP_WIRING_FACTS_CONSISTENT',actual_authority=False)


def _refresh_outer_failure_fields(value,ledger,guard):
    facts=ledger.receipt()
    cleanup=None if guard is None else guard.get('cleanup')
    shield=None if type(cleanup) is not dict else cleanup.get('ledger_shield')
    scope=value.get('outer_resource_scope')
    fallback=None if type(scope) is not dict else scope.get('first_operation_failure')
    recording=[] if type(scope) is not dict else scope.get('recording_secondary_failure_facts',[])
    value.update(first_operation_failure=facts['first_operation_failure'] or fallback,
        parent_failure_ledger=facts,
        ledger_secondary_failure_facts=facts['ledger_secondary_failure_facts']+
            ([] if type(shield) is not dict else shield['ledger_callback_failure_facts'])+recording)
    return value



def _outer_scope_failure_fact(stage,error):
    try:message=str(error)[:2048]
    except BaseException:message='<exception message unavailable>'
    try:label=type(error).__name__[:160]
    except BaseException:label='UNKNOWN_EXCEPTION'
    return dict(stage=stage,type=label,message=message)


def _record_outer_scope_failure(state,remember,stage,error):
    if state['first_error'] is None:
        state['first_error']=error;state['first_operation_failure']=_outer_scope_failure_fact(stage,error)
    state['operation_failure_facts'].append(_outer_scope_failure_fact(stage,error))
    try:remember(stage,error)
    except BaseException as secondary:
        state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_failure_recording',secondary))


def _outer_resource_scope(clock_factory,execute,cleanup,remember,*,validate_first):
    # Explicit callbacks are the real run's resource body and original cleanup.
    state=dict(clock=None,first=None,clock_returned=False,first_returned=False,first_validated=False,
        first_error=None,first_operation_failure=None,operation_failure_facts=[],recording_secondary_failure_facts=[],
        clock_attempts=0,sample_attempts=0,execution_attempts=0,execution_returned=False,execution_facts=None,
        cleanup_attempts=0,cleanup_returned=False,cleanup_facts=None,terminal_attempts=0,
        terminal_sample=None,terminal_validated=False,job_attempts=0,job_returned=False,
        popen_attempts=0,popen_returned=False)
    try:
        state['clock_attempts']+=1;state['clock']=clock_factory();state['clock_returned']=True
        state['sample_attempts']+=1;state['first']=state['clock'].sample();state['first_returned']=True
        validate_first(state['first']);state['first_validated']=True
        state['execution_attempts']+=1;state['execution_facts']=execute(state);state['execution_returned']=True
    except BaseException as error:_record_outer_scope_failure(state,remember,'outer_execution',error)
    finally:
        state['cleanup_attempts']+=1
        try:state['cleanup_facts']=cleanup(state);state['cleanup_returned']=True
        except BaseException as error:
            if not state.get('cleanup_partial_capture_attempted',False):
                try:state['cleanup_facts']=getattr(error,'parent_cleanup_guard_partial',None)
                except BaseException as secondary:
                    state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_cleanup_partial_capture',secondary))
            _record_outer_scope_failure(state,remember,'outer_original_cleanup',error)
    return state


def _capture_outer_terminal_sample(state,remember,*,validate_sample,floor=None):
    # An absent/unvalidated first clock has no authorized terminal resampling.
    if state['clock'] is None or not state['first_validated']:return None
    try:
        require(state['terminal_attempts']==0,'One original outer terminal sample')
        state['terminal_attempts']+=1
        value=state['clock'].sample();state['terminal_sample']=value
        validate_sample(value)
        first=state['first']
        minimum=first['tick'] if floor is None else floor
        require(all(value[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and type(minimum) is int and minimum>=first['tick'] and value['tick']>=minimum,
            'Original terminal outer clock domain and nonregression floor')
        state['terminal_validated']=True
    except BaseException as error:_record_outer_scope_failure(state,remember,'outer_terminal_clock',error)
    return state['terminal_sample']


def _outer_resource_scope_receipt(state,*,parent_api):
    keys=('clock_returned','first_returned','first_validated','first','first_operation_failure',
        'operation_failure_facts','recording_secondary_failure_facts','clock_attempts','sample_attempts',
        'execution_attempts','execution_returned','execution_facts','cleanup_attempts','cleanup_returned',
        'cleanup_facts','terminal_attempts','terminal_sample','terminal_validated',
        'job_attempts','job_returned','popen_attempts','popen_returned')
    value={key:state[key] for key in keys}
    value.update(job_created_count=1 if state['job_returned'] else 0 if state['job_attempts']==0 else None,
        original_popen_created_count=1 if state['popen_returned'] else 0 if state['popen_attempts']==0 else None,
        physical_release_certified=False,actual_authority=False)
    return parent_api._parent_json_facts(value)


def _owned_outer_cleanup_adapter(job):
    """Only adapt the original factory instance's observed checked-close shape."""
    if job is None:return None
    from assets import development_sampling_owned_job_construction_v1 as owned_job
    owned_job._record(job)
    class CleanupOnly:
        def members(self):return job.members()
        def hard_stop(self):return job.hard_stop()
        def close(self):
            fact=job.close()
            require(type(fact) is dict and fact['api']=='CloseHandle'
                and fact['attempted'] is True and fact['closed'] is True
                and type(fact['return_value']) is int and fact['return_value']!=0,
                'Original factory CloseHandle returned checked success')
            return dict(fact,close_handle_checked=True)
    return CleanupOnly()


def _poll_outer_owned_stop(protocol, process, state, *, check):
    """A cancellation intent is metadata. Cleanup never waits for STOP issuance."""
    if process is None or process.poll() is not None:return None
    def present(name):
        try:(OUT/name).lstat()
        except FileNotFoundError:return False
        return True
    request_exists=present('STOP.request.json')
    stop_exists=present('STOP.json')
    if not request_exists and not stop_exists:return None
    check()
    if request_exists:
        raw,unused=read_raw(OUT/'STOP.request.json',2048)
        value=strict_json(raw)
        require(type(value) is dict and set(value)=={'schema','stop'}
            and value['schema']=='e229_native_stop_request_v1' and value['stop'] is True,
            'Closed explicit operator cancellation request')
    if not present('request_v1.json'):
        raise RuntimeError('OWNED_STOP_BEFORE_INNER_CONTEXT')
    raw,context_identity=read_raw(OUT/'request_v1.json',2<<20)
    context=strict_json(raw)
    from assets import development_sampling_native_model_init_bootstrap_v24 as boot
    from assets import development_sampling_native_custody_v4 as native
    from assets import development_sampling_owned_stop_v10 as stop
    boot.validate_context(context,protocol)
    native._real_popen(process)
    expected=[protocol['runtime_profile']['base_executable'],'-I','-S','-B',
        str(ROOT/'assets/development_sampling_native_model_init_parent_v24.py'),'--native-model-init-parent']
    original_handle=process._handle;handle_value=int(original_handle)
    require(list(process.args)==expected and context['owner']['pid']==process.pid
        and context['owner']['parent_pid']==os.getpid(),'Same actual direct parent owner and command')
    check()
    api=native._windows()
    birth=native._native_birth(api,handle_value,process.pid)
    require(birth==context['owner']['native_create_time_100ns'] and process._handle is original_handle
        and int(process._handle)==handle_value,'Same held original owner native birth and handle')
    check()
    state['request_context_identity']=context_identity
    if request_exists and state['intent_publication'] is None:
        state['intent_publication']=stop.write_owner_stop_intent(context,namespace=boot.NAMESPACE,check=check)
    state['stop_observation']=stop.consume_stop_file(boot.NAMESPACE,
        descriptor=context['descriptor'],owner=context['owner'])
    # The original finally hard-stops its Job tree immediately. Publication is not
    # a prerequisite for physical cleanup, nor a new two-second waiting budget.
    raise RuntimeError('OWNED_STOP')


def run(activation_token=None):
    activation_gate_receipt = _require_candidate_activation(activation_token, operation='run', consume=True)
    _read_current_reader_metadata(load('protocol_v1.json'), reader_role='outer_run')
    support = helpers()[1]
    protocol = check_sources()
    support.require(protocol.get('native_execution_authorized') is True
        and protocol.get('execution_scope') == 'MODEL_INIT_ZERO_FORWARD',
        'Only a separately issued current zero-forward native scope can authorize an attempt')
    from assets import development_sampling_export_size_v2 as export
    protocol_binding = binding(OUT/'protocol_v1.json')
    before = check_history()
    publish('native_parent_attempt_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_popen_close_v1 as closer
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']),
                    'Original complete runtime before outer native Job/Popen')
    from assets import development_sampling_native_model_init_parent_v24 as parent_api
    from assets import development_sampling_cleanup_ledger_shield_v1 as shield_module
    from assets import development_sampling_guard_timing_v1 as timing_module
    cleanup_attempt=shield_module.CleanupAttempt()
    guard_timing=timing_module.GuardTiming(time.perf_counter_ns)
    clock=first=frequency=last_tick=deadline=None
    job = process = cleanup = None
    peak_rss = 0
    stop_state={'intent_publication':None,'stop_observation':None}
    errors, error_objects = [], []
    trace = []
    def remember(stage, error):
        if not any(error is item for item in error_objects):
            error_objects.append(error);fact=support.failure(stage,error)
            for name in ('candidate_platform_probe_guard_receipt','candidate_forward_guard_receipt',
                'candidate_guard_receipt_scopes','inference_source_loader_receipt',
                'guarded_backend_secondary_failures','platform_probe_restore_facts',
                'forward_guard_restoration_conflicts','worker_runtime_partial','native_model_init_partial'):
                try:
                    saved=getattr(error,name,None)
                    if saved is not None:fact[name]=parent_api._parent_json_facts(saved)
                except BaseException as secondary:
                    fact.setdefault('partial_receipt_capture_failures',[]).append(dict(attribute=name,
                        type=type(secondary).__name__,message='Partial guard facts could not be captured'))
            errors.append(fact)
    ledger=parent_api.ParentFailureLedger(remember)
    outer_guard=None
    def _check_without_stop(stage=None):
        nonlocal last_tick, peak_rss
        sys.modules[GATE_MODULE].verify_entry_token(activation_token,role='outer',root=ROOT)
        sample = clock.sample()
        support.require(all(sample[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= sample['tick'] < deadline, 'Original independent outer watchdog deadline')
        last_tick = sample['tick']
        if stage is not None:
            support.require(len(trace)<32, 'Bounded outer clock trace')
            trace.append(dict(stage=stage, sample=sample, receipt=clock.last_receipt))
        if job is not None:
            members = job.members(); rss=sum(row['rss_bytes'] for row in members.values())
            peak_rss=max(peak_rss,rss)
            support.require(rss<=protocol['outer_watchdog']['host_rss_bytes'], 'Outer owned tree RSS limit')
        support.require(export.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'], 'Outer aggregate export cap')
    def _check_unobserved(stage=None):
        _check_without_stop(stage)
        _poll_outer_owned_stop(protocol,process,stop_state,check=_check_without_stop)
    def _check(stage=None):
        return _observe_outer_watchdog_check(lambda:_check_unobserved(stage),guard_timing,parent_api=parent_api)
    check=_check
    profile = protocol['runtime_profile']
    command = [profile['base_executable'],'-I','-S','-B',str(ROOT/'assets/development_sampling_native_model_init_parent_v24.py'), '--native-model-init-parent']
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
    env.update(E200_NATIVE_MODEL_INIT_ONLY='1',CUDA_VISIBLE_DEVICES='')
    env.update(protocol['closed_shell_environment'])
    def execute_resources(state):
        nonlocal clock,first,frequency,last_tick,deadline,job,process
        clock=state['clock'];first=state['first'];frequency=first['frequency_hz']
        last_tick=first['tick'];deadline=first['tick']+protocol['outer_watchdog']['wall_seconds']*frequency
        trace.append(dict(stage='outer_watchdog_start',sample=first,receipt=clock.last_receipt))
        from assets import development_sampling_owned_job_construction_v1 as owned_job
        state['job_attempts']+=1
        job=owned_job.create_owned_job(check=check);state['job_returned']=True
        with (OUT/'parent_stdout_v1.txt').open('xb',buffering=0) as stdout, (OUT/'parent_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check()
            state['popen_attempts']+=1
            process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,shell=False,creationflags=profile['worker_creation_flags'])
            state['popen_returned']=True
            job.attach_and_resume(process); check('outer_original_parent_resumed')
            while process.poll() is None:
                check(); time.sleep(protocol['outer_watchdog']['poll_seconds'])
            check('outer_original_parent_exited')
            support.require(process.returncode==0,'Original parent failed: '+str(process.returncode))
    def cleanup_resources(state):
        nonlocal clock,first,cleanup,outer_guard
        clock=state['clock'];first=state['first']
        if job is None and state['job_attempts'] and state['first_error'] is not None:
            from assets import development_sampling_owned_job_construction_v1 as owned_job
            try:
                construction=owned_job.construction_failure_receipt(state['first_error'])
            except ValueError:
                construction=None
            if construction is not None:
                state['job_construction_failure']=construction
                try:
                    recovered=owned_job.recover_failed_job(state['first_error'])
                    # Recovery retains the failed original instance for the existing cleanup,
                    # without making the constructor's normal returned flag true.
                    if recovered is not None:
                        state['unreturned_job_cleanup_recovered']=True
                        state['recovered_job_for_cleanup']=recovered
                except BaseException as error:
                    ledger.record('outer_unreturned_job_cleanup_recovery',error)
        cleanup_job=_owned_outer_cleanup_adapter(job if job is not None else state.get('recovered_job_for_cleanup'))
        try:
            outer_guard=_guarded_outer_cleanup(support.cleanup_original,process,cleanup_job,closer.close_original_popen_handle,
                ledger.cleanup_remember,parent_api=parent_api,shield_module=shield_module,
                attempt=cleanup_attempt,guard_timing=guard_timing)
            cleanup=outer_guard['cleanup']
        except BaseException as error:
            try:outer_guard=getattr(error,'parent_cleanup_guard_partial',None)
            except BaseException as secondary:
                outer_guard=None
                state['recording_secondary_failure_facts'].append(_outer_scope_failure_fact('outer_cleanup_partial_capture',secondary))
            state['cleanup_facts']=outer_guard;state['cleanup_partial_capture_attempted']=True
            if type(outer_guard) is dict:cleanup=outer_guard.get('cleanup')
            raise
        return outer_guard
    resource_state=_outer_resource_scope(lambda:qpc.clock_module().NativeQPC(),execute_resources,cleanup_resources,
        ledger.record,validate_first=qpc.validate_sample)
    terminal = parent_binding = parent = history_after = None
    terminal=_capture_outer_terminal_sample(resource_state,ledger.record,validate_sample=qpc.validate_sample,floor=last_tick)
    try:
        check_sources()
        history_after = check_history()
    except BaseException as error:
        ledger.record('outer_terminal_source_history',error)
    try:
        parent_binding = binding(OUT/'parent_receipt_v1.json') if (OUT/'parent_receipt_v1.json').exists() else None
        parent = load('parent_receipt_v1.json') if parent_binding is not None else None
    except BaseException as error:
        ledger.record('outer_parent_receipt_read',error)
    completion_review = None
    try:
        support.require(parent is not None, 'Original model initialization parent completion is required')
        completion_review = verify_parent_completion(parent)
        parent_api._validate_activation_gate_receipt(activation_gate_receipt,role='outer',operations=['run'],
            pid=os.getpid(),source_snapshot=protocol['sources'],protocol_binding=protocol_binding)
        support.require(all(activation_gate_receipt[key]==parent['activation_gate'][key] for key in
            ('gate_source_binding','protocol_binding','activation_request_binding',
             'original_owner_start_monotonic_ns','gate_deadline_monotonic_ns')),
            'Same original outer/parent activation graph and unrenewed timeline')
    except BaseException as error:
        ledger.record('parent_terminal', error)
    try:
        _require_outer_cleanup_guard_complete(outer_guard)
        checked_cleanup(cleanup)
    except BaseException as error:
        ledger.record('outer_cleanup_terminal', error)
    worker,worker_binding={},None
    try:
        worker_binding=binding(OUT/'worker_done_v1.json')
        worker=load('worker_done_v1.json')
        support.require(type(worker) is dict,'Typed original worker terminal facts')
        support.require(binding(OUT/'worker_done_v1.json')==worker_binding,'Stable original worker terminal raw bytes')
    except BaseException as error:
        ledger.record('outer_worker_terminal_read',error)
        worker={}
    monitor_fact=worker.get('monitor')
    progress=None
    try: progress=capture_phase_progress(protocol)
    except BaseException as error: ledger.record('outer_saved_phase_observation',error)
    guard_timing_receipt=None
    try:
        guard_timing_receipt=guard_timing.receipt()
        parent_api._validate_guard_timing_receipt(guard_timing_receipt,required_stage='outer_watchdog_check_total')
    except BaseException as error:ledger.record('outer_guard_timing_capture',error)
    ledger_facts=ledger.receipt()
    shield_ledger=[] if type(cleanup) is not dict else cleanup['ledger_shield']['ledger_callback_failure_facts']
    scope_receipt=_outer_resource_scope_receipt(resource_state,parent_api=parent_api)
    eligible=(not errors and resource_state['first_error'] is None
        and resource_state['recording_secondary_failure_facts']==[] and ledger_facts['has_operation_failure'] is False
        and ledger_facts['ledger_secondary_failure_facts']==[] and shield_ledger==[])
    value=dict(activation_gate=copy.deepcopy(activation_gate_receipt),
        status='PASS_NATIVE_MODEL_INIT_AND_CLEANUP' if eligible else 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT',
        first_operation_failure=ledger_facts['first_operation_failure'] or scope_receipt['first_operation_failure'],
        parent_failure_ledger=ledger_facts,outer_resource_scope=scope_receipt,
        owner_stop_state=stop_state,
        job_construction_failure=resource_state.get('job_construction_failure'),
        unreturned_job_cleanup_recovered=resource_state.get('unreturned_job_cleanup_recovered',False),
        ledger_secondary_failure_facts=ledger_facts['ledger_secondary_failure_facts']+shield_ledger,
        outer_cleanup_guard=outer_guard,guard_timing=guard_timing_receipt,
        candidate_only=True,activation_pending=True,source_prepared_only=True,full_model_protocol_issued=False,
        native_parent_attempts=resource_state['popen_attempts'], native_worker_attempts=1 if (OUT/'worker_attempt_consumed_v1.json').exists() else 0,
        outer_watchdog_job_attempts=resource_state['job_attempts'], inner_native_job_attempts=1 if type(parent) is dict and parent.get('descriptor') else 0,
        outer_clock_traces=trace, outer_terminal_sample=terminal,
        outer_elapsed_seconds=(terminal['tick']-first['tick'])/frequency if resource_state['terminal_validated'] else None,
        outer_peak_tree_rss_bytes=peak_rss, outer_watchdog_caps=protocol['outer_watchdog'], outer_cleanup=cleanup,
        parent_receipt_binding=parent_binding, errors=errors, history_before=before, history_after=history_after,
        original_model_init_completion_review=completion_review, worker_done_binding=worker_binding,
        worker_observations=worker, forward_calls=monitor_fact.get('before_forward_calls') if type(monitor_fact) is dict else None,
        saved_phase_observations=progress,
        optimizer_updates=0, scientific_outputs_decoded=False, scientific_completion=False,
        full_job_authority=False, real_reference_issuer_connected=False,
        automatic_retries=0, budget_extension=False, default_execution_chain_changed=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2', training_admission='NO_GO')
    try:
        publish('actual_outcome_v1.json',parent_api._parent_json_facts(value))
    except BaseException as error:
        ledger.record('outer_outcome_publication',error)
        value['status']='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        _refresh_outer_failure_fields(value,ledger,outer_guard)
        try:
            publish('actual_outcome_publication_failure_v1.json',parent_api._parent_json_facts(value))
        except BaseException as error:
            ledger.record('outer_failure_evidence_publication',error)
            _refresh_outer_failure_fields(value,ledger,outer_guard)
            print(support.canonical(parent_api._parent_json_facts(value)),file=sys.stderr,flush=True)
    return {key:value[key] for key in ('status','outer_elapsed_seconds','errors','native_parent_attempts','native_worker_attempts','history_after')}




def archive(activation_token=None):
    activation_gate_receipt = _require_candidate_activation(activation_token, operation='archive', consume=False)
    support=helpers()[1];protocol=check_sources();history=check_history()
    actual=load('actual_outcome_v1.json');review=load('actual_independent_review_v1.json')
    docs_review=load('outcome_documentation_review_v1.json');workbench=load('workbench_check_v1.json')
    support.require(review['status']=='PASS' and not review['blocking_findings']
        and review['actual_outcome_binding']==binding(OUT/'actual_outcome_v1.json')
        and review['protocol_binding']==binding(OUT/'protocol_v1.json'),'Completed independent actual review')
    support.require(docs_review['status']=='PASS' and not docs_review['blocking_findings']
        and docs_review['actual_outcome_binding']==binding(OUT/'actual_outcome_v1.json')
        and docs_review['workbench_check_binding']==binding(OUT/'workbench_check_v1.json'),
        'Independent current documentation review')
    docs=workbench['documentation_bindings']
    support.require(len(docs)==8 and sorted(r['path'] for r in docs)==sorted(DOCS+[
        'paper-workbench/records/2026-10-12-observed-model-init.md']),'Seven indices and R057 exact docs')
    for row in docs: support.require(binding(resolve(row['path']))==row,'Current documentation raw bytes')
    formal=binding(ROOT/'article/thesis_draft.md')
    support.require(formal==load('preservation_baseline_v1.json')['formal_thesis_body'],'Formal manuscript unchanged')
    artifacts=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    succeeded=actual['status']=='PASS_NATIVE_MODEL_INIT_AND_CLEANUP'
    worker=actual['worker_observations'];backend=worker.get('backend') if type(worker) is dict else None
    native=worker.get('native_entry') if type(worker) is dict else None
    final=dict(activation_gate=copy.deepcopy(activation_gate_receipt),
        status='COMPLETE_NATIVE_MODEL_INIT_AND_DOCUMENTATION_ARCHIVE' if succeeded else
        'COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE',archive_complete=True,
        actual_attempt_succeeded=succeeded,actual_failure_preserved=not succeeded,actual_status=actual['status'],
        native_outcome_binding=binding(OUT/'actual_outcome_v1.json'),protocol_binding=binding(OUT/'protocol_v1.json'),
        source_snapshot=protocol['sources'],source_peer_review_binding=binding(OUT/'source_peer_review_v1.json'),
        actual_independent_review_binding=binding(OUT/'actual_independent_review_v1.json'),
        outcome_documentation_review_binding=binding(OUT/'outcome_documentation_review_v1.json'),
        workbench_check_binding=binding(OUT/'workbench_check_v1.json'),artifact_bindings=artifacts,
        documentation_bindings=docs,protected_history_after=history,formal_thesis_body=formal,
        native_parent_attempts=1,native_worker_attempts=actual['native_worker_attempts'],
        actual_model_initialized=backend.get('actual_model_initialized') if type(backend) is dict else None,
        forward_calls=actual['forward_calls'],optimizer_updates=0,
        terminal_source_runtime_raw_rechecked=native.get('terminal_raw_rechecked') if type(native) is dict else None,
        independent_old_phase_timings_removed=True,identity_candidate_v2_adopted=False,
        export_candidate_v2_adopted=True,phase_contract=protocol['phase_contract'],
        diagnostic_fastpath_connected=True,default_execution_changed=False,prior_failure_archives_preserved=True,
        automatic_retries=0,budget_extension=False,quality='NOT_EVALUATED',formal_margin='NOT_SET',
        scientific_completion=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    bound=publish('final_receipt_v1.json',final)
    return dict(status=final['status'],final_receipt_binding=bound,actual_attempt_succeeded=succeeded)


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_MODEL_INIT',actual_gpu_launches=0,
            model_calls=0,process_launches=0,execution_ready=False,candidate_only=True,
            activation_pending=True,source_prepared_only=True,full_model_protocol_issued=False,
            native_activation_enabled=NATIVE_ACTIVATION_ENABLED,native_protocol_producer_ready=True))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--run':run,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:
        return 2
    if args[0] in ('--run','--archive'):
        gate = _load_canonical_activation_gate()
        activation_token = (gate.load_archive_token(root=ROOT) if args==['--archive']
            else gate.load_role_token('outer',root=ROOT))
        result=actions[args[0]](activation_token)
    else:
        result=actions[args[0]]()
    shown={key:result[key] for key in ('status','tests','fresh_tests','retained_tests','failures','errors','skipped','history_after')} if args==['--controls'] else result
    print(json.dumps(shown,sort_keys=True))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__=='__main__':
    raise SystemExit(main())
