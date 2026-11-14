"""Explicit E248 operator for the bound E247 zero-forward entry.

Describe is pure. Preparation and two actual raw-loader controls confer no native
authority. An explicit self-reviewed run loads the original gate and
outer source bytes in one base-interpreter process, preserving their private
registries, globals and code. The original native chain owns every resource
and its cleanup. This operator records failures and partial saved evidence;
its offline archive does not invoke or certify either old archive entry.
"""
from pathlib import Path
import ast
import copy
import hashlib
import io
import json
import struct
import os
import stat
import sys
import time
import types
import unittest
import uuid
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
SOURCE = 'assets/probe_development_sampling_native_init_operator_v6.py'
CONTROL_SOURCE = 'tests/regression/development_sampling_native_init_operator_v6_checks.py'
TEST_MODULE = CONTROL_SOURCE[:-3].replace('/', '.')
TEST_CLASS = 'ActualNativeLoaderChecks'
NAMESPACE = 'logs/e248_parent_receipt_native_init_20261013'
OUT = ROOT / NAMESPACE
CPU_NAMESPACE = 'logs/e247_parent_receipt_cpu_20261013'
NATIVE_NAMESPACE = 'logs/e247_native_entry_candidate_20261013'
SCHEMA = 'e248_parent_receipt_native_init_v6'
CPU_FINAL = {'path': 'logs/e247_parent_receipt_cpu_20261013/final_receipt_v1.json', 'bytes': 31501, 'sha256': 'f57d556c6c503a258baa6b8e26c59b6cab8c1ae136b0dc7842ee2e373757e1ae'}
GATE_SOURCE = 'assets/development_sampling_native_activation_gate_v7.py'
GATE_MODULE = 'assets.development_sampling_native_activation_gate_v7'
OUTER_SOURCE = 'assets/probe_development_sampling_native_model_init_v24.py'
OUTER_MODULE = 'assets.probe_development_sampling_native_model_init_v24'
OLD_RECORD = 'paper-workbench/records/2026-10-13-parent-receipt-codec.md'
RECORD = 'paper-workbench/records/2026-10-13-parent-receipt-native-init.md'
DOCUMENT_PATHS = (RECORD, 'paper-workbench/tasks.md', 'paper-workbench/experiments.md',
    'paper-workbench/decisions.md', 'paper-workbench/records/README.md',
    'paper-workbench/DASHBOARD.md', 'PROGRESS.md', 'PAPER_WORKBENCH.md')
ORIGINAL_LIMITS = dict(owner_seconds=900, diagnostic_seconds=240, outer_seconds=270,
    cleanup_seconds=2, source_count=128, source_file_bytes=1<<20,
    source_total_bytes=16<<20, raw_export_bytes=32<<20, export_reserve_bytes=1<<20)
CPU_LIMITS = dict(wall_seconds=180, automatic_retries=0,
    synchronous_boundary_observation=True, OS_hard_timeout=False)
SEQUENCE_NAMES = ('verify_cpu_archive', 'publish_authorized_scope', 'load_outer_token',
    'load_outer_source', 'run_outer', 'capture_native_actual')
ARTIFACT_NAMES = frozenset({'protocol_v1.json', 'preservation_baseline_v1.json',
    'source_peer_review_v1.json', 'controls_consumed_v1.json', 'controls_stdout_v1.txt',
    'controls_stderr_v1.txt', 'control_receipt_v1.json', 'run_consumed_v1.json',
    'operator_stdout_v1.txt', 'operator_stderr_v1.txt', 'actual_outcome_v1.json',
    'actual_independent_review_v1.json', 'workbench_check_v1.json',
    'outcome_documentation_review_v1.json', 'final_receipt_v1.json'})
_FIXTURE_KEY = object()
_PRODUCTION_KEY = object()
_FIXTURE_PROVIDERS = weakref.WeakKeyDictionary()
_SEQUENCE_ATTEMPTED = False


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate metadata key')
            result[key] = value
        return result
    return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite metadata')))


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def raw_snapshot(path, maximum=16<<20):
    absolute = Path(path)
    if not absolute.is_absolute():
        absolute = ROOT / absolute
    for member in (absolute, *absolute.parents):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0)&0x400,
            'Plain original input ancestry')
    before = absolute.lstat()
    original = identity(before)
    require(stat.S_ISREG(before.st_mode) and 0 <= before.st_size <= maximum,
        'Bounded original regular raw input')
    with absolute.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == original, 'Original opened raw identity')
        raw = stream.read(before.st_size+1)
        require(identity(os.fstat(stream.fileno())) == original, 'Original held raw identity')
    require(identity(absolute.lstat()) == original and len(raw) == before.st_size,
        'Original stable raw bytes and path')
    try:
        label = absolute.relative_to(ROOT).as_posix()
    except ValueError:
        label = str(absolute)
    return raw, dict(binding=dict(path=label, bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest()), identity=original)


def read_bound(binding, expected_identity=None, maximum=16<<20):
    raw, row = raw_snapshot(binding['path'], maximum)
    require(row['binding'] == binding, 'Original bound raw bytes and SHA')
    if expected_identity is not None:
        require(row['identity'] == expected_identity, 'Original five-field identity')
    return raw


def recheck(rows):
    for row in rows:
        read_bound(row['binding'], row['identity'])
    return dict(files=len(rows), bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def native_absent():
    try:
        (ROOT/NATIVE_NAMESPACE).lstat()
    except FileNotFoundError:
        return True
    raise ValueError('Original native namespace is still unissued')


def export_bytes():
    total = 0
    for path in OUT.iterdir():
        require(path.name in ARTIFACT_NAMES, 'Closed operator output membership')
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0)&0x400, 'Plain operator output')
        total += info.st_size
    return total


def publish_raw(name, raw):
    require(name in ARTIFACT_NAMES and type(raw) is bytes and len(raw) <= 4<<20,
        'Bounded closed operator output')
    require(export_bytes()+len(raw)+ORIGINAL_LIMITS['export_reserve_bytes']
        <= ORIGINAL_LIMITS['raw_export_bytes'], 'Original output cap and reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive output')
        stream.flush()
        os.fsync(stream.fileno())
    saved, row = raw_snapshot(NAMESPACE+'/'+name, 4<<20)
    require(saved == raw, 'Original published raw readback')
    return row['binding']


def publish(name, value):
    return publish_raw(name, encoded(value))


def load(name):
    require(name in ARTIFACT_NAMES, 'Closed operator artifact name')
    raw, row = raw_snapshot(NAMESPACE+'/'+name, 4<<20)
    return strict_json(raw), row['binding']


def policy():
    return dict(actual_authority=False, native_authority=False, model_authority=False,
        training_authorized=False, optimizer_updates=0, scientific_completion=False,
        full_gradient_scientific_completions='0/2', quality='NOT_EVALUATED',
        formal_margin='NOT_SET', training_admission='NO_GO', sealed_outputs_read=False,
        automatic_retries=0, budget_extension=False, default_execution_changed=False,
        field_calls_authorized=0, sampling_authorized=False, full_job_authority=False,
        core_sources_changed=False, CPU80_sources_recounted_as_new=False,
        native76_source_inventory_extended=False, original_outer_archive_invoked=False,
        gate_terminal_archive_invoked=False, physical_cleanup_verified=False)


def _failure(stage, error):
    try:
        message = str(error)[:2048]
    except BaseException:
        message = 'Exception message unavailable'
    fact = dict(stage=stage, type=type(error).__name__[:160], message=message,
        partial_receipts={}, partial_capture_failures=[])
    for name in ('operator_partial_receipt', 'candidate_platform_probe_guard_receipt',
            'candidate_forward_guard_receipt', 'candidate_guard_receipt_scopes',
            'inference_source_loader_receipt', 'native_model_init_partial'):
        try:
            value = getattr(error, name, None)
            if value is not None:
                raw = encoded(value)
                require(len(raw) <= 64<<10, 'Bounded partial metadata receipt')
                fact['partial_receipts'][name] = strict_json(raw)
        except BaseException as secondary:
            fact['partial_capture_failures'].append(dict(attribute=name,
                type=type(secondary).__name__[:160], message='Partial metadata could not be captured'))
    return fact


def validate_owner(owner, *, fixture_only):
    keys = {'pid', 'nonce', 'started_monotonic_ns', 'diagnostic_deadline_monotonic_ns',
        'outer_deadline_monotonic_ns'}
    require(type(fixture_only) is bool and type(owner) is dict and set(owner) == keys,
        'Closed typed original owner timeline')
    require(all(type(owner[key]) is int and owner[key] > 0 for key in keys-{'nonce'}),
        'Positive exact original owner integers')
    require(type(owner['nonce']) is str and str(uuid.UUID(owner['nonce'])) == owner['nonce'],
        'Canonical original owner nonce')
    start = owner['started_monotonic_ns']
    require(owner['diagnostic_deadline_monotonic_ns'] == start+240*10**9
        and owner['outer_deadline_monotonic_ns'] == start+270*10**9,
        'Original 240/270-second timeline cannot renew')
    if not fixture_only:
        require(owner['pid'] == os.getpid() and start <= time.monotonic_ns()
            < owner['diagnostic_deadline_monotonic_ns'], 'Same original live issuing operator process')
    return copy.deepcopy(owner)


class FixtureProviders:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is FixtureProviders and key is _FIXTURE_KEY, 'Explicit private CPU fixture factory only')
        return super().__new__(cls)


def _callbacks(callbacks):
    require(type(callbacks) is dict and set(callbacks) == set(SEQUENCE_NAMES)
        and all(callable(callbacks[name]) for name in SEQUENCE_NAMES), 'Closed six explicit callbacks')
    return dict(callbacks)


def make_fixture_providers(callbacks):
    values = _callbacks(callbacks)
    token = FixtureProviders(_FIXTURE_KEY)
    _FIXTURE_PROVIDERS[token] = values
    return token


def execute_sequence(providers, owner, *, fixture_only=False, _production_key=None):
    """Once-only callback sequencing; returned metadata never grants authority.

    Fixture callbacks execute only in their own explicit CPU scope. Production
    callbacks are built solely by run(), and genuine private gate tokens still
    decide actual entry. The final raw capture is attempted even after failure
    or expiry; it creates no cleanup or renewed execution permission.
    """
    global _SEQUENCE_ATTEMPTED
    require(type(fixture_only) is bool, 'Typed explicit fixture mode')
    if fixture_only:
        require(type(providers) is FixtureProviders and providers in _FIXTURE_PROVIDERS,
            'Original explicit registered fixture providers')
        callbacks = _callbacks(_FIXTURE_PROVIDERS[providers])
    else:
        require(_production_key is _PRODUCTION_KEY, 'Only closed production run builds native callbacks')
        callbacks = _callbacks(providers)
    require(not _SEQUENCE_ATTEMPTED, 'One original sequence attempt, including failed attempt')
    _SEQUENCE_ATTEMPTED = True
    result = dict(status='SEQUENCE_FAILED', fixture_only=fixture_only,
        callback_order=[], attempts={name:0 for name in SEQUENCE_NAMES},
        returned={name:False for name in SEQUENCE_NAMES}, first_operation_failure=None,
        secondary_failures=[], run_return_value=None, captured_native_actual=None, **policy())
    def invoke(name, *args):
        result['callback_order'].append(name)
        result['attempts'][name] += 1
        value = callbacks[name](*args)
        result['returned'][name] = True
        return value
    stage = 'validate_owner'
    try:
        original_owner = validate_owner(owner, fixture_only=fixture_only)
        stage = 'verify_cpu_archive'
        invoke(stage, original_owner)
        stage = 'publish_authorized_scope'
        invoke(stage, original_owner)
        stage = 'load_outer_token'
        token = invoke(stage)
        stage = 'load_outer_source'
        outer = invoke(stage)
        stage = 'run_outer'
        result['run_return_value'] = invoke(stage, outer, token)
        result['status'] = 'SEQUENCE_RETURNED'
    except BaseException as error:
        result['first_operation_failure'] = _failure(stage, error)
    finally:
        try:
            result['captured_native_actual'] = invoke('capture_native_actual')
        except BaseException as error:
            fact = _failure('capture_native_actual', error)
            if result['first_operation_failure'] is None:
                result['first_operation_failure'] = fact
            else:
                result['secondary_failures'].append(fact)
            result['status'] = 'SEQUENCE_FAILED'
    return result


def _catalog(raw):
    tree = ast.parse(raw, filename=CONTROL_SOURCE)
    selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == TEST_CLASS]
    require(len(selected) == 1, 'One current operator control class')
    names = sorted(node.name for node in selected[0].body
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'))
    require(len(names) == len(set(names)) == 2, 'Exactly two actual loader controls')
    return [name+' ('+TEST_MODULE+'.'+TEST_CLASS+')' for name in names]


def previous_scope():
    final = strict_json(read_bound(CPU_FINAL))
    require(final['status'] == 'COMPLETE_CURRENT_NATIVE_ENTRY_WIRING_CPU_ARCHIVE'
        and final['runtime_result'] == 'PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'
        and final['archive_complete'] is True and final['native_namespace_absent'] is True,
        'Pinned complete positive E237 CPU archive')
    bindings = final['artifact_bindings']
    require(type(bindings) is list and len(bindings) == 23
        and len({item['path'] for item in bindings}) == 23
        and all(item['path'].rsplit('/',1)[0] == CPU_NAMESPACE for item in bindings)
        and {Path(item['path']).name for item in bindings}|{'final_receipt_v1.json'}
            == {path.name for path in (ROOT/CPU_NAMESPACE).iterdir()}, 'Exact closed24 previous archive')
    baseline = strict_json(read_bound(next(item for item in bindings
        if item['path'] == CPU_NAMESPACE+'/preservation_baseline_v1.json')))
    sources = final['source_snapshots']
    require(type(sources) is list and len(sources) == 82
        and len({row['binding']['path'] for row in sources}) == 82, 'Unchanged current CPU82 source graph')
    history = final['protected_history_after']
    require(history['files'] == len(baseline['protected_snapshots'])
        and history['bytes'] == sum(row['binding']['bytes'] for row in baseline['protected_snapshots'])
        and history['raw_sha256_unchanged'] is True and history['identity_five_fields_unchanged'] is True,
        'Previous protected scope still matches its completed archive')
    rows = {}
    def add(row):
        path = row['binding']['path']
        require(path not in rows or rows[path] == row, 'Exact overlapping custody rows')
        read_bound(row['binding'], row['identity'])
        rows[path] = copy.deepcopy(row)
    for row in baseline['protected_snapshots']+sources:
        add(row)
    for binding in bindings+[CPU_FINAL, baseline['formal_thesis_body']]:
        unused, row = raw_snapshot(binding['path'])
        require(row['binding'] == binding, 'Previous closed raw artifact still matches')
        add(row)
    old_record = next(item for item in final['documentation_bindings'] if item['path'] == OLD_RECORD)
    unused, row = raw_snapshot(OLD_RECORD)
    require(row['binding'] == old_record, 'Immutable R080 raw still matches its completed archive')
    add(row)
    old_operator_final = dict(path='logs/e238_native_init_operator_20261012/final_receipt_v1.json',bytes=30254,sha256='d0c315c0bdf2159f669633d2485cf891b87a987529314445708d51a783c5e802')
    saved = strict_json(read_bound(old_operator_final))
    require(saved['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE','Old operator failure remains failed')
    for source_row in saved['source_snapshots']:
        add(source_row)
    old_record = next(item for item in saved['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-12-native-init-operator.md')
    for item in saved['artifact_bindings']+[old_operator_final,old_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'Old failed operator raw is unchanged')
        add(held_row)
    previous_operator_final = dict(path='logs/e240_real_native_init_operator_20261013/final_receipt_v1.json',bytes=33498,sha256='484694e5ebf760dd8a1ad43786174b234b31649dfa428a212005e0e7972f2b0e')
    previous_operator = strict_json(read_bound(previous_operator_final))
    require(previous_operator['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR','Previous native failure is not upgraded')
    for held_row in previous_operator['source_snapshots']+previous_operator['native_raw_capture']['raw_membership']:
        add(held_row)
    previous_record = next(item for item in previous_operator['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-native-model-initialization.md')
    for item in previous_operator['artifact_bindings']+[previous_operator_final,previous_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'Previous native-failure raw preserved')
        add(held_row)
    timeout_final = dict(path='logs/e242_parent_cli_native_init_20261013/final_receipt_v1.json',bytes=34970,sha256='a6f70cf1f0a282ad90ad6ce48ec1635659ebb477c4ebfeeaf481ad24c306ad56')
    timeout = strict_json(read_bound(timeout_final))
    require(timeout['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR', 'E242 timeout remains failed')
    for held_row in timeout['source_snapshots']+timeout['native_raw_capture']['raw_membership']:
        add(held_row)
    timeout_record = next(item for item in timeout['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-native-model-initialization-r2.md')
    for item in timeout['artifact_bindings']+[timeout_final,timeout_record]:
        unused, held_row = raw_snapshot(item['path'])
        require(held_row['binding']==item,'E242 original timeout and closure evidence preserved')
        add(held_row)
    path_failure_binding=dict(path='logs/e245_bounded_hash_native_init_20261013/final_receipt_v1.json',bytes=30889,sha256='5534a86ac70245f7a138f6fef84cab39ade59f170792ee15a5c5d96bee7389ea')
    path_failure=strict_json(read_bound(path_failure_binding))
    require(path_failure['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE','Original path failure remains pre-resource')
    for held_row in path_failure['source_snapshots']:
        add(held_row)
    path_record=next(item for item in path_failure['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-bounded-hash-native-init.md')
    for item in path_failure['artifact_bindings']+[path_failure_binding,path_record]:
        unused,held_row=raw_snapshot(item['path']);require(held_row['binding']==item,'Original path failure raw preserved');add(held_row)
    publication_failure_binding=dict(path='logs/e246_bounded_hash_native_init_20261013/final_receipt_v1.json',bytes=35316,sha256='94773c9659b7be1b2a78515d627a33bfd337ce1a89d492ca135b9389d075c324')
    publication_failure=strict_json(read_bound(publication_failure_binding))
    require(publication_failure['execution_result']=='FAILED_BOUND_NATIVE_INIT_OPERATOR','E246 publication failure remains failed')
    for row in publication_failure['source_snapshots']+publication_failure['native_raw_capture']['raw_membership']:
        add(row)
    publication_record=next(item for item in publication_failure['documentation_bindings'] if item['path']=='paper-workbench/records/2026-10-13-bounded-hash-native-init-r2.md')
    for item in publication_failure['artifact_bindings']+[publication_failure_binding,publication_record]:
        unused,row=raw_snapshot(item['path']);require(row['binding']==item,'E246 actual worker success and parent publication failure preserved');add(row)
    staged_binding = next(item for item in bindings if item['path'] == CPU_NAMESPACE+'/staged_native_protocol_v1.json')
    staged = strict_json(read_bound(staged_binding))
    require(type(staged['sources']) is list and len(staged['sources']) == 76
        and all(row in sources for row in staged['sources'])
        and staged['native_execution_authorized'] is False and staged['activation_pending'] is True,
        'Unchanged native76 inventory and staged non-authorizing declarations')
    return [rows[path] for path in sorted(rows)], baseline, final, staged_binding


def _assert_cpu_only():
    require(not any(name.split('.')[0] in ('torch','numpy','psutil','models','datasets','utils','trainers','requests','paramiko')
        for name in sys.modules), 'CPU operator controls import no framework, model or network')
    native_absent()


def prepare():
    require(not OUT.exists(), 'Fresh independent operator namespace')
    _assert_cpu_only()
    protected, prior_baseline, final, staged_binding = previous_scope()
    new = [raw_snapshot(path, 1<<20)[1] for path in sorted((SOURCE, CONTROL_SOURCE))]
    cases = _catalog(read_bound(next(row['binding'] for row in new
        if row['binding']['path'] == CONTROL_SOURCE), maximum=1<<20))
    baseline = dict(schema=SCHEMA, protected_snapshots=protected,
        formal_thesis_body=copy.deepcopy(prior_baseline['formal_thesis_body']),
        mutable_document_paths=list(DOCUMENT_PATHS), prior_final_binding=copy.deepcopy(CPU_FINAL),
        derivation='prior_baseline_union_CPU82_closed24_immutable_R082_plus_E238',
        protected_files=len(protected), protected_bytes=sum(row['binding']['bytes'] for row in protected))
    protocol = dict(schema=SCHEMA, namespace=NAMESPACE, reserved_native_namespace=NATIVE_NAMESPACE,
        preparation_ready=True, prior_final_binding=copy.deepcopy(CPU_FINAL),
        staged_protocol_binding=staged_binding, frozen_probe_sources=new,
        original_core_sources=copy.deepcopy(final['source_snapshots']), original_core_source_count=82,
        original_native_source_count=76, source_binding_scope='new_operator_and_checks_separate_from_current_CPU82_native76',
        controls=2, control_cases=cases, original_limits=copy.deepcopy(ORIGINAL_LIMITS), cpu_limits=copy.deepcopy(CPU_LIMITS),
        output_budget_scope=dict(original_native_namespace=NATIVE_NAMESPACE,
            original_native_cap_bytes=32<<20, original_native_reserve_bytes=1<<20,
            external_operator_metadata_namespace=NAMESPACE, external_metadata_cap_bytes=32<<20,
            external_metadata_reserve_bytes=1<<20, budgets_pooled=False,
            external_metadata_is_in_native_export_closure=False, OS_output_closure_proved=False),
        execution_scope='MODEL_INIT_ZERO_FORWARD', required_execution=['same_original_operator_PID',
            'raw_canonical_gate_private_registry', 'one_unrenewed_240_270_timeline',
            'original_native_runtime_material_target_ABI_process_cleanup_gates'], **policy())
    OUT.mkdir()
    baseline_binding = publish('preservation_baseline_v1.json', baseline)
    protocol['preservation_baseline_binding'] = baseline_binding
    protocol['history_before'] = recheck(protected)
    _assert_cpu_only()
    return dict(status='PREPARED_BOUND_NATIVE_INIT_OPERATOR', protocol_binding=publish('protocol_v1.json', protocol),
        native_namespace_absent=True, **policy())


def _reviewed(*, verify_custody=True):
    require(type(verify_custody) is bool, 'Explicit typed custody verification choice')
    protocol, binding = load('protocol_v1.json')
    peer, peer_binding = load('source_peer_review_v1.json')
    require(protocol['schema'] == SCHEMA and protocol['namespace'] == NAMESPACE
        and protocol['prior_final_binding'] == CPU_FINAL and protocol['original_limits'] == ORIGINAL_LIMITS
        and protocol['cpu_limits'] == CPU_LIMITS and protocol['controls'] == 2
        and protocol['preparation_ready'] is True, 'Exact current operator protocol')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['author_is_reviewer'] is True and peer['native_execution_performed'] is False
        and peer['protocol_binding'] == binding and peer['frozen_probe_sources'] == protocol['frozen_probe_sources'],
        'Explicit labelled source self-review; not independent')
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    if verify_custody:
        recheck(protocol['frozen_probe_sources'])
        recheck(baseline['protected_snapshots'])
    return protocol, binding, peer_binding, baseline


def _consume(name, protocol_binding):
    return publish(name, dict(attempt=1, automatic_retries=0, protocol_binding=protocol_binding))


def controls():
    _assert_cpu_only()
    protocol, pb, peer_binding, baseline = _reviewed()
    marker = _consume('controls_consumed_v1.json', pb)
    started = time.perf_counter_ns()
    log, stdout = io.StringIO(), io.StringIO()
    result = None
    failure = None
    test_module = None
    try:
        row = next(row for row in protocol['frozen_probe_sources'] if row['binding']['path'] == CONTROL_SOURCE)
        raw = read_bound(row['binding'], row['identity'], 1<<20)
        require(TEST_MODULE not in sys.modules, 'One current held control module load')
        test_module = types.ModuleType(TEST_MODULE)
        test_module.__file__, test_module.__package__, test_module.__cached__ = str(ROOT/CONTROL_SOURCE), 'tests.regression', None
        sys.modules[TEST_MODULE] = test_module
        exec(compile(raw, test_module.__file__, 'exec', dont_inherit=True), test_module.__dict__)
        suite = unittest.TestLoader().loadTestsFromName(TEST_CLASS, module=test_module)
        previous_stdout = sys.stdout
        try:
            sys.stdout = stdout
            result = unittest.TextTestRunner(stream=log, verbosity=2, descriptions=False).run(suite)
        finally:
            sys.stdout = previous_stdout
    except BaseException as error:
        failure = _failure('operator_controls', error)
    try:
        _assert_cpu_only()
        recheck(protocol['frozen_probe_sources'])
        history = recheck(baseline['protected_snapshots'])
    except BaseException as error:
        if failure is None:
            failure = _failure('controls_terminal', error)
        history = None
    elapsed = (time.perf_counter_ns()-started)/10**9
    if elapsed > CPU_LIMITS['wall_seconds'] and failure is None:
        failure = _failure('controls_terminal', ValueError('Original observed CPU control bound'))
    stdout_binding = publish_raw('controls_stdout_v1.txt', stdout.getvalue().encode('utf8'))
    stderr_binding = publish_raw('controls_stderr_v1.txt', log.getvalue().encode('utf8'))
    headers = [line.rsplit(' ... ',1) for line in log.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    facts = None if test_module is None else getattr(test_module, 'CASE_FACTS', None)
    exact = len(headers) == 2 and {row[0] for row in headers} == set(protocol['control_cases']) and all(row[1] == 'ok' for row in headers)
    fact_match = type(facts) is dict and set(facts) == {name.split(' ',1)[0] for name in protocol['control_cases']}
    passed = result is not None and result.wasSuccessful() and result.testsRun == 2 and not result.skipped and exact and fact_match and failure is None
    receipt = dict(schema=SCHEMA, status='PASS' if passed else 'FAIL', attempts=1,
        tests=0 if result is None else result.testsRun, fresh_tests=0 if result is None else result.testsRun,
        retained_tests=0, failures=0 if result is None else len(result.failures),
        errors=0 if result is None else len(result.errors), skipped=0 if result is None else len(result.skipped),
        exact_named_headers=exact, case_facts_match_named_methods=fact_match, case_facts=facts,
        raw_stdout_binding=stdout_binding, raw_log_binding=stderr_binding, control_marker_binding=marker,
        source_review_binding=peer_binding, protocol_binding=pb, elapsed_seconds=elapsed,
        failure=failure, protected_history_after=history, native_namespace_absent=True, **policy())
    return dict(status=receipt['status'], control_receipt_binding=publish('control_receipt_v1.json', receipt), **policy())


def _held_anchor(module, raw, row, *, gate=False):
    require(type(module) is types.ModuleType and sys.modules.get(module.__name__) is module
        and module.__file__ == str(ROOT/row['binding']['path'])
        and vars(module).get('__held_source_namespace__') is vars(module)
        and vars(module).get('__held_source_binding__') == row['binding']
        and vars(module).get('__held_source_identity__') == row['identity'], 'Original held canonical source namespace')
    compiled = compile(raw, module.__file__, 'exec', dont_inherit=True)
    held = vars(module).get('__held_source_code__')
    require(type(held) is types.CodeType and _stable_code_key(held) == _stable_code_key(compiled), 'Original held top-level module code')
    codes = {}
    def collect(code):
        for value in code.co_consts:
            if type(value) is types.CodeType:
                codes.setdefault((value.co_name,value.co_firstlineno), []).append(_stable_code_key(value))
                collect(value)
    collect(compiled)
    def check(function):
        require(type(function) is types.FunctionType and function.__globals__ is vars(module)
            and _stable_code_key(function.__code__) in codes.get((function.__code__.co_name,function.__code__.co_firstlineno),()),
            'Original source function code and globals')
    for node in ast.parse(raw, filename=module.__file__).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            check(vars(module).get(node.name))
        elif isinstance(node, ast.ClassDef):
            cls = vars(module).get(node.name)
            require(isinstance(cls,type) and cls.__module__ == module.__name__, 'Original held source class identity')
            for member in node.body:
                if isinstance(member,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    value = vars(cls).get(member.name)
                    if isinstance(value,(classmethod,staticmethod)):
                        value = value.__func__
                    if isinstance(value,property):
                        for function in (value.fget,value.fset,value.fdel):
                            if function is not None:
                                check(function)
                    else:
                        check(value)
    ownership = vars(module).get('__held_source_ownership__')
    require(type(ownership) is dict and ownership.get('namespace') is vars(module)
        and type(ownership.get('originals')) is dict
        and all(vars(module).get(name) is value for name,value in ownership['originals'].items()),
        'Original private registries and function identity anchors')
    required = {'_KEY','_TOKENS','NativeEntryToken'} if gate else {
        'SOURCE','ROOT','OUT','GATE_SOURCE','GATE_MODULE','_CURRENT_READER_CPU_NAMESPACE','_CURRENT_READER_SOURCE'}
    require(required <= set(ownership['originals']), 'Required original authority and configuration anchors')
    read_bound(row['binding'], row['identity'], 1<<20)
    return module


def load_held_source(row, name, *, gate=False):
    require(name in (GATE_MODULE, OUTER_MODULE) and row['binding']['path']
        == (GATE_SOURCE if gate else OUTER_SOURCE), 'Fixed original gate or outer source')
    require(name not in sys.modules and 'assets' not in sys.modules
        and not any(value.startswith('assets.') and value != GATE_MODULE for value in sys.modules),
        'Fresh direct operator raw namespace without a project package')
    raw = read_bound(row['binding'], row['identity'], 1<<20)
    compiled = compile(raw, str(ROOT/row['binding']['path']), 'exec', dont_inherit=True)
    module = types.ModuleType(name)
    module.__file__, module.__package__, module.__cached__ = str(ROOT/row['binding']['path']), 'assets', None
    sys.modules[name] = module
    exec(compiled, module.__dict__)
    read_bound(row['binding'], row['identity'], 1<<20)
    module.__held_source_binding__, module.__held_source_identity__ = copy.deepcopy(row['binding']), copy.deepcopy(row['identity'])
    module.__held_source_namespace__, module.__held_source_code__ = module.__dict__, compiled
    names = {node.name for node in ast.parse(raw).body
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
    names |= {'_KEY','_TOKENS','NativeEntryToken'} if gate else {
        'SOURCE','ROOT','OUT','GATE_SOURCE','GATE_MODULE','_CURRENT_READER_CPU_NAMESPACE','_CURRENT_READER_SOURCE'}
    module.__held_source_ownership__ = dict(namespace=module.__dict__,
        originals={label:vars(module)[label] for label in names})
    return _held_anchor(module, raw, row, gate=gate)


def capture_native_actual():
    try:
        (ROOT/NATIVE_NAMESPACE).lstat()
    except FileNotFoundError:
        return dict(native_namespace_exists=False, actual_binding=None, actual_value=None,
            raw_membership=[], native_actual_decode_failure=None, physical_cleanup_verified=False)
    rows = []
    total = 0
    actual_raw = actual_row = None
    for path in sorted((ROOT/NATIVE_NAMESPACE).iterdir()):
        raw, row = raw_snapshot(path, ORIGINAL_LIMITS['raw_export_bytes'])
        total += len(raw)
        require(total+ORIGINAL_LIMITS['export_reserve_bytes'] <= ORIGINAL_LIMITS['raw_export_bytes'], 'Original native output cap and reserve')
        rows.append(row)
        if path.name == 'actual_outcome_v1.json':
            actual_raw, actual_row = raw, row
    if actual_row is None:
        for row in rows:
            if row['binding']['path'].endswith('/actual_outcome_publication_failure_v1.json'):
                actual_raw, actual_row = read_bound(row['binding'], row['identity'], 32<<20), row
                break
    value = failure = None
    if actual_raw is not None:
        try:
            value = strict_json(actual_raw)
        except BaseException as error:
            failure = _failure('native_actual_decode', error)
    return dict(native_namespace_exists=True, actual_binding=None if actual_row is None else actual_row['binding'],
        actual_identity=None if actual_row is None else actual_row['identity'], actual_value=value,
        raw_membership=rows, native_actual_decode_failure=failure, physical_cleanup_verified=False)


def classify_native_saved(capture, protocol_binding):
    """Inspect original saved facts, without native calls or new release proof."""
    result = dict(status='UNKNOWN_NATIVE_ACTUAL', core_actual_status=None,
        core_model_init_completion_saved=False, core_owned_cleanup_saved=False,
        physical_release_independently_requeried=False, native_protocol_binding=protocol_binding)
    if type(capture) is not dict or capture.get('actual_binding') is None or type(capture.get('actual_value')) is not dict:
        return result
    value = capture['actual_value']
    result['core_actual_status'] = value.get('status')
    gate = value.get('activation_gate')
    require(type(gate) is dict and gate.get('protocol_binding') == protocol_binding
        and gate.get('role') == 'outer' and gate.get('mode') == 'NATIVE_MODEL_INIT_ENTRY'
        and gate.get('consumed') is True and type(gate.get('consumptions')) is int and gate['consumptions'] == 1
        and gate.get('operations_verified') == ['run'] and gate.get('lifetime_renewed') is False,
        'Original core actual joins its nested activation gate protocol')
    result['status'] = 'SAVED_NATIVE_FAILURE'
    if value.get('status') != 'PASS_NATIVE_MODEL_INIT_AND_CLEANUP':
        return result
    require(value.get('errors') == [] and value.get('first_operation_failure') is None
        and value.get('ledger_secondary_failure_facts') == []
        and type(value.get('forward_calls')) is int and value['forward_calls'] == 0
        and type(value.get('optimizer_updates')) is int and value['optimizer_updates'] == 0
        and value.get('scientific_completion') is False and value.get('automatic_retries') == 0
        and value.get('budget_extension') is False and value.get('training_admission') == 'NO_GO',
        'Saved core completion preserves zero-forward and scientific limits')
    review = value.get('original_model_init_completion_review')
    cleanup = value.get('outer_cleanup')
    require(type(review) is dict and review.get('status') == 'NATIVE_MODEL_INIT_SAVED_FACTS_CONSISTENT'
        and review.get('model_init_native_verified') is True and review.get('field_calls') == 0
        and type(cleanup) is dict and cleanup.get('job_empty') is True
        and cleanup.get('job_close',{}).get('closed') is True
        and cleanup.get('job_close',{}).get('close_handle_checked') is True
        and cleanup.get('failure_facts') == [] and cleanup.get('cleanup_wait_horizon_seconds') == 2
        and cleanup.get('popen_close',{}).get('physical_handle_closed') is True
        and cleanup.get('popen_close',{}).get('primary_failure') is None
        and cleanup.get('popen_close',{}).get('secondary_failures') == [], 'Original saved model and owned cleanup facts')
    worker = value.get('worker_observations')
    require(type(worker) is dict and worker.get('status') == 'PASS_NATIVE_MODEL_INIT_WORKER'
        and worker.get('field_calls') == 0 and worker.get('errors') == []
        and worker.get('execution_outcome') == 'MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
        and type(worker.get('completion_review')) is dict
        and worker['completion_review'].get('status') == 'MODEL_INIT_SAVED_FACTS_CONSISTENT'
        and worker['completion_review'].get('model_init_native_verified') is True
        and worker['completion_review'].get('scientific_completion') is False
        and type(worker['completion_review'].get('field_calls')) is int
        and worker['completion_review']['field_calls'] == 0,
        'Saved canonical current worker completed model initialization')
    backend = worker.get('backend')
    require(type(backend) is dict and backend.get('actual_model_initialized') is True
        and backend.get('platform_probe_guard',{}).get('restoration_complete') is True
        and backend.get('platform_probe_guard',{}).get('restore_conflicts') == []
        and backend.get('platform_probe_guard',{}).get('restore_errors') == []
        and backend.get('preconstruction_forward_guard',{}).get('attempts') == 0
        and backend.get('preconstruction_forward_guard',{}).get('restoration_complete') is True
        and backend.get('preconstruction_forward_guard',{}).get('restore_conflicts') == []
        and backend.get('preconstruction_forward_guard',{}).get('restore_errors') == [], 'Original saved guards restore with zero attempts')
    result.update(status='SAVED_NATIVE_MODEL_INIT_AND_CLEANUP', core_model_init_completion_saved=True,
        core_owned_cleanup_saved=True)
    return result


def summarize_native_capture(capture):
    """Keep original raw pointers; the potentially large full value is transient."""
    if capture is None:
        return None
    require(type(capture) is dict, 'Typed native raw capture summary')
    result = {key:copy.deepcopy(value) for key,value in capture.items() if key != 'actual_value'}
    actual = capture.get('actual_value')
    gate = actual.get('activation_gate') if type(actual) is dict else None
    result.update(actual_value_omitted=True, actual_value_shape_valid=type(actual) is dict,
        original_core_actual_status=None if type(actual) is not dict else actual.get('status'),
        nested_activation_gate_protocol_binding=None if type(gate) is not dict else copy.deepcopy(gate.get('protocol_binding')),
        full_actual_requires_original_raw_read=True)
    return result


def run():
    start = time.monotonic_ns()
    owner = dict(pid=os.getpid(), nonce=str(uuid.uuid4()), started_monotonic_ns=start,
        diagnostic_deadline_monotonic_ns=start+240*10**9, outer_deadline_monotonic_ns=start+270*10**9)
    protocol, pb, peer_binding, baseline = _reviewed(verify_custody=False)
    controls_value, control_binding = load('control_receipt_v1.json')
    marker = _consume('run_consumed_v1.json', pb)
    history_before = None
    original_argv = list(sys.argv)
    core_rows = {row['binding']['path']:row for row in protocol['original_core_sources']}
    gate_row, outer_row = core_rows[GATE_SOURCE], core_rows[OUTER_SOURCE]
    state = dict(gate=None, outer=None, native_protocol_binding=None, publication=None,
        gate_held_verified=False, outer_held_verified=False)
    def verify_cpu_archive(original_owner):
        nonlocal history_before
        validate_owner(original_owner, fixture_only=False)
        require(os.name == 'nt' and sys.flags.isolated == sys.flags.no_site == sys.flags.dont_write_bytecode == 1
            and tuple(sys.version_info[:3]) == (3,9,13), 'Original base isolated Windows interpreter')
        require('assets' not in sys.modules and not any(name.startswith('assets.') for name in sys.modules),
            'Native operator starts with a fresh raw project namespace')
        staged = strict_json(read_bound(protocol['staged_protocol_binding']))
        require(sys.executable == staged['runtime_profile']['base_executable']
            and list(sys.argv) == [str(ROOT/SOURCE), '--run'],
            'Exact original base executable and direct unmodified operator argv')
        require(controls_value['status'] == 'PASS' and controls_value['protocol_binding'] == pb
            and controls_value['source_review_binding'] == peer_binding
            and all(type(controls_value[key]) is int and controls_value[key] == expected for key,expected
                in (('tests',2),('fresh_tests',2),('retained_tests',0),('failures',0),('errors',0),('skipped',0),('attempts',1)))
            and controls_value['native_namespace_absent'] is True, 'Both actual loader CPU controls passed before a native attempt')
        native_absent()
        require(list(sys.argv) == original_argv, 'Original operator argv is never spoofed')
        recheck(protocol['frozen_probe_sources'])
        recheck(protocol['original_core_sources'])
        history_before = recheck(baseline['protected_snapshots'])
        state['gate'] = load_held_source(gate_row, GATE_MODULE, gate=True)
        gate_raw = read_bound(gate_row['binding'], gate_row['identity'], 1<<20)
        _held_anchor(state['gate'], gate_raw, gate_row, gate=True)
        final_row, staged, staged_row, sources = state['gate']._verify_cpu_archive(ROOT, CPU_FINAL)
        require(final_row['binding'] == CPU_FINAL and staged_row == protocol['staged_protocol_binding']
            and sources == protocol['original_core_sources'], 'Original CPU proof and source graph still match')
        state['gate_held_verified'] = True
    def publish_authorized_scope(original_owner):
        gate = _held_anchor(state['gate'], read_bound(gate_row['binding'], gate_row['identity'], 1<<20), gate_row, gate=True)
        state['publication'] = gate.publish_authorized_scope(original_owner=original_owner,
            authorization_scope='MODEL_INIT_ZERO_FORWARD', root=ROOT)
        state['native_protocol_binding'] = raw_snapshot(NATIVE_NAMESPACE+'/protocol_v1.json', 2<<20)[1]['binding']
        return state['publication']
    def load_outer_token():
        gate = _held_anchor(state['gate'], read_bound(gate_row['binding'], gate_row['identity'], 1<<20), gate_row, gate=True)
        return gate.load_role_token('outer', root=ROOT)
    def load_outer_source():
        state['outer'] = load_held_source(outer_row, OUTER_MODULE)
        state['outer_held_verified'] = True
        return state['outer']
    def run_outer(outer, token):
        require(outer is state['outer'] and list(sys.argv) == original_argv, 'Original held outer and unchanged operator argv')
        _held_anchor(state['gate'], read_bound(gate_row['binding'], gate_row['identity'], 1<<20), gate_row, gate=True)
        _held_anchor(outer, read_bound(outer_row['binding'], outer_row['identity'], 1<<20), outer_row)
        return outer.run(token)
    providers = dict(verify_cpu_archive=verify_cpu_archive, publish_authorized_scope=publish_authorized_scope,
        load_outer_token=load_outer_token, load_outer_source=load_outer_source, run_outer=run_outer,
        capture_native_actual=capture_native_actual)
    stdout, stderr = io.StringIO(), io.StringIO()
    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = stdout, stderr
        sequence = execute_sequence(providers, owner, fixture_only=False, _production_key=_PRODUCTION_KEY)
    finally:
        sys.stdout, sys.stderr = saved_stdout, saved_stderr
    failures = []
    classification = dict(status='UNKNOWN_NATIVE_ACTUAL', core_model_init_completion_saved=False,
        core_owned_cleanup_saved=False, physical_release_independently_requeried=False)
    history_after = source_after = None
    try:
        recheck(protocol['frozen_probe_sources'])
        recheck(protocol['original_core_sources'])
        if state['gate'] is not None:
            _held_anchor(state['gate'], read_bound(gate_row['binding'], gate_row['identity'], 1<<20), gate_row, gate=True)
        if state['outer'] is not None:
            _held_anchor(state['outer'], read_bound(outer_row['binding'], outer_row['identity'], 1<<20), outer_row)
        source_after = dict(new_sources=2, core_sources=82, raw_and_identity_unchanged=True,
            gate_held_verified=state['gate_held_verified'], outer_held_verified=state['outer_held_verified'])
        history_after = recheck(baseline['protected_snapshots'])
    except BaseException as error:
        failures.append(_failure('operator_terminal_custody', error))
    try:
        if state['native_protocol_binding'] is not None:
            classification = classify_native_saved(sequence['captured_native_actual'], state['native_protocol_binding'])
    except BaseException as error:
        failures.append(_failure('saved_native_classification', error))
    capture_summary = summarize_native_capture(sequence['captured_native_actual'])
    sequence['captured_native_actual'] = capture_summary
    passed = (sequence['status'] == 'SEQUENCE_RETURNED' and sequence['first_operation_failure'] is None
        and not sequence['secondary_failures'] and not failures
        and classification['status'] == 'SAVED_NATIVE_MODEL_INIT_AND_CLEANUP')
    status = 'PASS_BOUND_NATIVE_INIT_OPERATOR' if passed else ('FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE'
        if sequence['attempts']['run_outer'] == 0 else 'FAILED_BOUND_NATIVE_INIT_OPERATOR')
    stdout_binding = publish_raw('operator_stdout_v1.txt', stdout.getvalue().encode('utf8'))
    stderr_binding = publish_raw('operator_stderr_v1.txt', stderr.getvalue().encode('utf8'))
    actual = dict(schema=SCHEMA, status=status, protocol_binding=pb, source_review_binding=peer_binding,
        control_receipt_binding=control_binding, run_marker_binding=marker, original_owner=owner,
        original_argv=original_argv, argv_unchanged=list(sys.argv) == original_argv,
        sequence=sequence, native_protocol_binding=state['native_protocol_binding'],
        native_actual_capture=capture_summary, native_saved_classification=classification,
        native_publication=state['publication'], raw_stdout_binding=stdout_binding, raw_stderr_binding=stderr_binding,
        protected_history_before=history_before, protected_history_after=history_after,
        source_custody_after=source_after, terminal_failures=failures,
        original_limits=copy.deepcopy(ORIGINAL_LIMITS), **policy())
    return dict(status=status, actual_binding=publish('actual_outcome_v1.json', actual),
        native_actual_binding=None if sequence['captured_native_actual'] is None
            else sequence['captured_native_actual'].get('actual_binding'), **policy())


def archive():
    """Offline current evidence archive, never an original native entry replay."""
    protocol, pb = load('protocol_v1.json')
    actual, ab = load('actual_outcome_v1.json')
    peer, peer_binding = load('actual_independent_review_v1.json')
    require(actual['status'] in ('PASS_BOUND_NATIVE_INIT_OPERATOR', 'FAILED_BOUND_NATIVE_INIT_OPERATOR',
        'FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE'), 'Saved explicit operator execution outcome')
    require(peer['status'] == actual['status'] and peer['author_is_reviewer'] is True
        and peer['blocking_findings'] == [] and peer['protocol_binding'] == pb
        and peer['actual_binding'] == ab, 'Explicit labelled actual self-review; not independent')
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    history = recheck(baseline['protected_snapshots'])
    recheck(protocol['frozen_probe_sources'])
    recheck(protocol['original_core_sources'])
    capture = actual['native_actual_capture']
    if type(capture) is dict:
        for row in capture['raw_membership']:
            read_bound(row['binding'], row['identity'], 32<<20)
        names = {row['binding']['path'].rsplit('/',1)[-1] for row in capture['raw_membership']}
        if capture['native_namespace_exists']:
            require(names == {path.name for path in (ROOT/NATIVE_NAMESPACE).iterdir()},
                'Original saved native raw membership remains closed')
        else:
            native_absent()
        if capture['actual_binding'] is not None:
            raw = read_bound(capture['actual_binding'], capture.get('actual_identity'), 32<<20)
            if capture['actual_value_shape_valid']:
                saved = strict_json(raw)
                require(type(saved) is dict and saved.get('status') == capture['original_core_actual_status'],
                    'Original saved native actual raw joins its bounded metadata summary')
                nested = saved.get('activation_gate')
                require(type(nested) is dict and nested.get('protocol_binding') == actual['native_protocol_binding'],
                    'Archive joins the original nested activation gate, without a fabricated top-level core field')
                if actual['native_protocol_binding'] is not None:
                    current = classify_native_saved(dict(capture, actual_value=saved), actual['native_protocol_binding'])
                    require(current == actual['native_saved_classification'], 'Same original raw native saved-fact classification')
            else:
                require(actual['native_saved_classification']['status'] == 'UNKNOWN_NATIVE_ACTUAL',
                    'Unknown or undecodable native raw remains partial evidence without native completion proof')
    docs = [raw_snapshot(path, 1<<20)[1]['binding'] for path in DOCUMENT_PATHS]
    docpeer, unused = load('outcome_documentation_review_v1.json')
    wb, wb_binding = load('workbench_check_v1.json')
    require(docpeer['status'] == 'PASS_DOCUMENTED_NATIVE_INIT_OPERATOR_BOUNDARY'
        and docpeer['author_is_reviewer'] is True and docpeer['blocking_findings'] == []
        and docpeer['actual_binding'] == ab and docpeer['protocol_binding'] == pb
        and docpeer['documentation_bindings'] == docs and docpeer['workbench_binding'] == wb_binding
        and wb['documentation_bindings'] == docs, 'Explicit labelled documentation self-review; not independent')
    names = {path.name for path in OUT.iterdir()}
    require(names == ARTIFACT_NAMES-{'final_receipt_v1.json'}, 'Complete closed operator evidence namespace')
    formal = raw_snapshot('article/thesis_draft.md')[1]['binding']
    require(formal == baseline['formal_thesis_body'], 'Original formal thesis remains unchanged')
    final = dict(schema=SCHEMA, status='COMPLETE_BOUND_NATIVE_INIT_OPERATOR_ARCHIVE',
        execution_result=actual['status'], archive_complete=True, protocol_binding=pb, actual_binding=ab,
        actual_independent_review_binding=peer_binding,
        artifact_bindings=[raw_snapshot(path, 4<<20)[1]['binding'] for path in sorted(OUT.iterdir())],
        documentation_bindings=docs, source_snapshots=protocol['frozen_probe_sources'],
        original_core_source_snapshots=protocol['original_core_sources'], prior_final_binding=CPU_FINAL,
        formal_thesis_body=formal, protected_history_after=history, native_raw_capture=capture,
        native_saved_classification=actual['native_saved_classification'],
        original_limits=copy.deepcopy(ORIGINAL_LIMITS), offline_archive_only=True, scientific_boundary=policy())
    saved = publish('final_receipt_v1.json', final)
    require({path.name for path in OUT.iterdir()} == ARTIFACT_NAMES, 'Closed final operator archive membership')
    return dict(status=final['status'], execution_result=actual['status'], final_binding=saved, **policy())


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', namespace=NAMESPACE,
        reserved_native_namespace=NATIVE_NAMESPACE, prior_final_binding=copy.deepcopy(CPU_FINAL),
        fresh_controls=2, execution_ready=False, explicit_run_required=True,
        original_limits=copy.deepcopy(ORIGINAL_LIMITS), cpu_limits=copy.deepcopy(CPU_LIMITS), **policy())


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True))
        return 0
    actions = {'--prepare':prepare, '--controls':controls, '--run':run, '--archive':archive}
    if len(args) != 1 or args[0] not in actions:
        return 2
    result = actions[args[0]]()
    print(json.dumps(result, sort_keys=True))
    return 2 if result['status'].startswith(('FAIL','FAILED')) else 0


if __name__ == '__main__':
    raise SystemExit(main())
