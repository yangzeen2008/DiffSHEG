"""Bound entry tokens for one explicitly issued zero-forward native attempt.

Import and describe are pure. CPU fixture tokens never authorize a native
entry. Runtime issuance is a separate explicit operation after the complete
current CPU archive; it preserves all downstream physical/material gates.
This is source/custody checking, not protection from hostile in-process code.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import stat
import sys
import time
import uuid
import weakref

ROOT = Path(__file__).absolute().parents[1]
SOURCE = 'assets/development_sampling_native_activation_gate_v2.py'
SCHEMA = 'development_sampling_native_activation_gate_v2'
CPU_NAMESPACE = 'logs/e237_native_entry_wiring_cpu_r2_20261012'
NATIVE_NAMESPACE = 'logs/e237_native_entry_candidate_20261012'
SUPPORT_SOURCE = 'assets/development_sampling_native_model_init_bootstrap_v19.py'
SCOPE_SOURCE = 'assets/development_sampling_preservation_scope_v1.py'
ROLE_SOURCES = {
    'outer': 'assets/probe_development_sampling_native_model_init_v19.py',
    'parent': 'assets/development_sampling_native_model_init_parent_v19.py',
    'worker': 'assets/development_sampling_native_model_init_worker_v19.py',
}
OPERATIONS = {
    'outer': ('run', 'archive'),
    'parent': ('run', 'bootstrap', 'load'),
    'worker': ('run', 'bootstrap', 'load', 'register'),
}
ORIGINAL_LIMITS = dict(owner_seconds=900, diagnostic_seconds=240,
    outer_seconds=270, cleanup_seconds=2, source_count=128,
    source_file_bytes=1 << 20, source_total_bytes=16 << 20,
    raw_export_bytes=32 << 20, export_reserve_bytes=1 << 20)
_KEY = object()
_TOKENS = weakref.WeakKeyDictionary()
_RUNTIME_ISSUED = False
_ARCHIVE_ISSUED = False
_PUBLICATION_ATTEMPTED = False


def _require(value, message):
    if not value:
        raise RuntimeError(message)


def _binding_shape(value):
    _require(type(value) is dict and set(value) == {'path', 'bytes', 'sha256'}, 'Exact source binding')
    _require(type(value['path']) is str and value['path'] and type(value['bytes']) is int
        and 0 <= value['bytes'] <= 16 << 20 and type(value['sha256']) is str
        and len(value['sha256']) == 64 and all(c in '0123456789abcdef' for c in value['sha256']),
        'Typed finite binding')
    return copy.deepcopy(value)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(RuntimeError('Nonfinite JSON')))


def _encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def _capture(root, path, maximum=1 << 20):
    _require(type(path) is str and not Path(path).is_absolute() and not Path(path).drive
        and not Path(path).anchor and '..' not in Path(path).parts,
             'Confined activation input')
    _require((root / path).absolute().is_relative_to(root.absolute()), 'Activation input stays within workspace')
    absolute = root / path
    for member in (absolute, *absolute.parents):
        info = member.lstat()
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                 'Plain activation path')
    before = absolute.lstat()
    _require(stat.S_ISREG(before.st_mode) and 0 <= before.st_size <= maximum, 'Bounded plain input')
    with absolute.open('rb') as stream:
        _require(_identity(os.fstat(stream.fileno())) == _identity(before), 'Held original activation input')
        raw = stream.read(maximum + 1)
        _require(_identity(os.fstat(stream.fileno())) == _identity(before), 'Held identity after read')
    _require(len(raw) == before.st_size and _identity(absolute.lstat()) == _identity(before),
             'Stable activation input raw and path')
    return raw, dict(binding=dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                     identity=_identity(before))


def _read_bound(root, bound, expected_identity=None):
    bound = _binding_shape(bound)
    raw, row = _capture(root, bound['path'], max(1 << 20, bound['bytes']))
    _require(row['binding'] == bound, 'Activation raw SHA/bytes binding')
    if expected_identity is not None:
        _require(row['identity'] == expected_identity, 'Activation original five-field identity')
    return raw, row


def _owner(value, *, live=True):
    keys = {'pid', 'nonce', 'started_monotonic_ns', 'diagnostic_deadline_monotonic_ns',
            'outer_deadline_monotonic_ns'}
    _require(type(value) is dict and set(value) == keys, 'Original explicit owner timeline')
    _require(all(type(value[k]) is int and value[k] > 0 for k in keys - {'nonce'}),
             'Typed original owner values')
    _require(type(value['nonce']) is str and str(uuid.UUID(value['nonce'])) == value['nonce'], 'Owner nonce')
    _require(value['diagnostic_deadline_monotonic_ns'] == value['started_monotonic_ns'] + 240 * 10**9
        and value['outer_deadline_monotonic_ns'] == value['started_monotonic_ns'] + 270 * 10**9,
        'No gate timeline renewal or extension')
    if live:
        _require(value['started_monotonic_ns'] <= time.monotonic_ns()
            < min(value['diagnostic_deadline_monotonic_ns'], value['outer_deadline_monotonic_ns']),
            'Original gate deadline remains live')
    return copy.deepcopy(value)


class NativeEntryToken:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        _require(cls is NativeEntryToken and key is _KEY, 'Only original registered entry issuer')
        return super().__new__(cls)

    @property
    def role(self):
        return role_of(self)

    def receipt(self):
        row = _record(self)
        return _receipt(row)


def _record(token):
    _require(type(token) is NativeEntryToken and token in _TOKENS, 'Original registered entry token required')
    return _TOKENS[token]


def role_of(token):
    return _record(token)['role']


def _receipt(row):
    native = row['mode'] == 'NATIVE_MODEL_INIT_ENTRY'
    terminal = row['mode'] == 'TERMINAL_ARCHIVE_ONLY'
    return dict(schema=SCHEMA, role=row['role'], mode=row['mode'],
        status=('CONSUMED_BOUND_NATIVE_ENTRY' if row['consumed'] else 'VERIFIED_BOUND_NATIVE_ENTRY')
            if native else ('CONSUMED_BOUND_TERMINAL_ARCHIVE' if row['consumed'] else 'VERIFIED_BOUND_TERMINAL_ARCHIVE')
            if terminal else 'CPU_FIXTURE_ONLY',
        consumed=row['consumed'], consumptions=row['consumptions'],
        operations_verified=list(row['operations']), protocol_binding=copy.deepcopy(row['protocol_binding']),
        activation_request_binding=copy.deepcopy(row.get('activation_request_binding')),
        actor_source_binding=copy.deepcopy(row['source_binding']), gate_source_binding=copy.deepcopy(row.get('gate_binding')),
        issued_pid=row['pid'], original_owner_start_monotonic_ns=row.get('owner', {}).get('started_monotonic_ns'),
        gate_deadline_monotonic_ns=row.get('owner', {}).get('diagnostic_deadline_monotonic_ns'),
        lifetime_renewed=False, field_calls_authorized=0, optimizer_updates=0, training_authorized=False,
        sampling_authorized=False, full_job_authority=False, native_entry_authority=native,
        model_authority=False, actual_authority=False, can_launch=False,
        native_issuance_observed=row.get('issued_mode', row['mode']) == 'NATIVE_MODEL_INIT_ENTRY',
        hostile_inprocess_protection=False)


def make_cpu_fixture_token(role, *, source_binding, protocol_binding):
    """Explicit metadata fixture issuer, with no runtime or resource authority."""
    _require(role in ROLE_SOURCES, 'Fixed fixture role')
    source = _binding_shape(source_binding)
    _require(source['path'] == ROLE_SOURCES[role], 'Fixture source has its exact role')
    token = NativeEntryToken(_KEY)
    _TOKENS[token] = dict(role=role, mode='CPU_FIXTURE_ONLY', source_binding=source,
        protocol_binding=_binding_shape(protocol_binding), consumed=False, consumptions=0,
        operations=[], pid=os.getpid())
    return token


def consume_fixture(token, role):
    row = _record(token)
    _require(row['mode'] == 'CPU_FIXTURE_ONLY' and row['role'] == role and not row['consumed'],
             'One explicit fixture consumption; never a native entry')
    row['consumed'] = True
    row['consumptions'] += 1
    row['operations'].append('fixture_consumption')
    return _receipt(row)


def _native_row(token, role, root, *, terminal=False):
    # None and every unregistered/fixture input fail before any filesystem/native IO.
    row = _record(token)
    _require(row['mode'] == 'NATIVE_MODEL_INIT_ENTRY'
        or terminal and row['mode'] == 'TERMINAL_ARCHIVE_ONLY', 'Only original scoped runtime/terminal token')
    _require(role == row['role'] and role in ROLE_SOURCES and os.getpid() == row['pid'], 'Same original role process')
    actual_root = ROOT if root is None else Path(root).absolute()
    _require(actual_root == row['root'], 'Same originally bound workspace')
    _owner(row['owner'], live=not terminal)
    _read_bound(actual_root, row['protocol_binding'], row['protocol_identity'])
    _read_bound(actual_root, row['activation_request_binding'], row['activation_identity'])
    for source in row['sources']:
        _read_bound(actual_root, source['binding'], source['identity'])
    return row


def verify_entry_token(token, *, role, root=None):
    """Pure periodic lifetime check; original periodic source guards remain.

    Raw/id5 gates run at each actual entry, not on every existing model/hash
    callback. This does not replace or skip the original source/QPC barriers.
    """
    row = _record(token)
    _require(row['mode'] == 'NATIVE_MODEL_INIT_ENTRY' and role == row['role']
        and role in ROLE_SOURCES and os.getpid() == row['pid'], 'Same original live native role')
    actual_root = ROOT if root is None else Path(root).absolute()
    _require(actual_root == row['root'], 'Same originally bound live workspace')
    _owner(row['owner'])
    _require(row['consumed'] and row['consumptions'] == 1, 'Same consumed original live role')
    return _receipt(row)


def require_entry(token, *, role, operation, actor_source, consume=False, root=None):
    row = _record(token)
    if operation == 'archive':
        _require(role == 'outer' and actor_source == ROLE_SOURCES['outer'] and consume is False
            and row['role'] == 'outer' and row['mode'] in ('NATIVE_MODEL_INIT_ENTRY', 'TERMINAL_ARCHIVE_ONLY'),
            'Only bound outer terminal archive, without native rights')
        _require('archive' not in row['operations']
            and (row['mode'] == 'TERMINAL_ARCHIVE_ONLY' and not row['consumed']
                 or row['mode'] == 'NATIVE_MODEL_INIT_ENTRY' and row['consumed'] and row['consumptions'] == 1),
            'One terminal archive consumption')
        _native_row(token, role, root, terminal=True)
        row['mode'] = 'TERMINAL_ARCHIVE_ONLY'
        row['consumed'] = True
        row['consumptions'] = 1
        row['operations'].append('archive')
        result = _receipt(row)
        result.update(archive_only=True, native_work_authorized=False,
            expired_for_native_work=time.monotonic_ns() >= row['owner']['diagnostic_deadline_monotonic_ns'])
        return result
    _require(row['mode'] == 'NATIVE_MODEL_INIT_ENTRY', 'CPU fixture/terminal tokens cannot authorize native entry')
    _require(role == row['role'] and role in ROLE_SOURCES and operation in OPERATIONS[role]
        and type(consume) is bool, 'Exact entry role/operation')
    expected_source = SUPPORT_SOURCE if operation in ('load', 'register') else ROLE_SOURCES[role]
    _require(actor_source == expected_source, 'Exact bound entry source')
    _require(len(row['operations']) < len(OPERATIONS[role])
        and operation == OPERATIONS[role][len(row['operations'])], 'Each original role entry once, in fixed order')
    if consume:
        _require(operation == 'run' and not row['consumed'], 'One original native entry consumption')
    else:
        _require(operation != 'run' and row['consumed'] and row['consumptions'] == 1,
                 'Only a distinct inner entry verifies the original consumed role')
    _native_row(token, role, root)
    if consume:
        row['consumed'] = True
        row['consumptions'] += 1
    row['operations'].append(operation)
    return _receipt(row)


def _verify_cpu_archive(root, expected_binding=None):
    raw, final_row = _capture(root, CPU_NAMESPACE + '/final_receipt_v1.json')
    if expected_binding is not None:
        _require(final_row['binding'] == expected_binding, 'Original current CPU final binding')
    final = _json(raw)
    _require(final['status'] == 'COMPLETE_CURRENT_NATIVE_ENTRY_WIRING_CPU_ARCHIVE'
        and final['runtime_result'] == 'PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'
        and final['archive_complete'] is True, 'Complete independently reviewed current CPU archive')
    _require(type(final['artifact_bindings']) is list
        and len({row['path'] for row in final['artifact_bindings']}) == len(final['artifact_bindings'])
        and all(row['path'].startswith(CPU_NAMESPACE + '/') for row in final['artifact_bindings']),
        'Distinct confined current archive members')
    artifacts = {row['path']: row for row in final['artifact_bindings']}
    for bound in artifacts.values():
        _read_bound(root, bound)
    for name, count in [('control_receipt_v1.json', 54), ('producer_io_receipt_v1.json', 12)]:
        value = _json(_read_bound(root, artifacts[CPU_NAMESPACE + '/' + name])[0])
        _require(value['status'] == 'PASS' and value['tests'] == count
            and all(type(value[k]) is int and value[k] == v for k, v in
                [('failures', 0), ('errors', 0), ('skipped', 0), ('control_attempts', 1)]),
            'Current full fresh suite and single attempt')
    protocol = _json(_read_bound(root, artifacts[CPU_NAMESPACE + '/protocol_v1.json'])[0])
    _require(protocol['original_limits'] == ORIGINAL_LIMITS, 'Original authority limits unchanged')
    sources = protocol['frozen_probe_sources']
    _require(type(sources) is list and len({row['binding']['path'] for row in sources}) == len(sources)
        and len(sources) <= 128 and sum(row['binding']['bytes'] for row in sources) <= 16 << 20,
             'Original bounded source closure')
    _require(final['source_snapshots'] == sources, 'Same final and protocol source graph')
    for row in sources:
        _require(row['binding']['bytes'] <= 1 << 20, 'Individual source cap')
        _read_bound(root, row['binding'], row['identity'])
    scope_rows=[row for row in sources if row['binding']['path']==SCOPE_SOURCE]
    _require(len(scope_rows)==1,'Bound current pure scope verifier source')
    scope_raw=_read_bound(root,scope_rows[0]['binding'],scope_rows[0]['identity'])[0]
    # Execute held pure metadata definitions in an isolated namespace. Do not
    # preload assets or relax bootstrap's original project-package freshness.
    scope_namespace={'__name__':'bound_preservation_scope_for_activation'}
    exec(compile(scope_raw,str(root/SCOPE_SOURCE),'exec',dont_inherit=True),scope_namespace)
    baseline=_json(_read_bound(root,protocol['preservation_baseline_binding'])[0])
    scope_receipt=scope_namespace['verify_scope'](protocol,baseline)
    _require(scope_receipt['derived_scope_current_verified'] is True
        and scope_receipt['native_authority'] is False,'Exact derived CPU archive ancestry, without authority')
    _read_bound(root,scope_rows[0]['binding'],scope_rows[0]['identity'])
    staged_bound = artifacts[CPU_NAMESPACE + '/staged_native_protocol_v1.json']
    staged = _json(_read_bound(root, staged_bound)[0])
    plan = _json(_read_bound(root, artifacts[CPU_NAMESPACE + '/integration_plan_v1.json'])[0])
    contract = plan['current_native_contract']
    _require(contract['schema'] == 'e237_current_native_protocol_v9'
        and contract['blueprint']['artifact_namespace'] == CPU_NAMESPACE
        and contract['blueprint']['reserved_native_namespace'] == NATIVE_NAMESPACE
        and staged['sources'] == contract['sources']
        and all(row in sources for row in contract['sources'])
        and len({row['binding']['path'] for row in contract['sources']}) == len(contract['sources'])
        and contract['control_contract']['tests'] == 54
        and contract['control_contract']['source_binding']['path']
            == 'tests/regression/development_sampling_native_executor_integration_v4_checks.py'
        and 'assets/development_sampling_native_protocol_producer_v5.py'
            in {row['binding']['path'] for row in sources}, 'Current plan, producer, schema and complete source join')
    _require(staged['native_execution_authorized'] is False
        and staged['producer_inputs_synthetic'] is False
        and staged['current_complete_CPU_controls_verified'] is True
        and staged['control_tests'] == staged['fresh_control_tests'] == 54,
        'Actual source-bound staged producer, with no implicit activation')
    return final_row, staged, staged_bound, sources


def publish_authorized_scope(*, original_owner, authorization_scope, root=None):
    """Explicit operator call; no default command invokes this or renews a scope.

    It grants only entry into the original model-init protocol. Target, actual
    worker registration, framework, material and source gates still run there.
    """
    global _PUBLICATION_ATTEMPTED
    _require(not _PUBLICATION_ATTEMPTED, 'One authorization publication attempt, including failure')
    _PUBLICATION_ATTEMPTED = True
    _require(authorization_scope == 'MODEL_INIT_ZERO_FORWARD', 'Only explicit bounded zero-forward entry')
    actual_root = ROOT if root is None else Path(root).absolute()
    owner = _owner(original_owner)
    _require(owner['pid'] == os.getpid(), 'Original issuing outer process owns its timeline')
    final_row, staged, staged_bound, sources = _verify_cpu_archive(actual_root)
    target = actual_root / NATIVE_NAMESPACE
    _require(not target.exists(), 'Fresh native namespace, no authorization retry')
    value = copy.deepcopy(staged)
    value['native_execution_authorized'] = True
    value['execution_scope'] = 'MODEL_INIT_ZERO_FORWARD'
    value['activation_pending'] = False
    raw = _encoded(value)
    protocol_binding = dict(path=NATIVE_NAMESPACE + '/protocol_v1.json', bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest())
    request = dict(schema=SCHEMA, status='EXPLICIT_BOUND_ZERO_FORWARD_ENTRY',
        authorization_scope=authorization_scope, protocol_binding=protocol_binding,
        staged_protocol_binding=staged_bound, cpu_final_binding=final_row['binding'],
        source_manifest_sha256=hashlib.sha256(_encoded(sources)).hexdigest(),
        original_limits=copy.deepcopy(ORIGINAL_LIMITS), owner=owner, roles=sorted(ROLE_SOURCES),
        training_authorized=False, optimizer_updates=0, field_calls=0, automatic_retries=0,
        lifetime_renewed=False, sealed_outputs_read=False)
    request_raw = _encoded(request)
    _require(len(raw) + len(request_raw) + (1 << 20) <= 32 << 20, 'Original native output cap/reserve')
    target.mkdir()
    for name, contents in [('protocol_v1.json', raw), ('activation_request_v1.json', request_raw)]:
        with (target / name).open('xb') as stream:
            _require(stream.write(contents) == len(contents), 'Complete exclusive activation output')
            stream.flush()
            os.fsync(stream.fileno())
        observed, unused = _capture(actual_root, NATIVE_NAMESPACE + '/' + name)
        _require(observed == contents, 'Published original activation bytes')
    return dict(status='EXPLICIT_ENTRY_SCOPE_PUBLISHED', native_entry_scope=True,
        protocol_binding=protocol_binding, gpu_queries=0, model_calls=0, process_launches=0,
        actual_model_permission_issued=False, native_attempt_started=False, training_authorized=False)


def _load_token(role, root, *, terminal=False):
    actual_root = ROOT if root is None else Path(root).absolute()
    raw, activation_row = _capture(actual_root, NATIVE_NAMESPACE + '/activation_request_v1.json')
    request = _json(raw)
    _require(request['schema'] == SCHEMA and request['status'] == 'EXPLICIT_BOUND_ZERO_FORWARD_ENTRY'
        and request['authorization_scope'] == 'MODEL_INIT_ZERO_FORWARD'
        and request['roles'] == sorted(ROLE_SOURCES) and request['original_limits'] == ORIGINAL_LIMITS
        and request['training_authorized'] is False and request['optimizer_updates'] == 0
        and request['field_calls'] == 0 and request['automatic_retries'] == 0
        and request['lifetime_renewed'] is False and request['sealed_outputs_read'] is False,
        'Exact separate bounded activation request')
    owner = _owner(request['owner'], live=not terminal)
    if role == 'outer' and not terminal:
        _require(owner['pid'] == os.getpid(), 'Same issuing outer process, never transferred or renewed')
    final_row, staged, staged_bound, sources = _verify_cpu_archive(actual_root, request['cpu_final_binding'])
    _require(staged_bound == request['staged_protocol_binding']
        and hashlib.sha256(_encoded(sources)).hexdigest() == request['source_manifest_sha256'],
        'Same original staged source/proof graph')
    native_raw, protocol_row = _read_bound(actual_root, request['protocol_binding'])
    expected = copy.deepcopy(staged)
    expected.update(native_execution_authorized=True, execution_scope='MODEL_INIT_ZERO_FORWARD', activation_pending=False)
    _require(_json(native_raw) == expected, 'Only declared activation overlay; original native gates/caps preserved')
    by_path = {row['binding']['path']: row for row in sources}
    _require(SOURCE in by_path and ROLE_SOURCES[role] in by_path and SUPPORT_SOURCE in by_path,
             'Canonical gate and current actor are in the same frozen source graph')
    if terminal:
        actual_raw, actual_row = _capture(actual_root, NATIVE_NAMESPACE + '/actual_outcome_v1.json', 32 << 20)
        review_raw, unused = _capture(actual_root, NATIVE_NAMESPACE + '/actual_independent_review_v1.json')
        docs_raw, unused = _capture(actual_root, NATIVE_NAMESPACE + '/outcome_documentation_review_v1.json')
        actual, review, docs = _json(actual_raw), _json(review_raw), _json(docs_raw)
        _require(review['actual_outcome_binding'] == actual_row['binding']
            and docs['actual_outcome_binding'] == actual_row['binding']
            and review['protocol_binding'] == protocol_row['binding']
            and review['status'] == 'PASS' and not review['blocking_findings']
            and docs['status'] == 'PASS' and not docs['blocking_findings'],
            'Actual outcome and completed independent terminal reviews, including honest failure')
        _require(actual['protocol_binding'] == protocol_row['binding'], 'Original terminal outcome protocol')
    token = NativeEntryToken(_KEY)
    mode = 'TERMINAL_ARCHIVE_ONLY' if terminal else 'NATIVE_MODEL_INIT_ENTRY'
    _TOKENS[token] = dict(role=role, mode=mode, issued_mode=mode, root=actual_root,
        source_binding=copy.deepcopy(by_path[ROLE_SOURCES[role]]['binding']),
        gate_binding=copy.deepcopy(by_path[SOURCE]['binding']), sources=copy.deepcopy(sources),
        protocol_binding=copy.deepcopy(protocol_row['binding']), protocol_identity=protocol_row['identity'],
        activation_request_binding=copy.deepcopy(activation_row['binding']), activation_identity=activation_row['identity'],
        owner=owner, consumed=False, consumptions=0, operations=[], pid=os.getpid())
    return token


def load_role_token(role, *, root=None):
    """Called only by an explicit direct native actor after raw-bound gate load."""
    global _RUNTIME_ISSUED
    _require(not _RUNTIME_ISSUED and role in ROLE_SOURCES, 'One original runtime role issuance')
    _RUNTIME_ISSUED = True
    return _load_token(role, root)


def load_archive_token(*, root=None):
    """Reviewed offline terminal scope, never a renewed native attempt."""
    global _ARCHIVE_ISSUED
    _require(not _ARCHIVE_ISSUED, 'One reviewed terminal archive issuance')
    _ARCHIVE_ISSUED = True
    return _load_token('outer', root, terminal=True)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', default_activation_enabled=False,
        cpu_fixture_tokens_grant_native_rights=False, real_runtime_issuance_observed=False,
        native_jobs=0, process_launches=0, gpu_queries=0, model_calls=0, optimizer_updates=0,
        field_calls_authorized=0, training_authorized=False, original_limits=copy.deepcopy(ORIGINAL_LIMITS),
        hostile_inprocess_protection=False)


if __name__ == '__main__':
    _require(sys.argv[1:] in ([], ['--describe']), 'Only pure default description')
    print(json.dumps(describe(), sort_keys=True))
