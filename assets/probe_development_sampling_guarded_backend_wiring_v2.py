"""Independent E235 full-suite CPU revision for the OrderedDict fixture mismatch.

Default describe is pure. One owned worker imports real Torch for tiny CPU
fixtures. No E229 activation, project model, training, or GPU rights are issued. Source preparation, one reviewed live attempt, and archiving are
separate explicit operations; none retries or replaces a saved file.
"""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys
import types
import ast
import re
import subprocess

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e235_guarded_backend_wiring_cpu_20261012'
OUT = ROOT / NAMESPACE
SOURCE = 'assets/probe_development_sampling_guarded_backend_wiring_v2.py'
HELPER = 'assets/development_sampling_windows_runtime_preflight_v6.py'
CONTROL_SOURCE = 'tests/regression/development_sampling_guarded_backend_wiring_v2_checks.py'
PREVIOUS = 'logs/e234_guarded_backend_wiring_cpu_20261012'
PREVIOUS_FINAL = dict(path=PREVIOUS+'/final_receipt_v1.json', bytes=17190,
    sha256='e8d53fa4d6efe26e2a8aa6a9b6042c0f302e318d5497f5c1050c2f2816ee2506')
SCHEMA = 'e235_preconstruction_forward_guard_cpu_v1'
GUARD_SOURCE = 'assets/development_sampling_preconstruction_forward_guard_v1.py'
PLATFORM_GUARD_SOURCE = 'assets/development_sampling_platform_shell_probe_guard_v1.py'
BACKEND_SOURCE = 'assets/development_sampling_source_bound_model_init_backend_v18.py'
LOADER_SOURCE = 'assets/development_sampling_inference_source_loader_v19.py'
PLATFORM_SOURCE = r'C:\Users\yangz\AppData\Local\Programs\Python\Python39\Lib\platform.py'
IMPORT_POLICY = dict(schema='platform_shell_probe_fallback_v1', active_process_limit=2,
    deny_unclassified_members=True, disable_platform_shell_version_probe=True,
    native_windows_version_fallback=True, fabricate_uname_cache=False, exact_restore_required=True,
    does_not_prove_no_transient_unassociated_process=True)
FRAMEWORK_SOURCES = ('.venv/Lib/site-packages/torch/__init__.py',
    '.venv/Lib/site-packages/torch/nn/modules/module.py', '.venv/Lib/site-packages/torch/version.py', PLATFORM_SOURCE,
    'models/__init__.py','models/transformer.py','models/flow_matching.py',
    'datasets/__init__.py','datasets/rotation_converter.py','utils/__init__.py',
    'utils/motion_metrics.py','utils/rotation_repair.py','utils/prefix_conditioning.py',
    'assets/development_sampling_native_model_init_worker_v17.py',
    'assets/development_sampling_native_model_init_bootstrap_v17.py',
    'assets/development_sampling_model_init_admission_v17.py',
    'assets/development_sampling_actual_model_monitor_v17.py',
    'assets/development_sampling_source_bound_model_init_backend_v17.py',
    'assets/development_sampling_inference_source_loader_v18.py')
LIMITS = dict(wall_seconds=20, worker_self_wait_seconds=15,
    cleanup_seconds=2, tree_rss_bytes=1 << 30, raw_export_bytes=2 << 20,
    export_reserve_bytes=64 << 10, automatic_retries=0)
ORIGINAL_LIMITS = dict(owner_seconds=900, diagnostic_seconds=240,
    outer_seconds=270, cleanup_seconds=2, source_count=128,
    source_file_bytes=1 << 20, source_total_bytes=16 << 20,
    raw_export_bytes=32 << 20, export_reserve_bytes=1 << 20)
SCIENTIFIC = dict(e229_native_activation_enabled=False, gpu_queries=0,
    torch_import_required_in_owned_cpu_worker=True, arrays_decoded=False, checkpoint_read=False,
    sealed_outputs_read=False, model_calls=0, optimizer_updates=0,
    actual_project_leaf_execution=False, actual_project_model_initialized=False,
    synthetic_candidate_algorithm_dispatch_only=True, current_native_candidate_actor_connected=False,
    quality='NOT_EVALUATED', formal_margin='NOT_SET',
    full_gradient_scientific_completions='0/2', training_admission='NO_GO',
    issued_model_gpu_capabilities=0, default_execution_changed=False)
ARTIFACT_NAMES = {
    'preservation_baseline_v1.json', 'protocol_v1.json', 'source_peer_review_v1.json',
    'run_consumed_v1.json', 'runtime_attempt_v1.json', 'worker_ready_v1.json',
    'descendant_ready_v1.json', 'runtime_actual_v1.json', 'actual_outcome_v1.json',
    'actual_independent_review_v1.json', 'workbench_check_v1.json',
    'outcome_documentation_review_v1.json', 'final_receipt_v1.json',
    'guard_checks_result_v1.json', 'framework_import_admitted_v1.json'}
DOCUMENT_PATHS = (
    'paper-workbench/records/2026-10-12-guarded-backend-wiring-r2.md',
    'paper-workbench/tasks.md', 'paper-workbench/experiments.md',
    'paper-workbench/decisions.md', 'paper-workbench/records/README.md',
    'paper-workbench/DASHBOARD.md', 'PROGRESS.md', 'PAPER_WORKBENCH.md')


def require(value, message):
    if not value:
        raise ValueError(message)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def raw_snapshot(path, maximum=16 << 20):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    for member in (path, *path.parents):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and
            not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain original file ancestry')
    info = path.lstat(); before = identity(info)
    require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= maximum,
        'Bounded regular raw input')
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before,
            'Original raw opened handle identity')
        raw = stream.read(info.st_size + 1)
        require(identity(os.fstat(stream.fileno())) == before,
            'Original raw handle remained unchanged')
    require(identity(path.lstat()) == before and len(raw) == info.st_size,
        'Original raw path remained unchanged')
    try:
        label = path.relative_to(ROOT).as_posix()
    except ValueError:
        label = str(path)
    row = dict(binding=dict(path=label, bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest()), identity=before)
    return raw, row


def strict_json(raw):
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'No duplicate metadata key')
            result[key] = value
        return result
    value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    json.dumps(value, allow_nan=False)
    return value


def read_bound(binding, expected_identity=None):
    raw, row = raw_snapshot(binding['path'])
    require(row['binding'] == binding, 'Exact raw hash and bytes binding')
    if expected_identity is not None:
        require(row['identity'] == expected_identity, 'Exact original five-field identity')
    return raw


def load(name):
    raw, row = raw_snapshot(NAMESPACE+'/'+name, 1 << 20)
    return strict_json(raw), row['binding']


def publish(name, value):
    require(Path(name).name == name and name.endswith('.json'), 'Fixed JSON artifact name')
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
        allow_nan=False)+'\n').encode('utf8')
    used = sum(path.stat().st_size for path in OUT.iterdir() if path.is_file())
    require(used + len(raw) + LIMITS['export_reserve_bytes'] <= LIMITS['raw_export_bytes'],
        'Independent CPU preflight output cap and reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive publication')
        stream.flush(); os.fsync(stream.fileno())
    observed, row = raw_snapshot(NAMESPACE+'/'+name, 1 << 20)
    require(observed == raw, 'Published bytes re-read exactly')
    return row['binding']


def previous_baseline():
    final = strict_json(read_bound(PREVIOUS_FINAL))
    require(final['status'] == 'COMPLETE_CPU_GUARDED_BACKEND_WIRING_ARCHIVE'
        and final['runtime_result'] == 'FAILED_CPU_GUARDED_BACKEND_WIRING_ONLY'
        and final['archive_complete'] is True, 'Previous E234 failure is immutable and never upgraded by a later revision')
    bindings = final['artifact_bindings']
    require(len(bindings) == 14, 'Prior closed15 complete membership')
    require({(ROOT/item['path']).name for item in bindings} | {'final_receipt_v1.json'}
        == {item.name for item in (ROOT/PREVIOUS).iterdir()}, 'Exact previous namespace')
    inherited = strict_json(read_bound(next(item for item in bindings
        if item['path'].endswith('/preservation_baseline_v1.json'))))
    rows = list(inherited['protected_snapshots']) + list(final['source_snapshots']) + list(final['framework_source_observations'])
    by_path = {}
    for row in rows:
        path = row['binding']['path']
        if path in by_path:
            require(by_path[path] == row, 'Consistent overlapping protected custody')
        else:
            read_bound(row['binding'], row['identity']); by_path[path] = row
    for binding in [*bindings, PREVIOUS_FINAL, inherited['formal_thesis_body']]:
        raw, row = raw_snapshot(binding['path'])
        require(row['binding'] == binding, 'Previous saved raw artifact unchanged')
        by_path[binding['path']] = row
    record = 'paper-workbench/records/2026-10-12-guarded-backend-wiring.md'
    record_binding = next(item for item in final['documentation_bindings'] if item['path'] == record)
    read_bound(record_binding)
    unused, row = raw_snapshot(record)
    require(row['binding'] == record_binding, 'Previous immutable R077 failure bound raw unchanged')
    by_path[record] = row
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Previous Native namespace absent')
    previous_protocol = strict_json(read_bound(next(item for item in bindings
        if item['path'].endswith('/protocol_v1.json'))))
    require(len(previous_protocol['cpu_controls']) == 13, 'Preserved previous thirteen-case failed attempt')
    return sorted(by_path.values(), key=lambda row: row['binding']['path']), inherited, previous_protocol


def recheck(rows):
    for row in rows:
        read_bound(row['binding'], row['identity'])
    return dict(files=len(rows), bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def sources():
    result = [raw_snapshot(path, 1 << 20)[1] for path in sorted((SOURCE, HELPER, CONTROL_SOURCE, GUARD_SOURCE, PLATFORM_GUARD_SOURCE, BACKEND_SOURCE, LOADER_SOURCE))]
    require(len(result) <= ORIGINAL_LIMITS['source_count'] and
        sum(row['binding']['bytes'] for row in result) <= ORIGINAL_LIMITS['source_total_bytes'],
        'Original small source caps preserved')
    return result


def control_cases(path=CONTROL_SOURCE):
    raw, unused = raw_snapshot(path, 1 << 20)
    tree = ast.parse(raw, filename=path)
    names = sorted(node.name for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'))
    require(len(names) == 14 and len(set(names)) == 14, 'Fixed fourteen distinct fresh fixture cases')
    return names


def framework_sources():
    rows = [raw_snapshot(path, 1 << 20)[1] for path in FRAMEWORK_SOURCES]
    combined = sources() + rows
    require(len(combined) <= ORIGINAL_LIMITS['source_count'] and
        sum(row['binding']['bytes'] for row in combined) <= ORIGINAL_LIMITS['source_total_bytes'],
        'Combined execution and observed source catalog remains within original caps')
    return rows


def reviewed_protocol():
    protocol, binding = load('protocol_v1.json')
    require(protocol['schema'] == SCHEMA and protocol['namespace'] == NAMESPACE
        and protocol['sources'] == sources() and protocol['cpu_controls'] == control_cases()
        and protocol['framework_source_observations'] == framework_sources()
        and protocol['import_policy'] == IMPORT_POLICY,
        'Current prepared source and CPU case protocol')
    require(protocol['original_limits'] == ORIGINAL_LIMITS and protocol['preflight_limits'] == LIMITS
        and protocol['scientific_boundary'] == SCIENTIFIC, 'Unchanged declared bounds')
    peer, peer_binding = load('source_peer_review_v1.json')
    require(peer['status'] == 'READY_CPU_GUARDED_BACKEND_WIRING_ONLY'
        and peer['protocol_binding'] == binding and peer['source_snapshots'] == protocol['sources']
        and peer['author_is_reviewer'] is False and peer['native_execution_performed'] is False,
        'Independent current source review')
    return protocol, binding, peer_binding


def prepare():
    require(not OUT.exists(), 'Fresh E235 namespace; no replacement or retry')
    protected, inherited, previous_protocol = previous_baseline(); current = sources()
    profile = previous_protocol['runtime_profile']
    require(profile['base_version'] == [3, 9, 13] and profile['launch_flags'] == ['-I','-S','-B'],
        'Bound original isolated CPython profile')
    OUT.mkdir()
    baseline_binding = publish('preservation_baseline_v1.json', dict(
        protected_snapshots=protected, formal_thesis_body=inherited['formal_thesis_body']))
    protocol = dict(schema=SCHEMA, namespace=NAMESPACE, scope='HELD_CANDIDATE_BACKEND_METHOD_CPU_DISPATCH_WITH_SYNTHETIC_AUTHORITY_NO_PROJECT_EXECUTION',
        sources=current, framework_source_observations=framework_sources(), original_limits=ORIGINAL_LIMITS, preflight_limits=LIMITS,
        prior_final_binding=PREVIOUS_FINAL, preservation_baseline_binding=baseline_binding,
        runtime_profile=profile, maximum_live_attempts=1, scientific_boundary=SCIENTIFIC,
        prior_full79_counted_as_new=False, prior25_counted_as_new=False, prior_e23413_counted_as_new=False,
        revision_reason='EXACT_DICT_FIXTURE_REJECTED_REAL_ORDEREDDICT_STATE_DICT', full_fresh_suite_required=True,
        current_native_actor_candidate_connected=False, actual_project_leaf_execution_authorized=False,
        cpu_preflight_is_model_admission=False,
        native_call_timeout_is_hard_enforced=False, framework_dependency_closure_claimed=False,
        cpu_controls=control_cases(),
        import_policy=IMPORT_POLICY, maximum_control_attempts=1,
        previous_control_source_retained_but_new_runtime_required=True,
        console_launch_policy=dict(primary_flags=12, descendant_flags=8,
            strategy='DETACHED_PROCESS_WITHOUT_NEW_CONSOLE_OR_NO_WINDOW',
            previous_primary_flags=134217732, previous_descendant_flags=134217728,
            old_unknown_member_cause_inferred=False),
        coverage_gap=dict(initialization_forward_hook='POST_CONSTRUCTION_ONLY',
            actual_project_source_loader_integration_complete=False, fixture_only=True,
            candidate_guard_span='BEFORE_SYNTHETIC_SOURCE_IMPORT_THROUGH_HANDLE_CLOSE_ATTEMPT',
            class_body_before_registration_covered=False, malicious_rebinding_covered=False,
            native_or_compiled_aliases_covered=False))
    binding = publish('protocol_v1.json', protocol)
    print(json.dumps(dict(status='PREPARED_REVIEW_REQUIRED', protocol_binding=binding,
        protected_files=len(protected), sources=len(current))))


def run():
    protocol, protocol_binding, peer_binding = reviewed_protocol()
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    before = recheck(baseline['protected_snapshots'])
    publish('run_consumed_v1.json', dict(protocol_binding=protocol_binding,
        source_peer_review_binding=peer_binding, attempts=1, automatic_retries=0,
        scope=protocol['scope'], scientific_boundary=SCIENTIFIC))
    row = next(row for row in protocol['sources'] if row['binding']['path'] == HELPER)
    raw = read_bound(row['binding'], row['identity'])
    module = types.ModuleType('e235_reviewed_windows_runtime_preflight')
    module.__file__ = str(ROOT/HELPER); module.__cached__ = None
    sys.modules[module.__name__] = module
    result = None; failure = None
    try:
        exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
        result = module.run_probe(source_snapshot=row)
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error)[:2048])
    partial_runtime_capture = None
    if (OUT/'runtime_actual_v1.json').exists():
        saved_result, saved_binding = load('runtime_actual_v1.json')
        partial_runtime_capture = dict(binding=saved_binding,
            returned_result_equals_saved_held_value=result is not None)
        if result is not None:
            require(saved_result == result, 'Returned helper result joins saved held raw')
        else:
            partial_runtime_capture['value'] = saved_result
    for source in protocol['sources'] + protocol['framework_source_observations']:
        read_bound(source['binding'], source['identity'])
    after = recheck(baseline['protected_snapshots'])
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Current E229 ACT remains unactivated')
    actual = dict(schema=SCHEMA, status='RUNTIME_RESULT_REQUIRES_INDEPENDENT_REVIEW',
        protocol_binding=protocol_binding, source_peer_review_binding=peer_binding,
        result=result, driver_failure=failure, protected_before=before, protected_after=after,
        partial_runtime_capture=partial_runtime_capture,
        source_snapshots=protocol['sources'], framework_source_observations=protocol['framework_source_observations'],
        scientific_boundary=SCIENTIFIC,
        native_attempts=1, automatic_retries=0, prior_full79_counted_as_new=False, prior_e23413_counted_as_new=False,
        e229_native_namespace_absent=True, framework_dependency_closure_claimed=False)
    binding = publish('actual_outcome_v1.json', actual)
    print(json.dumps(dict(status=actual['status'], driver_failure=failure,
        actual_binding=binding)))
    return 0 if failure is None else 1


def archive():
    protocol, protocol_binding = load('protocol_v1.json')
    actual, actual_binding = load('actual_outcome_v1.json')
    review, review_binding = load('actual_independent_review_v1.json')
    require(review['actual_binding'] == actual_binding and review['protocol_binding'] == protocol_binding
        and review['author_is_reviewer'] is False, 'Current independently reviewed saved result')
    require(review['status'] in ('PASS_CPU_GUARDED_BACKEND_WIRING_ONLY',
        'FAILED_CPU_GUARDED_BACKEND_WIRING_ONLY'), 'Explicit preserved pass or failure')
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    protected = recheck(baseline['protected_snapshots'])
    for source in protocol['sources'] + protocol['framework_source_observations']:
        read_bound(source['binding'], source['identity'])
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(), 'No E229 activation')
    names = {path.name for path in OUT.iterdir()}
    require(names <= ARTIFACT_NAMES - {'final_receipt_v1.json'}, 'Closed CPU artifact name set')
    required = ARTIFACT_NAMES - {'final_receipt_v1.json', 'runtime_attempt_v1.json',
        'worker_ready_v1.json', 'descendant_ready_v1.json', 'runtime_actual_v1.json', 'guard_checks_result_v1.json', 'framework_import_admitted_v1.json'}
    require(required <= names, 'Required CPU outcome, reviews and workbench facts')
    if review['status'] == 'PASS_CPU_GUARDED_BACKEND_WIRING_ONLY':
        require(names == ARTIFACT_NAMES - {'final_receipt_v1.json'}, 'Complete success closed15')
    artifact_bindings = []
    for path in sorted(OUT.iterdir()):
        require(path.is_file() and not path.is_symlink(), 'Plain preflight namespace files')
        artifact_bindings.append(raw_snapshot(path, 1 << 20)[1]['binding'])
    documents = []
    for path in DOCUMENT_PATHS:
        documents.append(raw_snapshot(path, 1 << 20)[1]['binding'])
    docpeer, unused = load('outcome_documentation_review_v1.json')
    require(docpeer['documentation_bindings'] == documents and docpeer['actual_binding'] == actual_binding
        and docpeer['status'] == 'PASS_DOCUMENTED_CPU_BACKEND_WIRING_BOUNDARY'
        and docpeer['author_is_reviewer'] is False, 'Independent current documentation scope review')
    final = dict(schema=SCHEMA, status='COMPLETE_CPU_GUARDED_BACKEND_WIRING_ARCHIVE',
        runtime_result=review['status'], actual_binding=actual_binding,
        actual_independent_review_binding=review_binding, artifact_bindings=artifact_bindings,
        documentation_bindings=documents, source_snapshots=protocol['sources'],
        framework_source_observations=protocol['framework_source_observations'],
        protected_history_after=protected, scientific_boundary=SCIENTIFIC,
        original_limits=ORIGINAL_LIMITS, preflight_limits=LIMITS,
        e229_native_namespace_absent=True, archive_complete=True)
    binding = publish('final_receipt_v1.json', final)
    print(json.dumps(dict(status=final['status'], result=review['status'], final_binding=binding)))


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', namespace=NAMESPACE,
        native_attempts=0, preflight_limits=LIMITS, original_limits=ORIGINAL_LIMITS,
        scientific_boundary=SCIENTIFIC)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True)); return 0
    if argv == ['--prepare']:
        prepare(); return 0
    if argv == ['--run']:
        return run()
    if argv == ['--archive']:
        archive(); return 0
    raise SystemExit('Fixed --describe, --prepare, --run, or --archive only')


if __name__ == '__main__':
    raise SystemExit(main())
