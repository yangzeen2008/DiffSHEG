"""One independent E230 Windows CPU ABI/owned-tree observation.

Default describe is pure. No E229 activation, model, framework, or GPU rights
are issued. Source preparation, one reviewed live attempt, and archiving are
separate explicit operations; none retries or replaces a saved file.
"""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys
import types

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e230_windows_runtime_preflight_cpu_20261012'
OUT = ROOT / NAMESPACE
SOURCE = 'assets/probe_development_sampling_windows_runtime_preflight_v1.py'
HELPER = 'assets/development_sampling_windows_runtime_preflight_v1.py'
PREVIOUS = 'logs/e229_native_executor_admission_cpu_20261012'
PREVIOUS_FINAL = dict(path=PREVIOUS+'/final_receipt_v1.json', bytes=66621,
    sha256='0c97b2ef515ae6fb7e0cb3ce6f4628fcf8020adb908880b5283050125bc5386b')
SCHEMA = 'e230_windows_cpu_runtime_preflight_v1'
LIMITS = dict(wall_seconds=20, worker_self_wait_seconds=15,
    cleanup_seconds=2, tree_rss_bytes=128 << 20, raw_export_bytes=1 << 20,
    export_reserve_bytes=64 << 10, automatic_retries=0)
ORIGINAL_LIMITS = dict(owner_seconds=900, diagnostic_seconds=240,
    outer_seconds=270, cleanup_seconds=2, source_count=128,
    source_file_bytes=1 << 20, source_total_bytes=16 << 20,
    raw_export_bytes=32 << 20, export_reserve_bytes=1 << 20)
SCIENTIFIC = dict(e229_native_activation_enabled=False, gpu_queries=0,
    torch_imported=False, arrays_decoded=False, checkpoint_read=False,
    sealed_outputs_read=False, model_calls=0, optimizer_updates=0,
    quality='NOT_EVALUATED', formal_margin='NOT_SET',
    full_gradient_scientific_completions='0/2', training_admission='NO_GO',
    issued_model_gpu_capabilities=0, default_execution_changed=False)
ARTIFACT_NAMES = {
    'preservation_baseline_v1.json', 'protocol_v1.json', 'source_peer_review_v1.json',
    'run_consumed_v1.json', 'runtime_attempt_v1.json', 'worker_ready_v1.json',
    'descendant_ready_v1.json', 'runtime_actual_v1.json', 'actual_outcome_v1.json',
    'actual_independent_review_v1.json', 'workbench_check_v1.json',
    'outcome_documentation_review_v1.json', 'final_receipt_v1.json'}
DOCUMENT_PATHS = (
    'paper-workbench/records/2026-10-12-windows-runtime-preflight.md',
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
    require(final['status'] == 'COMPLETE_NATIVE_EXECUTOR_ADMISSION_CPU_ARCHIVE'
        and final['archive_complete'] is True, 'Previous complete E229 CPU archive')
    bindings = final['artifact_bindings']
    require(len(bindings) == 31, 'Prior closed32 complete membership')
    require({(ROOT/item['path']).name for item in bindings} | {'final_receipt_v1.json'}
        == {item.name for item in (ROOT/PREVIOUS).iterdir()}, 'Exact previous namespace')
    baseline_binding = next(item for item in bindings
        if item['path'].endswith('/preservation_baseline_v1.json'))
    inherited = strict_json(read_bound(baseline_binding))['protected_snapshots']
    rows = list(inherited) + list(final['source_snapshot']) + list(final['historical_project_sources'])
    rows.append(final['additional_administrative_source_snapshot'])
    by_path = {}
    for row in rows:
        path = row['binding']['path']
        if path in by_path:
            require(by_path[path] == row, 'Consistent overlapping protected custody')
        else:
            read_bound(row['binding'], row['identity']); by_path[path] = row
    for binding in [*bindings, PREVIOUS_FINAL, final['formal_thesis_body']]:
        raw, row = raw_snapshot(binding['path'])
        require(row['binding'] == binding, 'Previous saved raw artifact unchanged')
        by_path[binding['path']] = row
    record = 'paper-workbench/records/2026-10-12-native-executor-admission.md'
    record_binding = next(item for item in final['documentation_bindings'] if item['path'] == record)
    read_bound(record_binding)
    unused, row = raw_snapshot(record)
    require(row['binding'] == record_binding, 'Previous immutable R072 bound raw unchanged')
    by_path[record] = row
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Previous Native namespace absent')
    return sorted(by_path.values(), key=lambda row: row['binding']['path']), final


def recheck(rows):
    for row in rows:
        read_bound(row['binding'], row['identity'])
    return dict(files=len(rows), bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def sources():
    result = [raw_snapshot(path, 1 << 20)[1] for path in sorted((SOURCE, HELPER))]
    require(len(result) <= ORIGINAL_LIMITS['source_count'] and
        sum(row['binding']['bytes'] for row in result) <= ORIGINAL_LIMITS['source_total_bytes'],
        'Original small source caps preserved')
    return result


def prepare():
    require(not OUT.exists(), 'Fresh E230 namespace; no replacement or retry')
    protected, final = previous_baseline(); current = sources()
    preflight = strict_json(read_bound(next(binding for binding in final['artifact_bindings']
        if binding['path'].endswith('/prelaunch_inputs_v1.json'))))
    profile = preflight['runtime_snapshot']['profile']
    require(profile['base_version'] == [3, 9, 13] and profile['launch_flags'] == ['-I','-S','-B'],
        'Bound original isolated CPython profile')
    OUT.mkdir()
    baseline_binding = publish('preservation_baseline_v1.json', dict(
        protected_snapshots=protected, formal_thesis_body=final['formal_thesis_body']))
    protocol = dict(schema=SCHEMA, namespace=NAMESPACE, scope='WINDOWS_CPU_SYSTEM_ABI_AND_OWNED_TREE_ONLY',
        sources=current, original_limits=ORIGINAL_LIMITS, preflight_limits=LIMITS,
        prior_final_binding=PREVIOUS_FINAL, preservation_baseline_binding=baseline_binding,
        runtime_profile=profile, maximum_live_attempts=1, scientific_boundary=SCIENTIFIC,
        prior_full79_counted_as_new=False, cpu_preflight_is_model_admission=False,
        native_call_timeout_is_hard_enforced=False, framework_dependency_closure_claimed=False,
        coverage_gap=dict(initialization_forward_hook='POST_CONSTRUCTION_ONLY',
            preconstruction_guard_required=True, observed_violation=False))
    binding = publish('protocol_v1.json', protocol)
    print(json.dumps(dict(status='PREPARED_REVIEW_REQUIRED', protocol_binding=binding,
        protected_files=len(protected), sources=len(current))))


def run():
    protocol, protocol_binding = load('protocol_v1.json')
    require(protocol['schema'] == SCHEMA and protocol['namespace'] == NAMESPACE
        and protocol['sources'] == sources(), 'Current prepared source protocol')
    require(protocol['original_limits'] == ORIGINAL_LIMITS and protocol['preflight_limits'] == LIMITS
        and protocol['scientific_boundary'] == SCIENTIFIC, 'Unchanged declared bounds')
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    peer, peer_binding = load('source_peer_review_v1.json')
    require(peer['status'] == 'READY_CPU_NATIVE_RUNTIME_PREFLIGHT_ONLY'
        and peer['protocol_binding'] == protocol_binding and peer['source_snapshots'] == protocol['sources']
        and peer['author_is_reviewer'] is False and peer['native_execution_performed'] is False,
        'Independent current source review before one CPU native attempt')
    before = recheck(baseline['protected_snapshots'])
    publish('run_consumed_v1.json', dict(protocol_binding=protocol_binding,
        source_peer_review_binding=peer_binding, attempts=1, automatic_retries=0,
        scope=protocol['scope'], scientific_boundary=SCIENTIFIC))
    row = next(row for row in protocol['sources'] if row['binding']['path'] == HELPER)
    raw = read_bound(row['binding'], row['identity'])
    module = types.ModuleType('e230_reviewed_windows_runtime_preflight')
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
        partial_runtime_capture = dict(value=saved_result, binding=saved_binding)
        if result is not None:
            require(saved_result == result, 'Returned helper result joins saved held raw')
    for source in protocol['sources']:
        read_bound(source['binding'], source['identity'])
    after = recheck(baseline['protected_snapshots'])
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Current E229 ACT remains unactivated')
    actual = dict(schema=SCHEMA, status='RUNTIME_RESULT_REQUIRES_INDEPENDENT_REVIEW',
        protocol_binding=protocol_binding, source_peer_review_binding=peer_binding,
        result=result, driver_failure=failure, protected_before=before, protected_after=after,
        partial_runtime_capture=partial_runtime_capture,
        source_snapshots=protocol['sources'], scientific_boundary=SCIENTIFIC,
        native_attempts=1, automatic_retries=0, prior_full79_counted_as_new=False,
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
    require(review['status'] in ('PASS_WINDOWS_CPU_RUNTIME_OBSERVATION_ONLY',
        'FAILED_WINDOWS_CPU_RUNTIME_OBSERVATION_ONLY'), 'Explicit preserved pass or failure')
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    protected = recheck(baseline['protected_snapshots'])
    for source in protocol['sources']:
        read_bound(source['binding'], source['identity'])
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(), 'No E229 activation')
    names = {path.name for path in OUT.iterdir()}
    require(names <= ARTIFACT_NAMES - {'final_receipt_v1.json'}, 'Closed CPU artifact name set')
    required = ARTIFACT_NAMES - {'final_receipt_v1.json', 'runtime_attempt_v1.json',
        'worker_ready_v1.json', 'descendant_ready_v1.json', 'runtime_actual_v1.json'}
    require(required <= names, 'Required CPU outcome, reviews and workbench facts')
    if review['status'] == 'PASS_WINDOWS_CPU_RUNTIME_OBSERVATION_ONLY':
        require(names == ARTIFACT_NAMES - {'final_receipt_v1.json'}, 'Complete success closed13')
    artifact_bindings = []
    for path in sorted(OUT.iterdir()):
        require(path.is_file() and not path.is_symlink(), 'Plain preflight namespace files')
        artifact_bindings.append(raw_snapshot(path, 1 << 20)[1]['binding'])
    documents = []
    for path in DOCUMENT_PATHS:
        documents.append(raw_snapshot(path, 1 << 20)[1]['binding'])
    docpeer, unused = load('outcome_documentation_review_v1.json')
    require(docpeer['documentation_bindings'] == documents and docpeer['actual_binding'] == actual_binding
        and docpeer['status'] == 'PASS_DOCUMENTED_CPU_RUNTIME_BOUNDARY'
        and docpeer['author_is_reviewer'] is False, 'Independent current documentation scope review')
    final = dict(schema=SCHEMA, status='COMPLETE_WINDOWS_CPU_RUNTIME_PREFLIGHT_ARCHIVE',
        runtime_result=review['status'], actual_binding=actual_binding,
        actual_independent_review_binding=review_binding, artifact_bindings=artifact_bindings,
        documentation_bindings=documents, source_snapshots=protocol['sources'],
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
