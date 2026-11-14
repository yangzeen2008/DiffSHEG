"""One independent E231 Windows CPU ABI/owned-tree observation.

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
import ast
import re
import subprocess

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e231_windows_runtime_preflight_cpu_20261012'
OUT = ROOT / NAMESPACE
SOURCE = 'assets/probe_development_sampling_windows_runtime_preflight_v2.py'
HELPER = 'assets/development_sampling_windows_runtime_preflight_v2.py'
CONTROL_SOURCE = 'tests/regression/development_sampling_windows_runtime_preflight_v2_checks.py'
PREVIOUS = 'logs/e230_windows_runtime_preflight_cpu_20261012'
PREVIOUS_FINAL = dict(path=PREVIOUS+'/final_receipt_v1.json', bytes=6281,
    sha256='c298e3dadf16039633a583319dbdbb0709cd7518b389a560cfed07bfb759c34e')
SCHEMA = 'e231_windows_cpu_runtime_preflight_v1'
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
    'outcome_documentation_review_v1.json', 'final_receipt_v1.json',
    'controls_consumed_v1.json', 'controls_receipt_v1.json',
    'controls_stdout_v1.txt', 'controls_stderr_v1.txt'}
DOCUMENT_PATHS = (
    'paper-workbench/records/2026-10-12-windows-runtime-preflight-r2.md',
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
    require(final['status'] == 'COMPLETE_WINDOWS_CPU_RUNTIME_PREFLIGHT_ARCHIVE'
        and final['runtime_result'] == 'FAILED_WINDOWS_CPU_RUNTIME_OBSERVATION_ONLY'
        and final['archive_complete'] is True, 'Previous E230 failure remains a failure')
    bindings = final['artifact_bindings']
    require(len(bindings) == 10, 'Prior closed11 complete membership')
    require({(ROOT/item['path']).name for item in bindings} | {'final_receipt_v1.json'}
        == {item.name for item in (ROOT/PREVIOUS).iterdir()}, 'Exact previous namespace')
    inherited = strict_json(read_bound(next(item for item in bindings
        if item['path'].endswith('/preservation_baseline_v1.json'))))
    rows = list(inherited['protected_snapshots']) + list(final['source_snapshots'])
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
    record = 'paper-workbench/records/2026-10-12-windows-runtime-preflight.md'
    record_binding = next(item for item in final['documentation_bindings'] if item['path'] == record)
    read_bound(record_binding)
    unused, row = raw_snapshot(record)
    require(row['binding'] == record_binding, 'Previous immutable R073 bound raw unchanged')
    by_path[record] = row
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Previous Native namespace absent')
    previous_protocol = strict_json(read_bound(next(item for item in bindings
        if item['path'].endswith('/protocol_v1.json'))))
    return sorted(by_path.values(), key=lambda row: row['binding']['path']), inherited, previous_protocol


def recheck(rows):
    for row in rows:
        read_bound(row['binding'], row['identity'])
    return dict(files=len(rows), bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def sources():
    result = [raw_snapshot(path, 1 << 20)[1] for path in sorted((SOURCE, HELPER, CONTROL_SOURCE))]
    require(len(result) <= ORIGINAL_LIMITS['source_count'] and
        sum(row['binding']['bytes'] for row in result) <= ORIGINAL_LIMITS['source_total_bytes'],
        'Original small source caps preserved')
    return result


def control_cases():
    raw, unused = raw_snapshot(CONTROL_SOURCE, 1 << 20)
    tree = ast.parse(raw, filename=CONTROL_SOURCE)
    rows = sorted([dict(class_name=node.name, test_name=method.name)
        for node in tree.body if isinstance(node, ast.ClassDef)
        for method in node.body if isinstance(method, ast.FunctionDef)
        and method.name.startswith('test_')], key=lambda row: (row['class_name'],row['test_name']))
    require(0 < len(rows) <= 32 and len({(row['class_name'],row['test_name']) for row in rows}) == len(rows),
        'Bounded distinct fresh CPU controls')
    return rows


def publish_raw(name, raw):
    require(name in ('controls_stdout_v1.txt','controls_stderr_v1.txt') and type(raw) is bytes
        and len(raw) <= 64 << 10, 'Fixed bounded raw CPU test output')
    used = sum(path.stat().st_size for path in OUT.iterdir() if path.is_file())
    require(used+len(raw)+LIMITS['export_reserve_bytes'] <= LIMITS['raw_export_bytes'],
        'Shared independent preflight output cap')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive raw publication')
        stream.flush(); os.fsync(stream.fileno())
    observed, row = raw_snapshot(NAMESPACE+'/'+name, 64 << 10)
    require(observed == raw, 'Saved exact raw CPU output')
    return row['binding']


def reviewed_protocol():
    protocol, binding = load('protocol_v1.json')
    require(protocol['schema'] == SCHEMA and protocol['namespace'] == NAMESPACE
        and protocol['sources'] == sources() and protocol['cpu_controls'] == control_cases(),
        'Current prepared source and CPU case protocol')
    require(protocol['original_limits'] == ORIGINAL_LIMITS and protocol['preflight_limits'] == LIMITS
        and protocol['scientific_boundary'] == SCIENTIFIC, 'Unchanged declared bounds')
    peer, peer_binding = load('source_peer_review_v1.json')
    require(peer['status'] == 'READY_CPU_NATIVE_RUNTIME_PREFLIGHT_ONLY'
        and peer['protocol_binding'] == binding and peer['source_snapshots'] == protocol['sources']
        and peer['author_is_reviewer'] is False and peer['native_execution_performed'] is False,
        'Independent current source review')
    return protocol, binding, peer_binding


def control_output_facts(protocol, stdout_raw, stderr_raw, returncode):
    try:
        text = stderr_raw.decode('utf8')
        decoding_failure = None
    except UnicodeDecodeError:
        text = ''
        decoding_failure = 'UnicodeDecodeError'
    names = sorted([dict(class_name=class_name, test_name=name)
        for name,class_name in re.findall(r'(?m)^(test_[A-Za-z0-9_]+) \(__main__\.([A-Za-z0-9_]+)\) \.\.\. ok\r?$',text)],
        key=lambda row: (row['class_name'],row['test_name']))
    terminals = re.findall(r'(?m)^Ran ([0-9]+) tests? in [0-9.]+s\r?$',text)
    expected = len(protocol['cpu_controls'])
    accepted = (type(returncode) is int and returncode == 0 and names == protocol['cpu_controls']
        and terminals == [str(expected)] and len(re.findall(r'(?m)^OK\r?$',text)) == 1)
    return dict(accepted=accepted, named_pass_cases=names, expected_cases=expected,
        terminal_counts=terminals, returncode=returncode, raw_stdout_bytes=len(stdout_raw),
        raw_stderr_bytes=len(stderr_raw), decoding_failure=decoding_failure,
        prior_controls_counted_as_current=False)


def controls():
    protocol, protocol_binding, peer_binding = reviewed_protocol()
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    before = recheck(baseline['protected_snapshots'])
    marker_binding = publish('controls_consumed_v1.json', dict(protocol_binding=protocol_binding,
        source_peer_review_binding=peer_binding, attempts=1, automatic_retries=0,
        cpu_cases=protocol['cpu_controls'], model_calls=0, gpu_queries=0))
    command = [protocol['runtime_profile']['base_executable'],'-I','-S','-B',str(ROOT/CONTROL_SOURCE)]
    try:
        completed = subprocess.run(command,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            timeout=10,check=False)
        stdout_raw,stderr_raw,returncode = completed.stdout,completed.stderr,completed.returncode
        failure = None
    except subprocess.TimeoutExpired as error:
        stdout_raw,stderr_raw,returncode = error.stdout or b'',error.stderr or b'',None
        failure = dict(type='TimeoutExpired',seconds=10)
    except Exception as error:
        stdout_raw,stderr_raw,returncode = b'',b'',None
        failure = dict(type=type(error).__name__,message=str(error)[:2048],
            stage='CPU_control_subprocess_launch')
    stdout_binding = publish_raw('controls_stdout_v1.txt',stdout_raw)
    stderr_binding = publish_raw('controls_stderr_v1.txt',stderr_raw)
    facts = control_output_facts(protocol,stdout_raw,stderr_raw,returncode)
    for source in protocol['sources']:
        read_bound(source['binding'],source['identity'])
    after = recheck(baseline['protected_snapshots'])
    receipt = dict(schema=SCHEMA,status='PASS_CPU_RUNTIME_V2_CONTROLS' if facts['accepted'] else 'FAIL_CPU_RUNTIME_V2_CONTROLS',
        protocol_binding=protocol_binding,source_peer_review_binding=peer_binding,marker_binding=marker_binding,
        stdout_binding=stdout_binding,stderr_binding=stderr_binding,command=command,
        facts=facts,timeout_failure=failure,source_snapshots=protocol['sources'],
        protected_before=before,protected_after=after,attempts=1,automatic_retries=0,
        native_execution_performed=False,scientific_boundary=SCIENTIFIC)
    binding = publish('controls_receipt_v1.json',receipt)
    print(json.dumps(dict(status=receipt['status'],fresh_cases=facts['expected_cases'],receipt_binding=binding)))
    return 0 if facts['accepted'] else 1


def verify_controls(protocol, protocol_binding, peer_binding):
    receipt, receipt_binding = load('controls_receipt_v1.json')
    require(receipt['protocol_binding'] == protocol_binding and receipt['source_peer_review_binding'] == peer_binding
        and receipt['source_snapshots'] == protocol['sources'] and receipt['attempts'] == 1
        and receipt['automatic_retries'] == 0 and receipt['native_execution_performed'] is False,
        'Current CPU once receipt joins reviewed source protocol')
    marker = strict_json(read_bound(receipt['marker_binding']))
    require(marker['protocol_binding'] == protocol_binding and marker['source_peer_review_binding'] == peer_binding
        and marker['cpu_cases'] == protocol['cpu_controls'] and marker['attempts'] == 1,
        'Exact current CPU control marker')
    stdout_raw = read_bound(receipt['stdout_binding'])
    stderr_raw = read_bound(receipt['stderr_binding'])
    facts = control_output_facts(protocol,stdout_raw,stderr_raw,receipt['facts']['returncode'])
    require(facts == receipt['facts'] and facts['accepted'] is True
        and receipt['status'] == 'PASS_CPU_RUNTIME_V2_CONTROLS', 'Fresh CPU controls must pass before Native')
    return receipt_binding


def prepare():
    require(not OUT.exists(), 'Fresh E231 namespace; no replacement or retry')
    protected, inherited, previous_protocol = previous_baseline(); current = sources()
    profile = previous_protocol['runtime_profile']
    require(profile['base_version'] == [3, 9, 13] and profile['launch_flags'] == ['-I','-S','-B'],
        'Bound original isolated CPython profile')
    OUT.mkdir()
    baseline_binding = publish('preservation_baseline_v1.json', dict(
        protected_snapshots=protected, formal_thesis_body=inherited['formal_thesis_body']))
    protocol = dict(schema=SCHEMA, namespace=NAMESPACE, scope='WINDOWS_CPU_SYSTEM_ABI_AND_OWNED_TREE_ONLY',
        sources=current, original_limits=ORIGINAL_LIMITS, preflight_limits=LIMITS,
        prior_final_binding=PREVIOUS_FINAL, preservation_baseline_binding=baseline_binding,
        runtime_profile=profile, maximum_live_attempts=1, scientific_boundary=SCIENTIFIC,
        prior_full79_counted_as_new=False, cpu_preflight_is_model_admission=False,
        native_call_timeout_is_hard_enforced=False, framework_dependency_closure_claimed=False,
        cpu_controls=control_cases(), maximum_control_attempts=1,
        console_launch_policy=dict(primary_flags=12, descendant_flags=8,
            strategy='DETACHED_PROCESS_WITHOUT_NEW_CONSOLE_OR_NO_WINDOW',
            previous_primary_flags=134217732, previous_descendant_flags=134217728,
            old_unknown_member_cause_inferred=False),
        coverage_gap=dict(initialization_forward_hook='POST_CONSTRUCTION_ONLY',
            preconstruction_guard_required=True, observed_violation=False))
    binding = publish('protocol_v1.json', protocol)
    print(json.dumps(dict(status='PREPARED_REVIEW_REQUIRED', protocol_binding=binding,
        protected_files=len(protected), sources=len(current))))


def run():
    protocol, protocol_binding, peer_binding = reviewed_protocol()
    controls_binding = verify_controls(protocol,protocol_binding,peer_binding)
    baseline = strict_json(read_bound(protocol['preservation_baseline_binding']))
    before = recheck(baseline['protected_snapshots'])
    publish('run_consumed_v1.json', dict(protocol_binding=protocol_binding,
        source_peer_review_binding=peer_binding, attempts=1, automatic_retries=0,
        scope=protocol['scope'], scientific_boundary=SCIENTIFIC))
    row = next(row for row in protocol['sources'] if row['binding']['path'] == HELPER)
    raw = read_bound(row['binding'], row['identity'])
    module = types.ModuleType('e231_reviewed_windows_runtime_preflight')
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
    for source in protocol['sources']:
        read_bound(source['binding'], source['identity'])
    after = recheck(baseline['protected_snapshots'])
    require(not (ROOT/'logs/e229_native_executor_candidate_20261012').exists(),
        'Current E229 ACT remains unactivated')
    actual = dict(schema=SCHEMA, status='RUNTIME_RESULT_REQUIRES_INDEPENDENT_REVIEW',
        protocol_binding=protocol_binding, source_peer_review_binding=peer_binding,
        result=result, driver_failure=failure, protected_before=before, protected_after=after,
        controls_receipt_binding=controls_binding,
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
        require(names == ARTIFACT_NAMES - {'final_receipt_v1.json'}, 'Complete success closed17')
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
    if argv == ['--controls']:
        return controls()
    if argv == ['--run']:
        return run()
    if argv == ['--archive']:
        archive(); return 0
    raise SystemExit('Fixed --describe, --prepare, --run, --controls, or --archive only')


if __name__ == '__main__':
    raise SystemExit(main())
