"""E207: frozen CPU controls and one saved-event replay; no native entry."""
from pathlib import Path
import ast
import hashlib
import json
import os
import re
import stat
import sys

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e207_native_process_roles_20261012'
OLD = ROOT / 'logs/e206_torch_import_cpu_v2_20261012'
PRIOR = ROOT / 'logs/e204_guard_fastpath_model_init_20261012'
SOURCES = [
    'assets/development_sampling_native_process_roles_v1.py',
    'tests/regression/development_sampling_native_process_roles_v1_checks.py',
    'assets/probe_development_sampling_native_process_roles_v1.py',
]
DOCS = [
    'paper-workbench/records/2026-10-12-native-process-role-ledger.md',
    'paper-workbench/tasks.md', 'paper-workbench/claims.md',
    'paper-workbench/figures.md', 'paper-workbench/experiments.md',
    'paper-workbench/decisions.md', 'paper-workbench/records/README.md',
    'paper-workbench/DASHBOARD.md',
]
TEST_NAMES = [
    'test_complete_three_role_replay_remains_metadata_only',
    'test_unknown_partial_and_missing_create_are_rejected',
    'test_typed_identity_birth_and_pid_generation_are_rejected',
    'test_exact_images_and_commandline_role_grammar',
    'test_native_utf16_and_job_evidence_tampering',
    'test_exit_continue_close_failures_preserve_first_failure',
    'test_console_tail_survives_but_new_orphan_is_rejected',
    'test_pure_surface_budgets_and_no_execution_authority',
]
CAPS = dict(events=10000, roles=3, controls=8, replay_attempts=1,
    control_attempts=1, export_bytes=8 << 20, metadata_file_bytes=4 << 20)
OLD_FINAL = dict(path='logs/e206_torch_import_cpu_v2_20261012/final_receipt_v1.json',
    bytes=34460, sha256='145c8d8ebd74f037f176197822f6d507c26daef269a79c95cc6bd291ceb55074')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(',', ':'))


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def capture(path):
    path = Path(path).absolute()
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain evidence path ancestry')
    before = identity(path.stat())
    require(stat.S_ISREG(path.stat().st_mode), 'Regular evidence file')
    digest = hashlib.sha256(); count = 0
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Original file handle')
        while True:
            raw = stream.read(1 << 20)
            if not raw:
                break
            digest.update(raw); count += len(raw)
        require(identity(os.fstat(stream.fileno())) == before, 'Stable file handle')
    require(identity(path.stat()) == before and count == before['size'], 'Stable evidence path')
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return dict(binding=dict(path=name, bytes=count, sha256=digest.hexdigest()), identity=before)


def binding(path):
    return capture(path)['binding']


def resolve(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def recheck(rows):
    for row in rows:
        require(capture(resolve(row['binding']['path'])) == row, 'Exact raw and five-field identity')


def read(path):
    path = Path(path)
    require(path.stat().st_size <= CAPS['metadata_file_bytes'], 'Bounded JSON input')
    return json.loads(path.read_text(encoding='utf8'))


def publish_raw(name, raw):
    require(Path(name).name == name and type(raw) is bytes, 'Fixed output basename and raw bytes')
    total = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    require(len(raw) <= CAPS['metadata_file_bytes'] and total + len(raw) <= CAPS['export_bytes'],
        'Bounded metadata export')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive evidence write')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def publish(name, value):
    return publish_raw(name, (canonical(value)+'\n').encode('ascii'))


def describe():
    return dict(schema='e207_saved_native_role_diagnostic_v1', caps=CAPS,
        action='Eight new CPU controls once and one saved E206 event replay.',
        native_entries=0, framework_imports=0, model_calls=0, optimizer_updates=0,
        actual_authority=False, research_admission=False, scientific_completion=False,
        canonical_integration=False, quality='NOT_EVALUATED', training_admission='NO_GO')


def prepare():
    require(os.name == 'nt' and sys.version_info[:3] == (3, 9, 13), 'Original Windows Python 3.9.13')
    require(binding(OLD/'final_receipt_v1.json') == OLD_FINAL, 'Original E206 failed final raw')
    old_final = read(OLD/'final_receipt_v1.json'); old = read(OLD/'protocol_v1.json')
    require(binding(OLD/'protocol_v1.json') == old_final['protocol_binding'], 'Original E206 protocol')
    require(old_final['actual_outcome_status'] == 'FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC'
        and old_final['actual_attempt_succeeded'] is False, 'Original import FAIL remains')
    recheck(old_final['artifact_snapshots']); recheck(old['sources'])
    recheck(old['core_runtime']); recheck(old['protected_e204']); recheck([old['formal_body']])
    record = [r for r in old_final['documentation_snapshots'] if r['binding']['path'] ==
        'paper-workbench/records/2026-10-12-torch-import-failure-evidence.md']
    require(len(record) == 1, 'Original R048 snapshot'); recheck(record)
    prior_final = read(PRIOR/'final_receipt_v1.json'); prior = read(PRIOR/'protocol_v1.json')
    require(binding(PRIOR/'protocol_v1.json') == prior_final['protocol_binding'], 'Original E204 protocol')
    require(len(prior['sources']) == 93 and len(prior['runtime_snapshot']['files']) == 8,
        'Original canonical source and runtime counts')
    recheck(prior['sources'])
    for row in prior['runtime_snapshot']['files']:
        now = capture(resolve(row['binding']['path']))
        require(now['binding'] == row['binding'] and all(now['identity'][k] == row[k]
            for k in ('device','inode','size','mtime_ns')), 'Original runtime raw and declared identity')
    expected_artifacts = {r['binding']['path'] for r in old_final['artifact_snapshots']} | {OLD_FINAL['path']}
    require(len(expected_artifacts) == 21 and {p.relative_to(ROOT).as_posix() for p in OLD.rglob('*')
        if p.is_file()} == expected_artifacts, 'Exactly original 21 E206 files')
    paths = [resolve(r['binding']['path']) for r in old_final['artifact_snapshots']]
    paths += [OLD/'final_receipt_v1.json']
    for rows in (old['sources'], old['core_runtime'], old['protected_e204'], record,
            prior['sources'], prior['runtime_snapshot']['files']):
        paths += [resolve(r['binding']['path']) for r in rows]
    paths += [resolve(old['formal_body']['binding']['path'])]
    protected = [capture(p) for p in dict.fromkeys(paths)]
    tree = ast.parse((ROOT/SOURCES[1]).read_text(encoding='utf8'))
    methods = sorted(n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
        and n.name.startswith('test_'))
    require(methods == sorted(TEST_NAMES), 'Exactly eight frozen new methods')
    value = dict(describe(), sources=[capture(ROOT/p) for p in SOURCES],
        protected_snapshots=protected, formal_body=old['formal_body'],
        original_e206_final_binding=OLD_FINAL,
        original_e206_artifacts=21, original_e206_sources=5, original_e206_core_files=7,
        original_e206_protected_files=57, original_e204_sources=93, original_e204_runtime_files=8,
        original_e204_protocol_binding=binding(PRIOR/'protocol_v1.json'),
        original_e204_final_binding=binding(PRIOR/'final_receipt_v1.json'),
        saved_precontinue_binding=binding(OLD/'debug_events_v1.ndjson'),
        saved_final_events_binding=binding(OLD/'actual_outcome_v1.json'),
        exact_new_test_names=TEST_NAMES, no_retries=True,
        identity_scope='Saved native image path and raw commandline; no historical image byte authentication.',
        timing_scope='Member census perf_counter domain is not joined to event timing.',
        all_6909_historical_files_rehashed=False)
    OUT.mkdir(parents=True, exist_ok=False)
    return dict(status='PREPARED_CPU_SAVED_EVENT_ROLE_DIAGNOSTIC',
        protocol_binding=publish('protocol_v1.json', value))


def checked():
    p = read(OUT/'protocol_v1.json')
    require(p['schema'] == describe()['schema'] and p['caps'] == CAPS
        and p['no_retries'] is True and p['exact_new_test_names'] == TEST_NAMES, 'Frozen policy protocol')
    require([r['binding']['path'] for r in p['sources']] == SOURCES, 'Exactly three new sources')
    recheck(p['sources']); recheck(p['protected_snapshots']); recheck([p['formal_body']])
    return p


def source_peer(p):
    peer = read(OUT/'source_peer_review_v1.json')
    require(peer['status'] == 'PASS' and peer['reviewer_role'] == 'INDEPENDENT_NON_AUTHOR'
        and peer['blocking_findings'] == [] and peer['source_snapshots'] == p['sources']
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json'), 'Independent frozen source peer')
    return binding(OUT/'source_peer_review_v1.json')


def controls():
    import subprocess
    p = checked(); peer = source_peer(p)
    publish('controls_consumed_v1.json', dict(attempt=1, allowed=1,
        protocol_binding=binding(OUT/'protocol_v1.json'), source_peer_binding=peer))
    command = [str(ROOT/'.venv/Scripts/python.exe'), '-B', '-X', 'utf8', '-m', 'unittest', '-v',
        'tests.regression.development_sampling_native_process_roles_v1_checks']
    try:
        run = subprocess.run(command, cwd=str(ROOT), capture_output=True, timeout=60)
    except Exception as error:
        partial = {}
        for name, raw in (('stdout', getattr(error, 'stdout', None)),
                ('stderr', getattr(error, 'stderr', None))):
            if type(raw) is bytes:
                partial[name + '_binding'] = publish_raw('controls_partial_' + name + '_v1.txt', raw)
        publish('controls_failure_v1.json', dict(status='FAIL', first_error_type=type(error).__name__,
            first_error=str(error)[:2048], partial_output=partial, attempt_consumed=True,
            automatic_retries=0, protocol_binding=binding(OUT/'protocol_v1.json')))
        raise
    stdout = publish_raw('controls_stdout_v1.txt', run.stdout)
    stderr = publish_raw('controls_stderr_v1.txt', run.stderr)
    lines = run.stderr.decode('utf8', errors='strict').splitlines()
    headers = [line for line in lines if line.startswith('test_')]
    expected = sorted(n + ' (tests.regression.development_sampling_native_process_roles_v1_checks.'
        'NativeProcessRolesChecks) ... ok' for n in TEST_NAMES)
    summary = [line for line in lines if re.fullmatch(r'Ran 8 tests in [0-9.]+s', line)]
    ok = run.returncode == 0 and sorted(headers) == expected and len(summary) == 1
    ok = ok and [line for line in lines if line.strip()][-1:] == ['OK']
    recheck(p['sources']); recheck(p['protected_snapshots'])
    value = dict(status='PASS' if ok else 'FAIL', process_returncode=run.returncode,
        expected_methods=8, passed_methods=sum(line.endswith(' ... ok') for line in headers),
        observed_headers=headers, exact_expected_headers=expected, summary_lines=summary,
        line_parser='splitlines exact headers, count, returncode and final OK',
        methods_reexecuted=0, old_seven_methods_executed=0, attempts=1, automatic_retries=0,
        source_snapshots=p['sources'], protocol_binding=binding(OUT/'protocol_v1.json'),
        source_peer_binding=peer, stdout_binding=stdout, stderr_binding=stderr,
        new_native_entries=0, framework_imports=0, explicit_model_calls=0)
    result = publish('control_receipt_v1.json', value)
    return dict(status=value['status'], control_receipt_binding=result)


def replay():
    p = checked(); peer = source_peer(p); control = read(OUT/'control_receipt_v1.json')
    require(control['status'] == 'PASS' and control['passed_methods'] == 8
        and control['source_snapshots'] == p['sources'] and control['source_peer_binding'] == peer
        and control['protocol_binding'] == binding(OUT/'protocol_v1.json'), 'Eight current controls PASS')
    publish('replay_consumed_v1.json', dict(attempt=1, allowed=1,
        protocol_binding=binding(OUT/'protocol_v1.json'),
        control_binding=binding(OUT/'control_receipt_v1.json')))
    from assets.development_sampling_native_process_roles_v1 import NativeRoleLedger
    pre = [json.loads(line) for line in (OLD/'debug_events_v1.ndjson').read_text(encoding='utf8').splitlines()]
    actual = read(OLD/'actual_outcome_v1.json'); native = actual['debug_runtime_receipt']
    final = native['events']; launch = native['launch']
    require(len(pre) == len(final) == 209, 'Exactly saved 209 pre and final events')
    root = final[0]['identity']
    profile = dict(root_pid=launch['root_pid'], root_birth=launch['native_create_time_100ns'],
        root_executable=launch['command'][0], root_parent_pid=root['parent_pid'],
        root_commandline=launch['calls'][0]['arguments']['commandline'],
        system_directory='C:\\Windows\\System32', job_handle=native['job_handle'])
    ledger = NativeRoleLedger(profile); member_probes = []; live = []
    try:
        for before, after in zip(pre, final):
            ledger.observe_before_continue(before)
            if before['code'] == 3:
                live.append(before['pid'])
            ledger.require_members(list(live))
            member_probes.append(dict(sequence=before['sequence'], phase='BEFORE_CONTINUE',
                member_ids=list(live), source='SYNTHETIC_LEDGER_LIFECYCLE_PROJECTION'))
            ledger.observe_after_continue(after)
            if before['code'] == 5:
                live.remove(before['pid'])
            ledger.require_members(list(live))
        ledger.require_complete(); receipt = ledger.receipt()
    except Exception as error:
        publish('replay_failure_v1.json', dict(status='FAIL', first_error_type=type(error).__name__,
            first_error=str(error)[:2048], partial_role_receipt=ledger.receipt(),
            original_import_status=actual['status'], new_native_entries=0, framework_imports=0,
            attempt_consumed=True, automatic_retries=0,
            protocol_binding=binding(OUT/'protocol_v1.json')))
        raise
    require(live == [] and actual['status'] == 'FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC', 'Original import FAIL remains')
    pairs = [dict(pid=r['pid'], birth=r['native_create_time_100ns'], exit_code=r['exit_code'])
        for r in native['process_exits']]
    require(sorted(r['exit_code'] for r in pairs) == [0,0,2], 'Original root exit2 and child exit0')
    recheck(p['sources']); recheck(p['protected_snapshots'])
    value = dict(status='PASS_SAVED_EVENT_ROLE_REPLAY_ONLY', schema='e207_saved_role_replay_v1',
        protocol_binding=binding(OUT/'protocol_v1.json'), source_snapshots=p['sources'],
        source_peer_binding=peer, control_binding=binding(OUT/'control_receipt_v1.json'),
        original_e206_final_binding=OLD_FINAL, original_status=actual['status'],
        saved_precontinue_binding=p['saved_precontinue_binding'],
        saved_final_events_binding=p['saved_final_events_binding'], events=209,
        profile=profile, role_receipt=receipt, process_pairs=pairs,
        lifecycle_projection_probes=member_probes,
        actual_member_sets=actual['sampled_job_member_sets'],
        member_sets_joined_to_event_times=False, image_path_verified=True,
        image_bytes_authenticated=False, original_import_failure_preserved=True,
        new_native_entries=0, framework_imports=0, explicit_model_calls=0, optimizer_updates=0,
        actual_authority=False, research_admission=False, scientific_completion=False,
        canonical_integration=False, model_initialization_succeeded=False,
        quality='NOT_EVALUATED', training_admission='NO_GO', automatic_retries=0)
    return dict(status=value['status'], replay_binding=publish('saved_replay_v1.json', value))


def facts():
    p = checked(); source_peer(p)
    controls = read(OUT/'control_receipt_v1.json'); replay = read(OUT/'saved_replay_v1.json')
    peer = read(OUT/'saved_replay_peer_review_v1.json')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['reviewer_role'] == 'INDEPENDENT_NON_AUTHOR'
        and peer['replay_binding'] == binding(OUT/'saved_replay_v1.json'), 'Independent saved replay peer')
    require(controls['status'] == 'PASS' and controls['passed_methods'] == 8
        and replay['status'] == 'PASS_SAVED_EVENT_ROLE_REPLAY_ONLY' and replay['events'] == 209,
        'Current controls and saved replay facts')
    require(all(replay[k] is False for k in ('actual_authority','research_admission',
        'scientific_completion','canonical_integration','image_bytes_authenticated',
        'model_initialization_succeeded','member_sets_joined_to_event_times')), 'Metadata-only evidence scope')
    return dict(status='PASS_ROOT_SAVED_FACTS_ONLY', facts_binding=publish('root_facts_review_v1.json',
        dict(status='PASS', blocking_findings=[], reviewer_role='ROOT_AUTHOR_FACTS_REVIEW',
            protocol_binding=binding(OUT/'protocol_v1.json'),
            control_binding=binding(OUT/'control_receipt_v1.json'),
            replay_binding=binding(OUT/'saved_replay_v1.json'),
            replay_peer_binding=binding(OUT/'saved_replay_peer_review_v1.json'),
            sources=p['sources'], protected_snapshots=p['protected_snapshots'],
            controls=8, saved_events=209, original_import_status='FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC',
            native_entries=0, framework_imports=0, model_calls=0, optimizer_updates=0,
            scientific_completion=False, canonical_integration=False,
            quality='NOT_EVALUATED', training_admission='NO_GO')))


def final_archive():
    p = checked(); source_peer(p)
    fact = read(OUT/'root_facts_review_v1.json'); peer = read(OUT/'doc_peer_review_v1.json')
    docs = [capture(ROOT/name) for name in DOCS]
    require(fact['status'] == 'PASS' and peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['documentation_snapshots'] == docs, 'Reviewed final facts and eight documents')
    wb = read(OUT/'workbench_facts_review_v1.json')
    require(wb['status'] == 'PASS' and wb['manuscript_flags'] == 0 and wb['broken_links'] == 0,
        'Workbench facts reviewed')
    artifacts = [capture(path) for path in sorted(OUT.rglob('*')) if path.is_file()]
    value = dict(status='PASS_CPU_NATIVE_ROLE_LEDGER_AND_SAVED_REPLAY_ARCHIVED',
        experiment='E-207', decision='D-160', record='R-2026-10-12-049',
        protocol_binding=binding(OUT/'protocol_v1.json'), source_snapshots=p['sources'],
        protected_snapshots=p['protected_snapshots'], formal_body=p['formal_body'],
        artifact_snapshots=artifacts, artifact_files_before_this_final=len(artifacts),
        documentation_snapshots=docs, doc_peer_binding=binding(OUT/'doc_peer_review_v1.json'),
        replay_peer_binding=binding(OUT/'saved_replay_peer_review_v1.json'),
        root_facts_binding=binding(OUT/'root_facts_review_v1.json'),
        control_methods=8, saved_event_pairs=209, saved_process_pairs=3,
        original_import_status='FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC', original_failure_preserved=True,
        new_native_entries=0, framework_imports=0, explicit_model_calls=0, optimizer_updates=0,
        actual_authority=False, research_admission=False, scientific_completion=False,
        canonical_integration=False, model_initialization_succeeded=False,
        image_bytes_authenticated=False, quality='NOT_EVALUATED', training_admission='NO_GO',
        automatic_retries=0, open_tasks=wb['open_tasks'], done_tasks=wb['done_tasks'],
        markdown_files=wb['markdown_files'], manuscript_flags=0, broken_links=0,
        strict_check_returncode=wb['strict_check_returncode'],
        all_6909_historical_files_rehashed=False,
        next_step='Migrate canonical runtime to original-Job debug CREATE gate; then original 240s/4GiB/0-field init.')
    return dict(status=value['status'], final_binding=publish('final_receipt_v1.json', value))


def main():
    commands = {'--describe': describe, '--prepare': prepare, '--controls': controls,
        '--replay': replay, '--facts': facts, '--final': final_archive}
    args = sys.argv[1:]
    require(args == [] or len(args) == 1 and args[0] in commands, 'One fixed metadata action')
    value = commands[args[0] if args else '--describe']()
    print(canonical(value))
    return 0 if not value['status'].startswith('FAIL') else 1


if __name__ == '__main__':
    if not sys.argv[1:] or sys.argv[1:] == ['--describe']:
        print(canonical(describe()))
    else:
        sys.path.insert(0, str(ROOT))
        try:
            raise SystemExit(main())
        except Exception as error:
            print(canonical(dict(status='FAIL', first_error_type=type(error).__name__,
                first_error=str(error), automatic_retries=0)))
            raise SystemExit(1)
