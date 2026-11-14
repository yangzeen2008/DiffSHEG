"""Independent seven-case fixture repair; the frozen failed fifty remain failed."""
from pathlib import Path
import ast
import hashlib
import io
import json
import os
import re
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import probe_development_sampling_native_executor_integration_v1 as subject
from assets import development_sampling_native_execution_bridge_v1 as custody

CPU_IO_START = time.perf_counter()

OUT = ROOT / 'logs/e228_native_executor_fixture_repair_cpu_20261012'
SOURCE = 'tests/regression/development_sampling_native_executor_fixture_repair_v1_checks.py'
DRIVER = 'assets/probe_development_sampling_native_executor_fixture_repair_v1.py'
MODULE = SOURCE[:-3].replace('/', '.')
CLASS = 'NativeExecutorFixtureRepairChecks'
ARTIFACTS = ('protocol_v1.json', 'preservation_baseline_v1.json', 'source_peer_review_v1.json',
    'controls_consumed_v1.json', 'controls_stderr_v1.txt', 'controls_stdout_v1.json',
    'control_receipt_v1.json', 'actual_outcome_v1.json', 'actual_independent_review_v1.json',
    'final_receipt_v1.json')
ORIGINAL_ARTIFACTS = ('integration_plan_v1.json', 'material_declaration_v1.json',
    'prelaunch_inputs_v1.json', 'preservation_baseline_v1.json', 'protocol_v1.json',
    'source_peer_review_v1.json', 'actual_outcome_v1.json', 'reconcile_consumed_v1.json',
    'controls_consumed_v1.json', 'controls_stderr_v1.txt', 'controls_stdout_v1.txt',
    'control_receipt_v1.json', 'producer_io_consumed_v1.json', 'producer_io_stderr_v1.txt',
    'producer_io_stdout_v1.txt', 'producer_io_receipt_v1.json', 'executor_components_consumed_v1.json',
    'executor_components_stderr_v1.txt', 'executor_components_stdout_v1.json',
    'executor_components_receipt_v1.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def policy():
    value = subject.policy()
    value['execution_scope'] = 'SEVEN_FIXTURE_REPAIR_CPU_DIAGNOSTICS_ONLY'
    value.update(original_failed_fifty_promoted=False, stage_protocol_produced=False,
        original_failed_tests_rewritten=False, original_test_methods_imported=False,
        repair_diagnostics_are_full_fifty_admission=False)
    return value


def binding(path):
    return subject.binding(path)


def io_check():
    require(time.perf_counter() - CPU_IO_START < 180, 'Bounded CPU evidence reads; no native deadline renewal')


def bound_json(bound):
    raw, unused = custody.read_bound(bound, check=io_check)
    return custody.strict_json(raw)


def load(name):
    return bound_json(binding(OUT / name))


def publish(name, value):
    require(name in ARTIFACTS, 'Closed repair artifact name')
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    from assets import development_sampling_export_size_v2 as export
    require(len(raw) <= 4 << 20 and export.export_bytes(OUT) + len(raw) + (1 << 20) <= 32 << 20,
        'Original export cap and final reserve')
    with (OUT / name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive repair artifact')
        stream.flush()
        os.fsync(stream.fileno())
    return binding(OUT / name)


def cases():
    tree = ast.parse((ROOT / SOURCE).read_bytes(), filename=SOURCE)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    selected = [n for n in classes if n.name == CLASS]
    require(len(selected) == 1 and len(selected[0].bases) == 1
        and isinstance(selected[0].bases[0], ast.Attribute)
        and isinstance(selected[0].bases[0].value, ast.Name)
        and selected[0].bases[0].value.id == 'unittest'
        and selected[0].bases[0].attr == 'TestCase', 'One direct fresh repair TestCase')
    require(not any(isinstance(n, ast.ImportFrom) and (n.module or '').startswith('tests.')
        for n in ast.walk(tree)), 'No historical test import')
    names = sorted(n.name for n in selected[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names) == len(set(names)) == 7, 'Exactly seven fresh repaired methods')
    return [n + ' (' + MODULE + '.' + CLASS + ')' for n in names]


def original_failure():
    p = subject.check_sources()
    custody.same(binding(subject.OUT / 'preservation_baseline_v1.json'),
        p['preservation_baseline_binding'], 'Original baseline raw pointer')
    a = subject.load('actual_outcome_v1.json')
    c = subject.load('control_receipt_v1.json')
    require(a['status'] == 'FAIL_CURRENT_NATIVE_EXECUTOR_INTEGRATION_CPU_CONTROLS'
        and c['status'] == 'FAIL' and (c['tests'], c['failures'], c['errors'], c['skipped']) == (50, 1, 6, 0)
        and len(c['case_facts']) == 43, 'Original failure is retained without promotion')
    require(sorted(n.split(' ', 1)[0] for n in cases()) ==
        sorted(n['case'].split(' ', 1)[0] for n in a['failed_named_cases']), 'Only the seven failed targets')
    require(subject.path_absent(subject.NATIVE_CANDIDATE)
        and subject.path_absent(subject.OUT / 'stage_protocol_consumed_v1.json')
        and subject.path_absent(subject.OUT / 'staged_native_protocol_v1.json'), 'No staged/native result after failure')
    return p, a, c


def prepare():
    require(subject.path_absent(OUT), 'Fresh separate repair namespace')
    p, a, c = original_failure()
    baseline = bound_json(p['preservation_baseline_binding'])
    require(set(baseline) == {'protected_snapshots', 'protected_files', 'mutable_workbench_before', 'formal_thesis_body'}
        and len(baseline['protected_snapshots']) == 897, 'Original baseline declaration shape')
    custody.same([r['binding'] for r in baseline['protected_snapshots']], baseline['protected_files'], 'Original baseline row binding joins')
    protected = {r['binding']['path']: r for r in baseline['protected_snapshots']}
    require(len(protected) == 897, 'Unique original preservation paths')
    for row in p['frozen_probe_sources']:
        if row['binding']['path'] in protected:
            custody.same(row, protected[row['binding']['path']], 'Overlapping original source preservation row')
        protected[row['binding']['path']] = row
    for name in ORIGINAL_ARTIFACTS:
        row = subject.snapshot(subject.OUT / name)
        if row['binding']['path'] in protected:
            custody.same(row, protected[row['binding']['path']], 'Overlapping original artifact preservation row')
        protected[row['binding']['path']] = row
    rows = [protected[n] for n in sorted(protected)]
    require(len(rows) == 937, '897 historical plus twenty new subject sources and twenty saved failure artifacts')
    subject.basis().recheck_snapshots(rows)
    selected = p['frozen_probe_sources'] + [subject.snapshot(ROOT / n) for n in (SOURCE, DRIVER)]
    require(len(selected) == 79 and len({r['binding']['path'] for r in selected}) == 79
        and all(r['binding']['bytes'] <= 1 << 20 for r in selected)
        and sum(r['binding']['bytes'] for r in selected) <= 16 << 20, 'Unchanged selected source caps')
    subject.assert_pure()
    OUT.mkdir()
    preserved = publish('preservation_baseline_v1.json', dict(protected_snapshots=rows,
        formal_thesis_body=baseline['formal_thesis_body']))
    value = dict(schema='e228_native_executor_fixture_repair_cpu_v1', source_snapshot=selected,
        preservation_baseline_binding=preserved, original_protocol_binding=binding(subject.OUT / 'protocol_v1.json'),
        original_actual_outcome_binding=binding(subject.OUT / 'actual_outcome_v1.json'),
        original_failed_control_binding=binding(subject.OUT / 'control_receipt_v1.json'),
        original_fifty_source_binding=binding(ROOT / (subject.TEST_MODULE.replace('.', '/') + '.py')),
        case_catalog=cases(), repair_source_binding=binding(ROOT / SOURCE), repair_driver_binding=binding(ROOT / DRIVER),
        original_counts=dict(tests=79, successful=72, failures=1, errors=6), tests=7, attempts_allowed=1,
        source_count_cap=128, source_input_byte_cap=16 << 20, source_file_byte_cap=1 << 20,
        raw_export_byte_cap=32 << 20, final_reserve_bytes=1 << 20, **policy())
    publish('protocol_v1.json', value)
    return dict(status='FROZEN_SEVEN_FIXTURE_REPAIR_CPU', selected_sources=79, protected_files=937, tests=7)


def check():
    p = load('protocol_v1.json')
    subject.basis().recheck_snapshots(p['source_snapshot'])
    require(binding(OUT / 'preservation_baseline_v1.json') == p['preservation_baseline_binding'], 'Repair baseline raw')
    b = load('preservation_baseline_v1.json')
    subject.basis().recheck_snapshots(b['protected_snapshots'])
    require(binding(ROOT / 'article/thesis_draft.md') == b['formal_thesis_body'], 'Formal body unchanged')
    original_failure()
    require(p['case_catalog'] == cases(), 'Source-derived repaired catalogue')
    subject.assert_pure()
    return p


def controls():
    p = check()
    peer = load('source_peer_review_v1.json')
    proto = binding(OUT / 'protocol_v1.json')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == proto and peer['source_snapshot'] == p['source_snapshot'], 'Independent repair source review')
    marker = publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0, protocol_binding=proto))
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(MODULE))
    raw = log.getvalue().encode('utf8')
    with (OUT / 'controls_stderr_v1.txt').open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete raw repair log')
        stream.flush()
        os.fsync(stream.fileno())
    headers = [line for line in log.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    facts = getattr(sys.modules.get(MODULE), 'CASE_FACTS', {})
    exact = sorted(headers) == sorted(n + ' ... ok' for n in p['case_catalog'])
    match = type(facts) is dict and set(facts) == {n.split(' ', 1)[0] for n in p['case_catalog']}
    require(subject.TEST_MODULE not in sys.modules, 'No original test module invoked')
    status = 'PASS' if result.wasSuccessful() and result.testsRun == 7 and not result.skipped and exact and match else 'FAIL'
    stdout = dict(status=status, tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        skipped=len(result.skipped), control_attempts=1)
    stdout_binding = publish('controls_stdout_v1.json', stdout)
    value = dict(**stdout, protocol_binding=proto, raw_log_binding=binding(OUT / 'controls_stderr_v1.txt'),
        raw_stdout_binding=stdout_binding, control_marker_binding=marker,
        source_peer_binding=binding(OUT / 'source_peer_review_v1.json'), case_facts=facts,
        exact_named_headers=exact, case_facts_match_named_methods=match, **policy())
    check()
    receipt = publish('control_receipt_v1.json', value)
    publish('actual_outcome_v1.json', dict(status='PASS_SEVEN_FIXTURE_REPAIR_DIAGNOSTICS_ONLY' if status == 'PASS' else
        'FAIL_SEVEN_FIXTURE_REPAIR_DIAGNOSTICS_ONLY', protocol_binding=proto, control_receipt_binding=receipt,
        original_failed_control_binding=p['original_failed_control_binding'], tests=result.testsRun,
        original_fifty_saved_status='FAIL', original_fifty_complete_admission_verified=False,
        repaired_targeted_frontiers_verified=status == 'PASS', **policy()))
    return dict(status=status, repaired_cases=result.testsRun, original_fifty_saved_status='FAIL', staged=False, native_calls=0)


def verify_controls(p):
    value = load('control_receipt_v1.json')
    proto = binding(OUT / 'protocol_v1.json')
    require(value['status'] == 'PASS' and value['exact_named_headers'] is True
        and value['case_facts_match_named_methods'] is True, 'Saved repaired targets passed')
    require(all(type(value[key]) is int and value[key] == expected for key, expected in
        (('tests', 7), ('failures', 0), ('errors', 0), ('skipped', 0), ('control_attempts', 1))), 'Typed seven repaired counts')
    require(value['protocol_binding'] == proto and set(value['case_facts']) ==
        {name.split(' ', 1)[0] for name in p['case_catalog']}, 'Current repaired raw catalogue')
    for key, name in (('raw_log_binding', 'controls_stderr_v1.txt'),
        ('raw_stdout_binding', 'controls_stdout_v1.json'), ('control_marker_binding', 'controls_consumed_v1.json'),
        ('source_peer_binding', 'source_peer_review_v1.json')):
        require(value[key] == binding(OUT / name), 'Current saved repair pointer ' + key)
    custody.same(bound_json(value['control_marker_binding']),
        dict(attempt=1, automatic_retries=0, protocol_binding=proto), 'One typed saved repair attempt')
    custody.same(bound_json(value['raw_stdout_binding']), {key: value[key] for key in
        ('status', 'tests', 'failures', 'errors', 'skipped', 'control_attempts')}, 'Typed separate repair stdout')
    raw, unused = custody.read_bound(value['raw_log_binding'], check=io_check)
    lines = raw.decode('utf8').splitlines()
    require(sorted(line for line in lines if line.startswith('test_') and ' ... ' in line) ==
        sorted(name + ' ... ok' for name in p['case_catalog']), 'Every repaired named raw result')
    terminal = [line for line in lines if line.strip()]
    ran = [line for line in lines if line.startswith('Ran ')]
    require(len(ran) == 1 and re.fullmatch(r'Ran 7 tests in [0-9]+(?:\.[0-9]+)?s', ran[0]) is not None
        and terminal[-1] == 'OK' and sum(line.strip() == 'OK' for line in lines) == 1
        and not any('FAIL' in line or 'ERROR' in line for line in lines), 'One complete repair terminal')
    for key, expected in policy().items():
        require(type(value[key]) is type(expected) and value[key] == expected, 'No promotion repair policy ' + key)
    for fact in value['case_facts'].values():
        require(fact['actual_authority'] is False and fact['can_launch'] is False
            and all(type(fact[key]) is int and fact[key] == 0 for key in ('native_calls', 'model_calls', 'gpu_calls')),
            'Every repaired case remains CPU only')
    return value


def archive():
    p = check()
    c = verify_controls(p)
    a = load('actual_outcome_v1.json')
    peer = load('actual_independent_review_v1.json')
    require(a['status'] == 'PASS_SEVEN_FIXTURE_REPAIR_DIAGNOSTICS_ONLY' and a['original_fifty_saved_status'] == 'FAIL'
        and peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == binding(OUT / 'protocol_v1.json')
        and peer['actual_outcome_binding'] == binding(OUT / 'actual_outcome_v1.json'), 'Saved repair facts reviewed without promotion')
    custody.same(a['protocol_binding'], c['protocol_binding'], 'Actual current repair protocol')
    custody.same(a['control_receipt_binding'], binding(OUT / 'control_receipt_v1.json'), 'Actual saved repair controls')
    custody.same(a['original_failed_control_binding'], p['original_failed_control_binding'], 'Actual original failure pointer')
    require(type(a['tests']) is int and a['tests'] == 7 and a['repaired_targeted_frontiers_verified'] is True
        and a['original_fifty_complete_admission_verified'] is False, 'Actual seven diagnostics without full-fifty promotion')
    for key, expected in policy().items():
        custody.same(a[key], expected, 'Actual no-promotion policy ' + key)
    require({x.name for x in OUT.iterdir()} == set(ARTIFACTS) - {'final_receipt_v1.json'}
        and all(x.is_file() for x in OUT.iterdir()), 'Closed nine repair artifacts before final')
    return publish('final_receipt_v1.json', dict(status='COMPLETE_SEVEN_FIXTURE_REPAIR_CPU_ARCHIVE', archive_complete=True,
        protocol_binding=binding(OUT / 'protocol_v1.json'), actual_outcome_binding=binding(OUT / 'actual_outcome_v1.json'),
        artifact_bindings=[binding(x) for x in sorted(OUT.iterdir())], source_snapshot=p['source_snapshot'],
        protected_history_after=dict(files=937, raw_sha256_unchanged=True, identity_five_fields_unchanged=True), **policy()))


def main():
    actions = {'--prepare': prepare, '--controls': controls, '--archive': archive}
    args = sys.argv[1:]
    if len(args) != 1 or args[0] not in actions:
        return 2
    value = actions[args[0]]()
    print(json.dumps(value, sort_keys=True))
    return 1 if value.get('status', '').startswith('FAIL') else 0


if __name__ == '__main__':
    raise SystemExit(main())
