"""Held-file CPU reconciliation of E229; never invoke the frozen reopen parser."""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import probe_development_sampling_native_executor_integration_v2 as d
from assets import development_sampling_native_execution_bridge_v1 as custody
from assets import development_sampling_native_protocol_producer_v3 as producer

SOURCE = 'assets/reconcile_development_sampling_native_executor_admission_v1.py'
START = time.perf_counter()


def check():
    d.require(time.perf_counter() - START < 180, 'Bounded CPU reconciliation, no native deadline renewal')


def raw(bound):
    data, identity = custody.read_bound(bound, check=check)
    return data


def saved(name):
    bound = d.binding(d.OUT / name)
    return custody.strict_json(raw(bound)), bound


def suite(p, name, marker, log, stdout, catalog, n):
    value, bound = saved(name)
    proto = d.binding(d.OUT / 'protocol_v1.json')
    custody.same(value['protocol_binding'], proto, 'Current CPU protocol')
    for key, expected in (('tests', n), ('failures', 0), ('errors', 0), ('skipped', 0), ('control_attempts', 1)):
        custody.same(value[key], expected, 'Typed current suite counts')
    d.require(value['status'] == 'PASS' and value['exact_named_headers'] is True
        and value['case_facts_match_named_methods'] is True, 'Complete current suite')
    for key, path in (('control_marker_binding', marker), ('raw_log_binding', log),
        ('raw_stdout_binding', stdout), ('source_review_binding', 'source_peer_review_v1.json')):
        custody.same(value[key], d.binding(d.OUT / path), 'Fixed actual suite evidence')
    custody.same(custody.strict_json(raw(value['control_marker_binding'])),
        dict(attempt=1, automatic_retries=0, protocol_binding=proto), 'Single typed current attempt')
    lines = raw(value['raw_log_binding']).decode('utf8').splitlines()
    headers = [line for line in lines if line.startswith('test_') and ' ... ' in line]
    custody.same(sorted(headers), sorted(case + ' ... ok' for case in catalog), 'All source-derived named cases')
    ran = [line for line in lines if line.startswith('Ran ')]
    terminal = [line for line in lines if line.strip()]
    d.require(len(ran) == 1 and re.fullmatch(r'Ran ' + str(n) + r' tests in [0-9]+(?:\.[0-9]+)?s', ran[0])
        and terminal[-1] == 'OK' and sum(line.strip() == 'OK' for line in lines) == 1
        and not any('FAIL' in line or 'ERROR' in line for line in lines), 'Single complete held-raw terminal')
    counts = ('status', 'tests', 'failures', 'errors', 'skipped', 'control_attempts')
    actual_stdout = custody.strict_json(raw(value['raw_stdout_binding']))
    if n == 50:
        expected_stdout = {key: value[key] for key in counts}
        expected_stdout.update(native_jobs=0, model_calls=0, optimizer_updates=0, arrays_decoded=False)
        custody.same(actual_stdout, expected_stdout, 'Exact held current fifty stdout')
        custody.same(value['fresh_tests'], 50, 'Current fifty are fresh')
        custody.same(value['retained_tests'], 0, 'Old evidence does not become current')
        plan, unused = saved('integration_plan_v1.json')
        custody.same(value['current_contract_sha256'], plan['current_contract_sha256'], 'Current contract SHA')
        custody.same(value['sources'], plan['current_native_contract']['sources'], 'Current native source graph')
    else:
        custody.same(actual_stdout, {key: value[key] for key in counts}, 'Exact held current stdout')
    expected_methods = {case.split(' ', 1)[0] for case in catalog}
    d.require(set(value['case_facts']) == expected_methods and len(expected_methods) == n, 'Complete typed case facts')
    for fact in value['case_facts'].values():
        custody.same(fact['actual_authority'], False, 'No case authority')
        custody.same(fact['can_launch'], False, 'No case launch')
        custody.same(fact['synthetic_only'], True, 'Explicit synthetic case')
        for key in ('native_calls', 'model_calls'):
            custody.same(fact[key], 0, 'No actual case resource calls')
        custody.same(fact.get('gpu_calls', fact.get('gpu_queries')), 0, 'No actual GPU calls')
    for key, expected in d.policy().items():
        custody.same(value[key], expected, 'Typed current CPU policy')
    return value, bound


def main():
    d.require(sys.argv[1:] == [], 'Only explicit once administrative reconciliation')
    assembler_snapshot = d.snapshot(ROOT / SOURCE)
    d.require(assembler_snapshot['binding']['bytes'] <= 1 << 20, 'Administrative source cap')
    d.require(d.path_absent(d.OUT / 'reconcile_consumed_v1.json')
        and d.path_absent(d.OUT / 'actual_outcome_v1.json'), 'Single reconciliation attempt')
    p = d.reviewed()
    d.require(len(p['frozen_probe_sources']) + 1 <= 128
        and sum(row['binding']['bytes'] for row in p['frozen_probe_sources'])
        + assembler_snapshot['binding']['bytes'] <= 16 << 20, 'Combined current and administrative source caps')
    before = d.check_history()
    original_paths = [x.name for x in d.PRIOR.iterdir()]
    repair_paths = [x.name for x in d.REPAIR_PRIOR.iterdir()]
    plans, plan_binding = saved('integration_plan_v1.json')
    c, cb = suite(p, 'control_receipt_v1.json', 'controls_consumed_v1.json',
        'controls_stderr_v1.txt', 'controls_stdout_v1.txt', p['control_cases'], 50)
    io, ib = suite(p, 'producer_io_receipt_v1.json', 'producer_io_consumed_v1.json',
        'producer_io_stderr_v1.txt', 'producer_io_stdout_v1.txt', p['producer_IO_cases'], 12)
    components, eb = suite(p, 'executor_components_receipt_v1.json', 'executor_components_consumed_v1.json',
        'executor_components_stderr_v1.txt', 'executor_components_stdout_v1.json', p['executor_component_cases'], 17)
    d.assert_pure()
    marker = d.consume('reconcile_consumed_v1.json')
    stage = producer.stage_protocol()
    d.require(stage['status'] == 'PREPARED_CURRENT_NATIVE_PROTOCOL_STAGED' and stage['can_launch'] is False,
        'Real current CPU protocol staging, no native authority')
    results = stage['reader_results']
    d.require(set(results) == {'bootstrap_load', 'worker_registration', 'outer_sources', 'outer_run'}, 'All four actual metadata readers')
    d.require(all(result['status'] == 'CURRENT_READER_METADATA_VALID_STAGED'
        and result['current_controls_verified'] is True and result['can_launch'] is False
        and result['resource_ready'] is False for result in results.values()), 'Four current CPU proofs without physical scope')
    d.check_sources()
    after = d.check_history()
    custody.same(before, after, 'Protected history bracket')
    custody.same(sorted(original_paths), sorted(x.name for x in d.PRIOR.iterdir()), 'Old failure namespace closed')
    custody.same(sorted(repair_paths), sorted(x.name for x in d.REPAIR_PRIOR.iterdir()), 'Old repair namespace closed')
    d.require(d.path_absent(d.NATIVE_CANDIDATE), 'No native namespace created')
    custody.same(d.snapshot(ROOT / SOURCE), assembler_snapshot, 'Assembler source and identity bracket')
    value = dict(status='PASS_COMPLETE_NATIVE_EXECUTOR_ADMISSION_CPU_ONLY',
        protocol_binding=d.binding(d.OUT / 'protocol_v1.json'), control_receipt_binding=cb,
        control_log_binding=c['raw_log_binding'], control_stdout_binding=c['raw_stdout_binding'],
        producer_IO_receipt_binding=ib, producer_IO_cases=io['case_facts'], producer_IO_tests=12,
        executor_component_receipt_binding=eb, executor_component_cases=components['case_facts'], executor_component_tests=17,
        staged_native_protocol_binding=stage['protocol_binding'], stage_consumed_binding=d.binding(d.OUT / 'stage_protocol_consumed_v1.json'),
        reconcile_marker_binding=marker, tests=50, fresh_tests=50, retained_tests=0, total_fresh_CPU_cases=79,
        case_facts=c['case_facts'], case_facts_are_saved_CPU_test_facts=True, current_native_protocol_plan=plans,
        current_reader_results=results, current_reader_source_wiring_checked=True,
        prelaunch_inputs_binding=p['prelaunch_inputs_binding'], material_declaration_binding=p['material_declaration_binding'],
        native_reserved_namespace_absent=True, history_before=before, history_after=after,
        administrative_reconcile_source_binding=assembler_snapshot['binding'],
        administrative_reconcile_source_snapshot=assembler_snapshot, frozen_reconcile_method_executed=False,
        all_three_suite_raw_parsing_uses_held_bound_bytes=True, parsed_IO_bytes_are_the_verified_bytes=True,
        old_repair_seven_counted_as_current=False, **d.policy())
    outcome = d.publish('actual_outcome_v1.json', value)
    print(json.dumps(dict(status=value['status'], actual_outcome_binding=outcome,
        suites=[50, 12, 17], fresh_tests=79, current_readers=4, native_calls=0), sort_keys=True))


def archive():
    p = d.check_sources()
    h = d.check_history()
    a, actual = saved('actual_outcome_v1.json')
    review, unused = saved('actual_independent_review_v1.json')
    docs, unused = saved('outcome_documentation_review_v1.json')
    wb, wb_binding = saved('workbench_check_v1.json')
    proto = d.binding(d.OUT / 'protocol_v1.json')
    d.require(a['status'] == 'PASS_COMPLETE_NATIVE_EXECUTOR_ADMISSION_CPU_ONLY'
        and a['total_fresh_CPU_cases'] == 79 and a['frozen_reconcile_method_executed'] is False,
        'Actual held-byte administrative assembly')
    custody.same(d.snapshot(ROOT / SOURCE), a['administrative_reconcile_source_snapshot'], 'Preserved assembler source')
    for peer in (review, docs):
        d.require(peer['status'] == 'PASS' and peer['blocking_findings'] == [], 'Independent final reviews')
        custody.same(peer['protocol_binding'], proto, 'Final review protocol')
        custody.same(peer['actual_outcome_binding'], actual, 'Final review actual')
    custody.same(docs['workbench_check_binding'], wb_binding, 'Documentation facts')
    custody.same(docs['driver_binding'], d.binding(ROOT / 'assets/probe_development_sampling_native_executor_integration_v2.py'), 'Frozen CPU driver')
    d.require(len(wb['documentation_bindings']) == 8 and sorted(b['path'] for b in wb['documentation_bindings'])
        == sorted(d.basis().DOCS + [d.RECORD]), 'Exactly eight current documents')
    for b in wb['documentation_bindings']:
        custody.same(d.binding(d.resolve(b['path'])), b, 'Current document raw')
    d.require({x.name for x in d.OUT.iterdir()} == set(d.ARTIFACT_NAMES) - {'final_receipt_v1.json', 'prelaunch_failure_v1.json'}
        and all(x.is_file() for x in d.OUT.iterdir()), 'Closed thirty-one success artifacts before final')
    bound = d.publish('final_receipt_v1.json', dict(status='COMPLETE_NATIVE_EXECUTOR_ADMISSION_CPU_ARCHIVE',
        archive_complete=True, actual_status=a['status'], actual_outcome_binding=actual, protocol_binding=proto,
        source_snapshot=p['frozen_probe_sources'], historical_project_sources=p['historical_project_source_snapshots'],
        additional_administrative_source_snapshot=a['administrative_reconcile_source_snapshot'],
        frozen_reconcile_method_executed=False, frozen_archive_method_executed=False,
        artifact_bindings=[d.binding(x) for x in sorted(d.OUT.iterdir())], documentation_bindings=wb['documentation_bindings'],
        protected_history_after=h, formal_thesis_body=d.load('preservation_baseline_v1.json')['formal_thesis_body'], **d.policy()))
    print(json.dumps(dict(status='COMPLETE_NATIVE_EXECUTOR_ADMISSION_CPU_ARCHIVE', final_binding=bound), sort_keys=True))


if __name__ == '__main__':
    if sys.argv[1:] == ['--archive']:
        archive()
    else:
        main()
