"""E219 one-shot synthetic source-bound full-guard and cleanup protocol.

Original selected guard functions run with synthetic dependencies only. No pool,
threads, native/model/GPU capability, or automatic production adoption.
"""
from pathlib import Path
import ast
import hashlib
import io
import json
import os
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e219_full_guard_protocol_20261012'
PRIOR = ROOT/'logs/e218_serial_export_pair_20261012'
RECORD = 'paper-workbench/records/2026-10-12-full-guard-protocol.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-serial-export-pair.md'
NEW = ['assets/development_sampling_cleanup_ledger_shield_v1.py',
       'assets/development_sampling_full_guard_protocol_v1.py',
       'tests/regression/development_sampling_full_guard_protocol_v1_checks.py',
       'assets/probe_development_sampling_full_guard_protocol_v1.py']
TEST_MODULE = 'tests.regression.development_sampling_full_guard_protocol_v1_checks'
SOURCE_NAMES = ('assets/development_sampling_native_model_init_bootstrap_v10.py',
    'assets/development_sampling_native_model_init_parent_v10.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
    'assets/development_sampling_actual_model_monitor_v10.py',
    'assets/development_sampling_model_init_admission_v10.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_process_observer_v1.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_native_reference_support_v2.py',
    'assets/probe_development_sampling_native_model_init_v10.py',
    'assets/development_sampling_cleanup_ledger_shield_v1.py')
CASE_NAMES = ('success_no_wait','success_two_wait','typed_stop_budget_veto',
    'inclusive_deadline_veto','identity_or_birth_veto','query_or_resource_veto',
    'parent_unshielded_ledger_failure','parent_shielded_ledger_failure')

ARTIFACT_NAMES = ('actual_independent_review_v1.json', 'component_source_review_v1.json',
    'control_receipt_v1.json', 'controls_consumed_v1.json', 'controls_stderr_v1.txt',
    'cpu_protocol_receipt_v1.json', 'replay_consumed_v1.json', 'outcome_documentation_review_v1.json',
    'preservation_baseline_v1.json', 'source_call_closure_v1.json', 'timing_protocol_plan_v1.json', 'protocol_v1.json', 'root_reconcile_workbench_v1.py',
    'saved_guard_protocol_summary_v1.json', 'source_peer_review_v1.json', 'workbench_check_v1.json',
    'workbench_reconcile_consumed_v1.json', 'workbench_status_v1.json', 'workbench_strict_v1.json',
    'workbench_update_v1.json', 'final_receipt_v1.json')


def require(ok, message):
    if not ok: raise ValueError(message)


def previous():
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_serial_export_pair_v1 as d
    return d


def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def basis(): return previous().previous().previous().previous()
def reader(): return basis().helpers()[1]
def load(name): return reader().read_json(OUT/name, max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False, production_wired=False, real_native_guard_measured=False,
        native_worker_launches=0, explicit_native_resource_api_calls=0, gpu_queries=0, model_calls=0,
        torch_imported=False, checkpoint_read=False, arrays_decoded=False, optimizer_updates=0,
        sealed_outputs_read=False, scientific_completion=False, full_gradient_scientific_completions='0/2',
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        automatic_retries=0, budget_extension=False, default_execution_changed=False,
        candidate_adoption_automatic=False, pool_instances_created=0, new_threads_created=0,
        real_native_interval_timings_measured=False,physical_resource_release_evaluated=False,
        synthetic_dependencies_only=True,cleanup_shield_wired=False)


def publish(name, value):
    from assets import development_sampling_export_size_v2 as export
    require(type(name) is str and name in ARTIFACT_NAMES, 'Closed E219 artifact name')
    raw=(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    require(len(raw)<=4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20)<=32 << 20,
        'Bounded CPU evidence and final reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw), 'Complete exclusive evidence');stream.flush();os.fsync(stream.fileno())
    return binding(OUT/name)


def assert_pure():
    require(not any(n=='torch' or n.startswith('torch.') or n=='numpy' or n.startswith('numpy.') or
        n=='psutil' or n.startswith('psutil.') or n in (
        'assets.development_sampling_identity_threaded_v1', 'assets.development_sampling_identity_threaded_v2')
        for n in sys.modules), 'No framework, process library, or threaded identity imported')


def check_history():
    p=load('protocol_v1.json')
    require(binding(OUT/'preservation_baseline_v1.json')==p['preservation_baseline_binding'], 'Protocol-bound baseline')
    b=load('preservation_baseline_v1.json');basis().recheck_snapshots(b['protected_snapshots'])
    require(binding(ROOT/'article/thesis_draft.md')==b['formal_thesis_body'], 'Original formal manuscript unchanged')
    return dict(files=len(b['protected_snapshots']), bytes=sum(r['binding']['bytes'] for r in b['protected_snapshots']),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def check_sources():
    p=load('protocol_v1.json');d=previous();old=d.check_sources()
    basis().recheck_snapshots(p['frozen_probe_sources'])
    basis().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'], 'Immutable E218 completed archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['previous_artifact_bindings']}, 'Exact nineteen-file E218 archive')
    for row in p['previous_artifact_bindings']:
        require(binding(resolve(row['path']))==row, 'Original E218 artifact bytes unchanged')
    require(p['measurement_source_rows']==old['measurement_source_rows'] and
        p['runtime_snapshot']==old['runtime_snapshot'] and
        p['immutable_export_bindings']==old['immutable_export_bindings'], 'Same original63/runtime8/E215 export declarations')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'], 'Same CPU interpreter raw bytes')
    require(binding(OUT/'source_call_closure_v1.json')==p['source_call_closure_binding']
        and binding(OUT/'timing_protocol_plan_v1.json')==p['timing_protocol_plan_binding'],
        'Frozen selected call map and unwired diagnostic timing plan')
    expected_graph,expected_timing=source_plans(p)
    require(load('source_call_closure_v1.json')==expected_graph and
        load('timing_protocol_plan_v1.json')==expected_timing,'Exact current source AST anchors and declared timing rules')
    assert_pure();return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[2]).read_bytes())
    classes=[n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1, 'One fresh full-guard protocol control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==8, 'Eight distinct current CPU methods')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]


def source_payloads(protocol):
    frozen={r['binding']['path']:r for r in protocol['frozen_probe_sources']}
    payloads={}
    bindings={}
    for name in SOURCE_NAMES:
        row=frozen[name]['binding'];raw=(ROOT/name).read_bytes()
        require(len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],
            'Exact bound source-only protocol inputs')
        payloads[name]=raw;bindings[name]=row
    return payloads,bindings


def source_plans(protocol):
    payloads,bindings=source_payloads(protocol)
    boot=SOURCE_NAMES[0];parent=SOURCE_NAMES[1];qpc=SOURCE_NAMES[2];barrier=SOURCE_NAMES[3]
    monitor=SOURCE_NAMES[4];admission=SOURCE_NAMES[5];clock=SOURCE_NAMES[6]
    support=SOURCE_NAMES[9];outer=SOURCE_NAMES[10];shield=SOURCE_NAMES[11]
    specs=[(boot,n) for n in ('_sample','_stop','_check','_identity_checks','_process_observation',
        'NativeWorkerObservation.sample','NativeWorkerObservation.host_rss','NativeWorkerObservation.cleanup_sample')]
    specs += [(parent,n) for n in ('_cleanup_original','run.check')]
    specs += [(outer,'run.check'),(support,'cleanup_original'),(barrier,'wait_singleton'),(qpc,'require_domain'),
        (monitor,'ActualModelMonitor.check'),(monitor,'ActualModelMonitor.tensor_hash_check'),
        (monitor,'ActualModelMonitor._observe_resources'),(monitor,'_InitGuard.check'),
        (admission,'require_model_init_capability'),(clock,'Guard.check'),(clock,'Guard._sample'),
        (shield,'cleanup_with_guarded_ledger')]
    anchors=[]
    for path,selection in specs:
        parent_node=ast.parse(payloads[path],filename=path)
        for name in selection.split('.'):
            matches=[n for n in parent_node.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
            require(len(matches)==1,'Unique exact source-path anchor: '+selection)
            parent_node=matches[0]
        anchors.append(dict(path=path,selection=selection,line_start=parent_node.lineno,
            line_end=parent_node.end_lineno,
            ast_sha256=hashlib.sha256(ast.dump(parent_node,include_attributes=False).encode()).hexdigest(),
            source_binding=bindings[path]))
    common=dict(protocol_authority=False,actual_authority=False,native_execution_authorized=False,
        scientific_completion=False,real_native_interval_timings_measured=False)
    graph=dict(schema='e219_full_guard_selected_source_call_closure_v1',anchors=anchors,
        source_bindings=[bindings[n] for n in SOURCE_NAMES],
        closure_scope='SELECTED_GUARD_FUNCTIONS_NOT_OS_API_OR_MODULE_ABI_CLOSURE',
        layers=[dict(role='OUTER_WATCHDOG',deadline_seconds=270,order=['QPC_domain_deadline',
            'Job_members_tree_RSS','export_cap'],cleanup='support_v2_monotonic_shared_two_seconds'),
            dict(role='PARENT',deadline_seconds=240,owner_cap_seconds=900,
                order=['QPC_min_deadline','debug_events_and_members','Job_tree_RSS','export_cap','typed_STOP'],
                cleanup='parent_v10_debug_continue_then_wait_close_shared_two_seconds'),
            dict(role='WORKER',deadline_seconds=240,owner_cap_seconds=900,
                order=['sample_before','identity','sys_path','owner_observer','worker_observer','in_job',
                    'singleton_budget_and_member_queries','query_flags','worker_RSS','export_cap','sample_after','STOP'])],
        singleton_success_counts=dict(variable='completed_waits_W',budget='2*W+1',
            QPC_samples='2*W+3',STOP_predicates='2*W+2',export_calls='2*W+2',
            self_RSS_reads='2*W+1',member_queries='W+1'),
        singleton_counts_apply_only_to_successful_complete_path=True,
        normal_monitor_check_minimum_worker_full_gates_static=5,
        tensor_hash_callback_minimum_worker_full_gates_static=1,
        static_counts_are_not_measured_native_cost=True,
        QPC_receipt_slots_are_not_total_OS_API_call_counts=True,
        rolling_receipt_limit_64_is_not_complete_API_ledger=True,
        parent_ledger_callback_escape_can_interrupt_cleanup=True,
        candidate_shield_scope='LEDGER_CALLBACK_FAILURE_ONLY_UNWIRED',**common)
    stages=['worker_check_total','worker_qpc_before','worker_identity','owner_process_observer',
        'worker_process_observer','in_job','singleton_total','singleton_budget','singleton_member_query',
        'singleton_wait','query_flags','worker_RSS','worker_export','worker_qpc_after','worker_STOP',
        'parent_check_total','outer_watchdog_check_total','parent_cleanup_total','outer_cleanup_total']
    timing=dict(schema='e219_future_full_guard_diagnostic_timing_protocol_v1',stage_ids=stages,
        stage_fields=['stage_id','parent_span_id','entered','operation_returned','validation_passed',
            'diagnostic_start_ns','diagnostic_end_ns','operation_facts','failure','elapsed_ns_known'],
        diagnostic_clock='perf_counter_ns_existing_call_endpoints_only_no_entry_sample_callbacks',
        execution_deadline_authority='ORIGINAL_NATIVE_QPC_DESCRIPTOR_ONLY',
        extra_QPC_samples_for_diagnostic_endpoints_allowed=False,
        inclusive_parent_spans_added_to_children=False,failed_or_missing_endpoints_preserved_as_unknown=True,
        returned_facts_preserved_before_clock_or_budget_veto=True,failed_spans_not_complete_samples=True,
        cleanup_monotonic_two_seconds_shared_not_renewed=True,
        worker_failure_dict_and_monitor_exception_object_are_distinct=True,
        sample_domain_or_regression_failure_does_not_commit_new_trace=True,
        sample_deadline_failure_follows_observation_commit=True,
        completed_singleton_previous_receipt_is_not_new_failed_pass_completion=True,
        physical_release_requires_real_Job_empty_and_checked_original_handle_closes=True,
        timing_protocol_wired=False,native_duration_values=None,callback_cost_projection=None,**common)
    return graph,timing


def observe_span(stage_id,parent_span_id,operation,timer,validate,after):
    """Unwired diagnostic endpoints; validators/budget reject by raising.

    Parent intervals include their children. This function supplies no deadline
    or execution authority and never invokes a native clock or guard itself.
    """
    partial=dict(stage_id=stage_id,parent_span_id=parent_span_id,entered=False,
        operation_returned=False,validation_passed=False,diagnostic_start_ns=None,
        diagnostic_end_ns=None,operation_facts=None,elapsed_ns=None,
        elapsed_ns_known=False,complete=False,failure=None)
    try:
        require(type(stage_id) is str and 0<len(stage_id)<=160 and
            (parent_span_id is None or type(parent_span_id) is str and 0<len(parent_span_id)<=160)
            and all(callable(x) for x in (operation,timer,validate,after)),'Closed explicit diagnostic span callbacks')
        partial['entered']=True;start=timer()
        require(type(start) is int and start>=0,'Known nonnegative diagnostic start')
        partial['diagnostic_start_ns']=start
        facts=operation();partial.update(operation_returned=True,operation_facts=facts)
        validate(facts);partial['validation_passed']=True
        end=timer();require(type(end) is int and end>=start,'Known nonregressing diagnostic end')
        partial.update(diagnostic_end_ns=end,elapsed_ns=end-start,elapsed_ns_known=True)
        after();partial['complete']=True
        return partial
    except BaseException as error:
        partial['failure']=dict(type=type(error).__name__)
        if not hasattr(error,'diagnostic_span_partial'):error.diagnostic_span_partial=partial
        if not hasattr(error,'diagnostic_span_partials'):error.diagnostic_span_partials=[]
        if type(error.diagnostic_span_partials) is list:
            if len(error.diagnostic_span_partials)<32:error.diagnostic_span_partials.append(partial)
            else:error.diagnostic_span_partials_truncated=True
        raise


def prepare():
    d=previous();require(not OUT.exists(),'Fresh E219 namespace before source freeze')
    p=d.check_sources();history=d.check_history();old=d.load('final_receipt_v1.json')
    final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='f4c8a455200fe0880f7de49a42544039a45b7170948f16ff53568dc167d402e8'
        and old['archive_complete'] is True and old['status']=='COMPLETE_CPU_SERIAL_EXPORT_PAIR_ARCHIVE'
        and old['actual_status']=='PASS_CPU_SERIAL_EXPORT_PAIR_DIAGNOSTICS_ONLY','Exact closed E218 result')
    artifacts=old['artifact_bindings']+[final]
    require(len(artifacts)==19 and all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts},'Exact old nineteen artifacts')
    require(old['source_snapshot']==p['frozen_probe_sources'] and old['protected_history_after']==history,
        'Prior source/history receipt joins protocol')
    require(len(old['documentation_bindings'])==8 and sorted(r['path'] for r in old['documentation_bindings'])
        ==sorted(basis().DOCS+[OLD_RECORD]),'Prior seven indices and R060')
    for row in artifacts+old['documentation_bindings']:require(binding(resolve(row['path']))==row,'Original previous evidence/docs')
    baseline=d.load('preservation_baseline_v1.json')
    protected={r['binding']['path']:r for r in baseline['protected_snapshots']}
    for row in p['frozen_probe_sources']+p['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    sources={r['binding']['path']:r for r in p['frozen_probe_sources']}
    for name in NEW:sources[name]=snapshot(ROOT/name)
    require(all(name in sources for name in SOURCE_NAMES),'Selected source closure is fully source-bound')
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16 << 20,'Original bounded source input')
    from assets import development_sampling_full_guard_protocol_v1 as support
    from assets import development_sampling_cleanup_ledger_shield_v1 as shield
    require(tuple(support.CASE_NAMES)==CASE_NAMES,'Closed eight source-bound synthetic scenarios')
    cases=fresh_cases();assert_pure();OUT.mkdir()
    preserved=publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=old['documentation_bindings'],formal_thesis_body=old['formal_thesis_body']))
    protocol=dict(schema='e219_synthetic_full_guard_protocol_v1',preservation_baseline_binding=preserved,
        frozen_probe_sources=[sources[k] for k in sorted(sources)],stdlib_reference_snapshots=p['stdlib_reference_snapshots'],
        stdlib_or_ABI_closure_claimed=False,source_count_cap=128,source_input_byte_cap=16 << 20,
        prior_final_binding=final,previous_artifact_bindings=artifacts,measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'],control_interpreter=p['control_interpreter'],immutable_export_bindings=p['immutable_export_bindings'],
        selected_source_names=list(SOURCE_NAMES),replay_source_names=list(support.source_names()),
        control_cases=cases,control_attempts_allowed=1,replay_case_names=list(CASE_NAMES),replay_attempts_allowed=1,
        fixed_cpu_wall_seconds=60,cooperative_budget_not_OS_watchdog=True,
        native_guard_time_measured=False,performance_benchmark=False,synthetic_logical_ticks_are_not_native_samples=True,
        replay_description=support.describe(),cleanup_shield_description=shield.describe(),
        original_worker_deadline_seconds=240,original_outer_watchdog_seconds=270,cleanup_shared_seconds=2,**policy())
    graph,timing=source_plans(protocol)
    protocol['source_call_closure_binding']=publish('source_call_closure_v1.json',graph)
    protocol['timing_protocol_plan_binding']=publish('timing_protocol_plan_v1.json',timing)
    publish('protocol_v1.json',protocol)
    return dict(status='FROZEN_SYNTHETIC_FULL_GUARD_PROTOCOL_NOT_EXECUTED',sources=len(sources),
        protected_files=len(protected),controls=8,replay_cases=8)


def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and
        r['protocol_binding']==binding(OUT/'protocol_v1.json') and r['frozen_probe_sources']==p['frozen_probe_sources'],
        'Independent current frozen source review before one-shot stages')
    return p


def consume(name):
    return publish(name, dict(attempt=1, automatic_retries=0, protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed();before=check_history();consume('controls_consumed_v1.json')
    output=io.StringIO();started=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=output, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=output.getvalue().encode()
    with (OUT/'controls_stderr_v1.txt').open('xb') as stream:
        require(stream.write(raw)==len(raw), 'Complete once-only control log');stream.flush();os.fsync(stream.fileno())
    headers=[line.rsplit(' ... ', 1) for line in output.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==8 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==8 and exact else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        exact_named_headers=exact, elapsed_ns=time.perf_counter_ns()-started, protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'), history_before=before, history_after=check_history(), **policy())
    check_sources();publish('control_receipt_v1.json', value)
    return {k:value[k] for k in ('status', 'tests', 'failures', 'errors', 'skipped')}


class CpuBudget:
    def __init__(self):
        self.timer=time.perf_counter_ns
        self.started=self.last=self.timer();self.deadline=self.started+60*1000000000
    def check(self, label):
        now=self.timer();require(self.last<=now<self.deadline, 'Fixed CPU deadline/nonregressing clock: '+label)
        self.last=now


def replay():
    p=reviewed();c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==8 and c['failures']==c['errors']==c['skipped']==0
        and c['exact_named_headers'] and c['protocol_binding']==binding(OUT/'protocol_v1.json')
        and c['raw_log_binding']==binding(resolve(c['raw_log_binding']['path'])),'Eight complete source-bound CPU controls')
    before=check_history();consume('replay_consumed_v1.json');budget=CpuBudget()
    value=dict(status='FAIL_SYNTHETIC_FULL_GUARD_PROTOCOL',protocol_binding=binding(OUT/'protocol_v1.json'),
        cases=[],errors=[],history_before=before,history_after=None,**policy())
    def remember(stage,error):
        try:message=str(error)[:1024]
        except BaseException:message='<exception message unavailable>'
        value['errors'].append(dict(stage=stage,type=type(error).__name__,message=message,
            case_partial=getattr(error,'full_guard_case_partial',None),
            cleanup_shield_partial=getattr(error,'cleanup_ledger_shield_partial',None)))
    try:
        from assets import development_sampling_full_guard_protocol_v1 as support
        budget.check('bound_source_setup_before')
        payloads,bindings=source_payloads(p)
        selected=p['replay_source_names']
        bundle=support.load_bound_sources({k:payloads[k] for k in selected},{k:bindings[k] for k in selected})
        budget.check('bound_source_setup_after')
        for name in p['replay_case_names']:
            partial=dict(name=name,entered=False,operation_returned=False,facts=None)
            try:
                budget.check('case_before');partial['entered']=True
                facts=support.run_case(name,bundle);partial.update(operation_returned=True,facts=facts)
                require(type(facts) is dict and facts.get('name')==name and facts.get('outcome_matches_expected') is True
                    and facts.get('synthetic_only') is True and facts.get('actual_authority') is False
                    and facts.get('physical_release_certified') is False,
                    'Known closed synthetic outcome matches predeclared case')
                budget.check('case_after');value['cases'].append(facts)
            except BaseException as error:
                if not hasattr(error,'full_guard_case_partial'):error.full_guard_case_partial=partial
                raise
        value['status']='PASS_SYNTHETIC_FULL_GUARD_PROTOCOL_ONLY'
    except BaseException as error:remember('synthetic_replay',error)
    finally:
        try:budget.check('final_cpu_scope');value['total_cpu_elapsed_ns']=budget.last-budget.started
        except BaseException as error:remember('final_cpu_budget',error);value['status']='FAIL_SYNTHETIC_FULL_GUARD_PROTOCOL'
    for stage,fn in (('sources',check_sources),('history',check_history),('pure',assert_pure)):
        try:
            result=fn()
            if stage=='history':value['history_after']=result
        except BaseException as error:remember(stage,error);value['status']='FAIL_SYNTHETIC_FULL_GUARD_PROTOCOL'
    publish('cpu_protocol_receipt_v1.json',value)
    return dict(status=value['status'],cases=len(value['cases']),errors=value['errors'],
        total_cpu_elapsed_ns=value.get('total_cpu_elapsed_ns'))


def archive():
    p=check_sources();h=check_history();a=load('cpu_protocol_receipt_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==binding(OUT/'cpu_protocol_receipt_v1.json')
        and r['protocol_binding']==binding(OUT/'protocol_v1.json'), 'Independent actual raw result review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['actual_outcome_binding']==binding(OUT/'cpu_protocol_receipt_v1.json')
        and dr['protocol_binding']==binding(OUT/'protocol_v1.json') and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json')
        and dr['driver_binding']==binding(ROOT/NEW[3]), 'Current documentation review raw bindings')
    require(len(w['documentation_bindings'])==8 and sorted(r['path'] for r in w['documentation_bindings'])==
        sorted(basis().DOCS+[RECORD]), 'Seven exact indices and R061')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row, 'Current exact documentation')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==
        set(ARTIFACT_NAMES)-{'final_receipt_v1.json'}, 'Closed twenty artifacts before exclusive twenty-first final receipt')
    artifacts=[binding(x) for x in sorted(OUT.iterdir())]
    return publish('final_receipt_v1.json', dict(status='COMPLETE_SYNTHETIC_FULL_GUARD_PROTOCOL_ARCHIVE', archive_complete=True,
        actual_status=a['status'], actual_outcome_binding=binding(OUT/'cpu_protocol_receipt_v1.json'),
        protocol_binding=binding(OUT/'protocol_v1.json'), source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=artifacts, documentation_bindings=w['documentation_bindings'], protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'], **policy()))


def main():
    args=sys.argv[1:]
    if args in ([], ['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_THREADS', **policy())));return 0
    actions={'--prepare':prepare, '--controls':controls, '--replay':replay, '--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result, sort_keys=True));return 1 if result.get('status', '').startswith('FAIL') else 0


if __name__=='__main__':raise SystemExit(main())
