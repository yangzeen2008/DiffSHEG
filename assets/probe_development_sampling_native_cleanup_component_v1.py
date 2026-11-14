"""E220 one-shot native EMPTY Job cleanup component; no model or GPU work.

A scripted cleanup-clock and ledger fault exercises one source-bound cleanup.
Only the fresh empty Job is stopped/closed; no process is attached or launched.
Default is description only. Native APIs require an explicit reviewed stage.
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

ROOT=Path(__file__).absolute().parents[1]
OUT=ROOT/'logs/e220_native_cleanup_component_20261012'
PRIOR=ROOT/'logs/e219_full_guard_protocol_20261012'
RECORD='paper-workbench/records/2026-10-12-native-cleanup-component.md'
OLD_RECORD='paper-workbench/records/2026-10-12-full-guard-protocol.md'
NEW=['assets/development_sampling_diagnostic_spans_v1.py',
     'assets/development_sampling_native_cleanup_component_v1.py',
     'tests/regression/development_sampling_native_cleanup_component_v1_checks.py',
     'assets/probe_development_sampling_native_cleanup_component_v1.py']
TEST_MODULE='tests.regression.development_sampling_native_cleanup_component_v1_checks'
PARENT='assets/development_sampling_native_model_init_parent_v10.py'
NATIVE='assets/development_sampling_native_custody_v3.py'
QPC='assets/development_sampling_qpc_contract_v1.py'
SOURCE_NAMES=(PARENT,NATIVE,QPC,'assets/development_sampling_owned_clock_v1.py',
    'utils/rollout_process_supervisor.py','assets/development_sampling_cleanup_ledger_shield_v1.py',NEW[0],NEW[1])
ARTIFACT_NAMES=('source_peer_review_v1.json','control_receipt_v1.json','controls_consumed_v1.json',
    'controls_stderr_v1.txt','actual_outcome_v1.json','native_consumed_v1.json','actual_independent_review_v1.json',
    'outcome_documentation_review_v1.json','preservation_baseline_v1.json','protocol_v1.json','integration_plan_v1.json',
    'root_reconcile_workbench_v1.py','saved_native_component_summary_v1.json','workbench_check_v1.json',
    'workbench_reconcile_consumed_v1.json','workbench_status_v1.json','workbench_strict_v1.json',
    'workbench_update_v1.json','final_receipt_v1.json')

def require(ok,message):
    if not ok:raise ValueError(message)

def previous():
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from assets import probe_development_sampling_full_guard_protocol_v1 as d
    return d

def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def basis(): return previous().basis()
def reader(): return basis().helpers()[1]
def load(name): return reader().read_json(OUT/name, max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False,production_wired=False,real_native_guard_measured=False,
        native_worker_launches=0,gpu_queries=0,model_calls=0,torch_imported=False,
        checkpoint_read=False,arrays_decoded=False,optimizer_updates=0,sealed_outputs_read=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',quality='NOT_EVALUATED',
        formal_margin='NOT_SET',training_admission='NO_GO',automatic_retries=0,budget_extension=False,
        default_execution_changed=False,candidate_adoption_automatic=False,pool_instances_created=0,
        new_threads_created=0,real_native_full_guard_interval_timings_measured=False,
        physical_worker_release_evaluated=False,full_model_executor_wired=False,
        native_scope='ONE_FRESH_EMPTY_JOB_WITH_SCRIPTED_CLEANUP_CLOCK_AND_LEDGER_FAULTS',
        native_API_call_total_unknown=True,component_seconds=15)


def publish(name, value):
    from assets import development_sampling_export_size_v2 as export
    require(type(name) is str and name in ARTIFACT_NAMES, 'Closed E220 artifact name')
    raw=(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    require(len(raw)<=4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20)<=32 << 20,
        'Bounded component evidence and final reserve')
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
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'], 'Immutable E219 completed archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['previous_artifact_bindings']}, 'Exact twenty-one-file E219 archive')
    for row in p['previous_artifact_bindings']:
        require(binding(resolve(row['path']))==row, 'Original E219 artifact bytes unchanged')
    require(p['measurement_source_rows']==old['measurement_source_rows'] and
        p['runtime_snapshot']==old['runtime_snapshot'] and
        p['immutable_export_bindings']==old['immutable_export_bindings'], 'Same original63/runtime8/E215 export declarations')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'], 'Same CPU interpreter raw bytes')
    require(binding(OUT/'integration_plan_v1.json')==p['integration_plan_binding'], 'Frozen component wiring scope and old source AST')
    require(load('integration_plan_v1.json')==integration_plan(p),'Exact source-bound integration plan')
    assert_pure();return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[2]).read_bytes())
    classes=[n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1, 'One fresh native cleanup component control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==8, 'Eight distinct current CPU methods')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]



def payloads(protocol):
    frozen={r['binding']['path']:r['binding'] for r in protocol['frozen_probe_sources']}
    result={}
    for name in SOURCE_NAMES:
        row=frozen[name];raw=(ROOT/name).read_bytes()
        require(len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],'Exact selected component source')
        result[name]=raw
    return result


def integration_plan(protocol):
    raw=payloads(protocol);rows={r['binding']['path']:r['binding'] for r in protocol['frozen_probe_sources']}
    nodes=[]
    specs=[(PARENT,'_cleanup_original'),(PARENT,'_require'),
        ('assets/development_sampling_cleanup_ledger_shield_v1.py','cleanup_with_guarded_ledger')]
    for name,selection in specs:
        tree=ast.parse(raw[name]);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==selection)
        nodes.append(dict(path=name,selection=selection,line_start=node.lineno,line_end=node.end_lineno,
            ast_sha256=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest(),source_binding=rows[name]))
    return dict(schema='e220_empty_native_job_cleanup_component_wiring_plan_v1',
        source_bindings=[rows[n] for n in SOURCE_NAMES],old_function_anchors=nodes,
        original_cleanup_called_once=True,original_cleanup_source_body_unchanged=True,
        original_cleanup_shared_monotonic_seconds=2,component_cooperative_seconds=15,
        library_descriptor_seconds=900,library_descriptor_is_fresh_not_old_owner_extension=True,
        model_init_deadline_seconds_unchanged=240,model_outer_deadline_seconds_unchanged=270,
        critical_diagnostic_failure_must_not_skip_or_retry_cleanup=True,
        native_jobs_allowed=1,job_process_attachment_allowed=False,popen_allowed=False,
        native_debug_or_PI_release_evaluated=False,scripted_cleanup_clock_failure=True,
        scripted_ledger_failure=True,debug_oracle_is_synthetic=True,
        expected_scope='EMPTY_JOB_HARD_STOP_MEMBERS_QUERY_CHECKED_CLOSE_ONLY',
        complete_worker_guard_or_model_issuer_closure_claimed=False,
        full_model_migration_required=['bootstrap_v10_to_v11','parent_v10_to_v11','worker_v10_to_v11',
            'admission_v10_to_v11','monitor_v10_to_v11','target_v10_to_v11','backend_v10_to_v11',
            'outer_driver_v10_to_v11','inference_loader_v11_to_v12'],
        native_cleanup_component_wired_in_its_explicit_runner=True,full_model_executor_wired=False,
        existing_full_guard_19_stage_plan_is_not_fully_implemented_here=True,
        inclusive_spans_not_added_to_children=True,diagnostic_endpoints_are_not_QPC_authority=True,
        no_added_entry_sample_or_complete_worker_gate=True,native_guard_cost_projection=None,
        actual_authority=False,scientific_completion=False,training_admission='NO_GO')


def prepare():
    d=previous();require(not OUT.exists(),'Fresh E220 evidence namespace before freeze')
    p=d.check_sources();h=d.check_history();old=d.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='f5606f5cd384f62c7ca19d839558226ba808ffac9c5761c2d488dbc12b88cc4a'
        and old['archive_complete'] is True and old['status']=='COMPLETE_SYNTHETIC_FULL_GUARD_PROTOCOL_ARCHIVE'
        and old['actual_status']=='PASS_SYNTHETIC_FULL_GUARD_PROTOCOL_ONLY','Exact completed E219 archive')
    artifacts=old['artifact_bindings']+[final]
    require(len(artifacts)==21 and all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts},'Exact old twenty-one artifacts')
    require(old['source_snapshot']==p['frozen_probe_sources'] and old['protected_history_after']==h,'Prior sources/history join')
    require(len(old['documentation_bindings'])==8 and sorted(r['path'] for r in old['documentation_bindings'])
        ==sorted(basis().DOCS+[OLD_RECORD]),'Original seven indices and R061')
    for row in artifacts+old['documentation_bindings']:require(binding(resolve(row['path']))==row,'Exact original evidence/docs')
    protected={r['binding']['path']:r for r in d.load('preservation_baseline_v1.json')['protected_snapshots']}
    for row in p['frozen_probe_sources']+p['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    sources={r['binding']['path']:r for r in p['frozen_probe_sources']}
    for name in NEW:sources[name]=snapshot(ROOT/name)
    require(all(n in sources for n in SOURCE_NAMES),'Selected source closure is frozen')
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16<<20,'Bounded source input')
    from assets import development_sampling_native_cleanup_component_v1 as component
    from assets import development_sampling_diagnostic_spans_v1 as spans
    cases=fresh_cases();assert_pure();OUT.mkdir()
    preserved=publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=old['documentation_bindings'],formal_thesis_body=old['formal_thesis_body']))
    protocol=dict(schema='e220_native_empty_job_component_protocol_v1',preservation_baseline_binding=preserved,
        frozen_probe_sources=[sources[k] for k in sorted(sources)],stdlib_reference_snapshots=p['stdlib_reference_snapshots'],
        stdlib_or_ABI_closure_claimed=False,source_count_cap=128,source_input_byte_cap=16<<20,
        prior_final_binding=final,previous_artifact_bindings=artifacts,measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'],control_interpreter=p['control_interpreter'],immutable_export_bindings=p['immutable_export_bindings'],
        selected_source_names=list(SOURCE_NAMES),control_cases=cases,control_attempts_allowed=1,native_attempts_allowed=1,
        native_mode='NATIVE_EMPTY_JOB',fixed_native_component_wall_seconds=15,cooperative_budget_not_OS_watchdog=True,
        component_description=component.describe(),span_description=spans.describe(),full_model_protocol_issued=False,
        **policy())
    protocol['integration_plan_binding']=publish('integration_plan_v1.json',integration_plan(protocol))
    publish('protocol_v1.json',protocol)
    return dict(status='FROZEN_NATIVE_EMPTY_JOB_COMPONENT_NOT_EXECUTED',sources=len(sources),protected_files=len(protected),controls=8)


def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['protocol_binding']==binding(OUT/'protocol_v1.json')
        and r['frozen_probe_sources']==p['frozen_probe_sources'],'Independent frozen source review before one-shot stages')
    return p


def consume(name):
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed();before=check_history();consume('controls_consumed_v1.json');output=io.StringIO();start=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=output.getvalue().encode()
    with (OUT/'controls_stderr_v1.txt').open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete control log');stream.flush();os.fsync(stream.fileno())
    headers=[line.rsplit(' ... ',1) for line in output.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==8 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==8 and exact else 'FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        exact_named_headers=exact,elapsed_ns=time.perf_counter_ns()-start,protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),history_before=before,history_after=check_history(),**policy())
    check_sources();publish('control_receipt_v1.json',value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped')}


def native_resource():
    p=reviewed();c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==8 and c['failures']==c['errors']==c['skipped']==0 and c['exact_named_headers']
        and c['protocol_binding']==binding(OUT/'protocol_v1.json') and c['raw_log_binding']==binding(resolve(c['raw_log_binding']['path'])),
        'Eight complete new CPU controls before explicit native EMPTY Job component')
    require(os.name=='nt','Native Windows EMPTY Job only; no alternative backend')
    before=check_history();consume('native_consumed_v1.json')
    value=dict(status='FAIL_NATIVE_EMPTY_JOB_COMPONENT_DIAGNOSTIC',protocol_binding=binding(OUT/'protocol_v1.json'),
        component=None,entered=False,operation_returned=False,errors=[],history_before=before,history_after=None,**policy())
    def remember(stage,error):
        try:message=str(error)[:1024]
        except BaseException:message='<exception message unavailable>'
        value['errors'].append(dict(stage=stage,type=type(error).__name__,message=message,
            component_partial=getattr(error,'native_cleanup_component_partial',None)))
    started=time.perf_counter_ns();deadline=started+15*1000000000
    try:
        from assets import development_sampling_native_cleanup_component_v1 as component
        from assets import development_sampling_diagnostic_spans_v1 as spans
        raw=payloads(p)
        from assets import development_sampling_native_custody_v3 as native
        from assets import development_sampling_qpc_contract_v1 as qpc
        require(time.perf_counter_ns()<deadline,'Original fixed fifteen-second component setup budget')
        value['entered']=True
        facts=component.run_component(native=native,qpc=qpc,spans=spans,parent_raw=raw[PARENT],mode='NATIVE_EMPTY_JOB',
            component_seconds=15,diagnostic_timer=time.perf_counter_ns)
        value.update(operation_returned=True,component=facts)
        require(type(facts) is dict,'Returned component facts are a dictionary')
        component.require_complete_diagnostic(facts)
        require(time.perf_counter_ns()<deadline,'Original fifteen-second component includes returned validation')
        value['status']='PASS_NATIVE_EMPTY_JOB_CLEANUP_DIAGNOSTIC_ONLY'
    except BaseException as error:remember('native_empty_job_component',error)
    finally:
        end=time.perf_counter_ns();value['cooperative_elapsed_ns']=end-started
        if end>=deadline:
            value['status']='FAIL_NATIVE_EMPTY_JOB_COMPONENT_DIAGNOSTIC';remember('native_component_budget',RuntimeError('Original fixed fifteen-second component budget expired'))
    for stage,fn in (('sources',check_sources),('history',check_history),('pure_frameworks',assert_pure)):
        try:
            result=fn()
            if stage=='history':value['history_after']=result
        except BaseException as error:remember(stage,error);value['status']='FAIL_NATIVE_EMPTY_JOB_COMPONENT_DIAGNOSTIC'
    publish('actual_outcome_v1.json',value)
    return dict(status=value['status'],errors=value['errors'],operation_returned=value['operation_returned'],
        cooperative_elapsed_ns=value['cooperative_elapsed_ns'],checked_empty_job_closed=(value.get('component') or {}).get('checked_empty_job_closed'))


def archive():
    p=check_sources();h=check_history();a=load('actual_outcome_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    actual=binding(OUT/'actual_outcome_v1.json');proto=binding(OUT/'protocol_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==actual and r['protocol_binding']==proto,'Actual raw result review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['actual_outcome_binding']==actual and dr['protocol_binding']==proto
        and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json') and dr['driver_binding']==binding(ROOT/NEW[3]),'Current documentation review')
    require(len(w['documentation_bindings'])==8 and sorted(r['path'] for r in w['documentation_bindings'])==sorted(basis().DOCS+[RECORD]),'Seven indices and R062')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row,'Exact current documentation')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==set(ARTIFACT_NAMES)-{'final_receipt_v1.json'},'Closed eighteen artifacts before exclusive nineteenth final')
    return publish('final_receipt_v1.json',dict(status='COMPLETE_NATIVE_EMPTY_JOB_COMPONENT_ARCHIVE',archive_complete=True,
        actual_status=a['status'],actual_outcome_binding=actual,protocol_binding=proto,source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=[binding(x) for x in sorted(OUT.iterdir())],documentation_bindings=w['documentation_bindings'],protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'],**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_NATIVE',**policy())));return 0
    actions={'--prepare':prepare,'--controls':controls,'--native-resource':native_resource,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result,sort_keys=True));return 1 if result.get('status','').startswith('FAIL') else 0

if __name__=='__main__':raise SystemExit(main())
