"""E222 source-bound native admission preparation and fifty fresh CPU controls.

Only selected source-bound functions with scripted leaves run in CPU controls.
All nine native candidate entry points remain staged and unactivated.
Default is description only. No native/model/GPU execution action is offered.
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
OUT=ROOT/'logs/e222_native_admission_plan_20261012'
NATIVE_CANDIDATE=ROOT/'logs/e222_full_guard_native_preparation_20261012'
OLD_NATIVE_CANDIDATE=ROOT/'logs/e221_full_guard_native_candidate_20261012'
PRIOR=ROOT/'logs/e221_full_guard_wiring_r2_20261012'
RECORD='paper-workbench/records/2026-10-12-native-admission-plan.md'
OLD_RECORD='paper-workbench/records/2026-10-12-full-guard-wiring-r2.md'
MIGRATION = {
    'development_sampling_native_model_init_bootstrap_v10':'development_sampling_native_model_init_bootstrap_v11',
    'development_sampling_native_model_init_parent_v10':'development_sampling_native_model_init_parent_v11',
    'development_sampling_native_model_init_worker_v10':'development_sampling_native_model_init_worker_v11',
    'development_sampling_model_init_admission_v10':'development_sampling_model_init_admission_v11',
    'development_sampling_actual_model_monitor_v10':'development_sampling_actual_model_monitor_v11',
    'development_sampling_native_gpu_target_v10':'development_sampling_native_gpu_target_v11',
    'development_sampling_source_bound_model_init_backend_v10':'development_sampling_source_bound_model_init_backend_v11',
    'probe_development_sampling_native_model_init_v10':'probe_development_sampling_native_model_init_v11',
    'development_sampling_inference_source_loader_v11':'development_sampling_inference_source_loader_v12',
}
CANDIDATE_SOURCES=['assets/'+name+'.py' for name in MIGRATION.values()]+[
    'assets/development_sampling_guard_timing_v1.py']
NEW=['assets/development_sampling_native_admission_plan_v1.py',
    'tests/regression/development_sampling_native_admission_plan_v1_checks.py',
    'assets/probe_development_sampling_native_admission_plan_v1.py']
TEST_MODULE='tests.regression.development_sampling_native_admission_plan_v1_checks'
SOURCE_NAMES=tuple(NEW)+tuple(CANDIDATE_SOURCES)
ARTIFACT_NAMES=('source_peer_review_v1.json','control_receipt_v1.json','controls_consumed_v1.json',
    'controls_stderr_v1.txt','controls_stdout_v1.txt','actual_outcome_v1.json','reconcile_consumed_v1.json','actual_independent_review_v1.json',
    'outcome_documentation_review_v1.json','preservation_baseline_v1.json','protocol_v1.json','integration_plan_v1.json',
    'root_reconcile_workbench_v1.py','saved_native_admission_summary_v1.json','workbench_check_v1.json',
    'workbench_reconcile_consumed_v1.json','workbench_status_v1.json','workbench_strict_v1.json',
    'workbench_update_v1.json','final_receipt_v1.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def path_absent(path):
    # A dangling link still occupies a reserved namespace; other I/O failures
    # are unknown and must not be reported as absence.
    try: Path(path).lstat()
    except FileNotFoundError: return True
    return False

def previous():
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from assets import probe_development_sampling_full_guard_wiring_v2 as d
    return d

def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def basis(): return previous().basis()
def reader(): return basis().helpers()[1]
def load(name): return reader().read_json(OUT/name, max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False,production_wired=False,real_native_guard_measured=False,
        native_jobs_created=0,native_worker_launches=0,native_process_launches=0,gpu_queries=0,model_calls=0,
        torch_imported=False,checkpoint_read=False,arrays_decoded=False,optimizer_updates=0,sealed_outputs_read=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',quality='NOT_EVALUATED',
        formal_margin='NOT_SET',training_admission='NO_GO',automatic_retries=0,budget_extension=False,
        default_execution_changed=False,candidate_adoption_automatic=False,pool_instances_created=0,
        new_threads_created=0,real_native_full_guard_interval_timings_measured=False,
        physical_worker_release_evaluated=False,native_activation_enabled=False,activation_pending=True,
        native_execution_authorized=False,full_model_protocol_issued=False,native_candidate_namespace_must_stay_absent=True,
        execution_scope='FIFTY_FRESH_CPU_PREPARATION_CONTROLS_SYNTHETIC_LEAVES_ONLY',
        native_guard_cost_projection=None,native_full_chain_release_certified=False,
        old_E215_240_second_failure_preserved=True,original_v1_control_failure_preserved=True,
        full_guard_candidate_core_source_changed=False,shared_prelaunch_verifier_wired_in_native_executor=False,
        native_protocol_compatible=False,live_registration_or_model_issuer_evaluated=False)


def publish(name, value):
    from assets import development_sampling_export_size_v2 as export
    require(type(name) is str and name in ARTIFACT_NAMES, 'Closed E222 admission preparation artifact name')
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
    basis().recheck_snapshots(p['frozen_probe_sources']);basis().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'], 'Immutable completed E221 R2 archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['previous_artifact_bindings']}, 'Exact nineteen-file E221 R2 archive')
    for row in p['previous_artifact_bindings']: require(binding(resolve(row['path']))==row, 'Original E221 R2 raw unchanged')
    require(p['measurement_source_rows']==old['measurement_source_rows'] and p['runtime_snapshot']==old['runtime_snapshot']
        and p['immutable_export_bindings']==old['immutable_export_bindings'], 'Original63/runtime8/E215 export declarations')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'], 'Same bound CPU interpreter')
    require(binding(OUT/'integration_plan_v1.json')==p['integration_plan_binding'], 'Frozen new wiring scope')
    require(load('integration_plan_v1.json')==integration_plan(p),'Exact source-bound candidate wiring plan')
    require(path_absent(NATIVE_CANDIDATE) and path_absent(OLD_NATIVE_CANDIDATE),'Both reserved native namespaces remain absent')
    assert_pure();return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[-2]).read_bytes())
    classes=[n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1, 'One fresh full guard wiring CPU control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==50, 'Fifty distinct current CPU methods')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]



def payloads(protocol):
    # Explicit frozen bytes only. The pure audit uses these names to close the
    # current project AST graph, without importing any staged native actor.
    frozen={r['binding']['path']:r['binding'] for r in protocol['frozen_probe_sources']}
    result={}
    for name,row in frozen.items():
        raw=(ROOT/name).read_bytes()
        require(len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],'Exact selected CPU admission source')
        result[name]=raw
    return result


def integration_plan(protocol):
    from assets import development_sampling_native_admission_plan_v1 as admission
    raw=payloads(protocol);rows={r['binding']['path']:r['binding'] for r in protocol['frozen_probe_sources']}
    def literal(name,path=NEW[0]):
        tree=ast.parse(raw[path]);node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id==name for t in n.targets))
        def closed(value):
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='dict':
                require(not value.args and all(k.arg is not None for k in value.keywords),'Closed literal dict keywords')
                return {k.arg:closed(k.value) for k in value.keywords}
            if isinstance(value,ast.BinOp) and isinstance(value.op,ast.LShift):
                left,right=closed(value.left),closed(value.right)
                require(type(left) is type(right) is int and 0<=right<=40,'Bounded literal byte cap')
                return left << right
            return ast.literal_eval(value)
        return closed(node.value)
    def boot_literal(name):return literal(name,CANDIDATE_SOURCES[0])
    canonical=dict(zip(('bootstrap','parent','worker','admission','monitor','target','backend','driver','loader'),
        [rows['assets/'+name+'.py'] for name in MIGRATION.values()]))
    tests=ast.parse(raw[NEW[1]]);cls=next(n for n in tests.body if isinstance(n,ast.ClassDef) and any(
        isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest' and b.attr=='TestCase' for b in n.bases))
    stages=literal('STAGE_IDS','assets/development_sampling_guard_timing_v1.py')
    plan=dict(schema='e222_native_admission_preparation_plan_v1',
        frozen_probe_sources=protocol['frozen_probe_sources'],runtime_snapshot=protocol['runtime_snapshot'],
        canonical_bindings=canonical,guard_timing_binding=rows['assets/development_sampling_guard_timing_v1.py'],
        stage_ids=list(stages),caps=boot_literal('CAPS'),diagnostic_caps=boot_literal('DIAGNOSTIC_CAPS'),
        outer_watchdog=boot_literal('OUTER_WATCHDOG'),model_init=boot_literal('MODEL_INIT'),
        control_source_binding=rows[NEW[1]],control_class=cls.name,control_cases=protocol['control_cases'],
        fresh_control_tests=50,retained_control_tests=0,policy=literal('PREPARATION_POLICY'))
    admission.validate_preparation_plan(plan)
    audit=admission.audit_staged_executor(raw,rows)
    return dict(schema='e222_source_bound_native_admission_integration_plan_v1',preparation_contract=plan,
        staged_executor_audit=audit,current_fresh_control_cases=protocol['control_cases'],
        original_native_control_policy_is_historical_only=True,new_controls_grant_native_authority=False,
        metadata_prelaunch_verifier_is_shared_candidate_not_wired=True,
        current_native_execution_must_remain_blocked=True,scientific_completion=False,training_admission='NO_GO')


def prepare():
    d=previous();require(path_absent(OUT) and path_absent(NATIVE_CANDIDATE) and path_absent(OLD_NATIVE_CANDIDATE),
        'Fresh CPU namespace and both absent native candidates')
    p=d.check_sources();h=d.check_history();old=d.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='6f2e25e4dc9c78835ddc1fbb93d306e7ee024449d31db4d647bbd55a1b71f212'
        and old['archive_complete'] is True and old['status']=='COMPLETE_CPU_FULL_GUARD_WIRING_R2_ARCHIVE'
        and old['actual_status']=='PASS_CPU_FULL_GUARD_WIRING_ONLY','Exact completed E221 R2 archive')
    artifacts=old['artifact_bindings']+[final]
    require(len(artifacts)==19 and all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts},'Exact old nineteen artifacts')
    require(old['source_snapshot']==p['frozen_probe_sources'] and old['protected_history_after']==h,'Prior source/history join')
    require(len(old['documentation_bindings'])==8 and sorted(r['path'] for r in old['documentation_bindings'])
        ==sorted(basis().DOCS+[OLD_RECORD]),'Original seven indices and R064')
    for row in artifacts+old['documentation_bindings']:require(binding(resolve(row['path']))==row,'Exact original evidence/docs')
    protected={r['binding']['path']:r for r in d.load('preservation_baseline_v1.json')['protected_snapshots']}
    for row in p['frozen_probe_sources']+p['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    sources={r['binding']['path']:r for r in p['frozen_probe_sources']}
    for name in NEW:sources[name]=snapshot(ROOT/name)
    require(all(n in sources for n in SOURCE_NAMES),'Selected old and new source closure frozen')
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16<<20,'Bounded source input')
    cases=fresh_cases();assert_pure()
    protocol=dict(schema='e222_native_admission_preparation_cpu_protocol_v1',
        frozen_probe_sources=[sources[k] for k in sorted(sources)],stdlib_reference_snapshots=p['stdlib_reference_snapshots'],
        stdlib_or_ABI_closure_claimed=False,source_count_cap=128,source_input_byte_cap=16<<20,
        prior_final_binding=final,previous_artifact_bindings=artifacts,measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'],control_interpreter=p['control_interpreter'],immutable_export_bindings=p['immutable_export_bindings'],
        selected_source_names=list(SOURCE_NAMES),control_cases=cases,control_attempts_allowed=1,reconcile_attempts_allowed=1,
        original_v1_failed_actual_binding=p['original_v1_failed_actual_binding'],
        native_attempts_allowed=0,model_attempts_allowed=0,fresh_control_tests=50,retained_control_tests=0,**policy())
    plan=integration_plan(protocol);OUT.mkdir()
    protocol['preservation_baseline_binding']=publish('preservation_baseline_v1.json',dict(
        protected_snapshots=[protected[k] for k in sorted(protected)],mutable_workbench_before=old['documentation_bindings'],
        formal_thesis_body=old['formal_thesis_body']))
    protocol['integration_plan_binding']=publish('integration_plan_v1.json',plan)
    publish('protocol_v1.json',protocol)
    return dict(status='FROZEN_FIFTY_CPU_NATIVE_ADMISSION_PREPARATION',sources=len(sources),protected_files=len(protected),
        controls=50,native_attempts_allowed=0)


def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['protocol_binding']==binding(OUT/'protocol_v1.json')
        and r['frozen_probe_sources']==p['frozen_probe_sources'],'Independent frozen source review before one-shot stages')
    return p


def consume(name):
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed();before=check_history();marker=consume('controls_consumed_v1.json');output=io.StringIO();start=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=output.getvalue().encode()
    with (OUT/'controls_stderr_v1.txt').open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete control log');stream.flush();os.fsync(stream.fileno())
    headers=[line.rsplit(' ... ',1) for line in output.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==50 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    facts=getattr(sys.modules.get(TEST_MODULE),'CASE_FACTS',{})
    require(type(facts) is dict,'CPU case facts metadata dictionary');json.dumps(facts,allow_nan=False)
    facts_match=set(facts)=={name.split(' ',1)[0] for name in p['control_cases']}
    status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==50 and exact and facts_match else 'FAIL'
    stdout=dict(status=status,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        native_jobs=0,model_calls=0,optimizer_updates=0,arrays_decoded=False,control_attempts=1)
    stdout_raw=(json.dumps(stdout,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (OUT/'controls_stdout_v1.txt').open('xb') as stream:
        require(stream.write(stdout_raw)==len(stdout_raw),'Complete raw control summary');stream.flush();os.fsync(stream.fileno())
    value=dict(status=status,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        exact_named_headers=exact,elapsed_ns=time.perf_counter_ns()-start,protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),raw_stdout_binding=binding(OUT/'controls_stdout_v1.txt'),
        control_marker_binding=marker,source_review_binding=binding(OUT/'source_peer_review_v1.json'),
        case_facts=facts,case_facts_match_named_methods=facts_match,
        history_before=before,history_after=check_history(),**policy())
    check_sources();publish('control_receipt_v1.json',value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped')}


def reconcile():
    from assets import development_sampling_native_admission_plan_v1 as admission
    p=reviewed();c=load('control_receipt_v1.json');before=check_history()
    require(c['status']=='PASS' and c['tests']==50 and c['failures']==c['errors']==c['skipped']==0 and c['exact_named_headers']
        and c['case_facts_match_named_methods'] is True and c['protocol_binding']==binding(OUT/'protocol_v1.json'),
        'Exact saved once-only fifty CPU controls before metadata reconciliation')
    consume('reconcile_consumed_v1.json')
    plan=load('integration_plan_v1.json')
    envelope=dict(schema='e222_prelaunch_cpu_control_receipt_v1',status=c['status'],tests=50,fresh_tests=50,retained_tests=0,
        failures=0,errors=0,skipped=0,control_attempts=1,protocol_binding=c['protocol_binding'],sources=p['frozen_probe_sources'],
        log_binding=c['raw_log_binding'],stdout_binding=c['raw_stdout_binding'],marker_binding=c['control_marker_binding'],
        source_review_binding=c['source_review_binding'],observations=admission.OBSERVATIONS)
    read=lambda name:(OUT/name).read_bytes()
    verified=admission.verify_prelaunch_controls(plan['preparation_contract'],envelope,read('controls_consumed_v1.json'),
        read('controls_stderr_v1.txt'),raw_stdout=read('controls_stdout_v1.txt'),protocol_binding=binding(OUT/'protocol_v1.json'),
        log_binding=c['raw_log_binding'],stdout_binding=c['raw_stdout_binding'],marker_binding=c['control_marker_binding'],
        source_review=read('source_peer_review_v1.json'),source_review_binding=c['source_review_binding'])
    require(verified['can_launch'] is False,'Metadata verification cannot launch a native executor')
    value=dict(status='PASS_NATIVE_ADMISSION_PREPARATION_CPU_ONLY',protocol_binding=binding(OUT/'protocol_v1.json'),
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'),control_log_binding=c['raw_log_binding'],
        control_stdout_binding=c['raw_stdout_binding'],tests=50,fresh_tests=50,retained_tests=0,case_facts=c['case_facts'],
        case_facts_are_saved_CPU_test_facts=True,shared_prelaunch_verification=verified,
        staged_executor_audit=plan['staged_executor_audit'],current_native_executor_ready=False,
        native_reserved_namespace_absent=path_absent(NATIVE_CANDIDATE) and path_absent(OLD_NATIVE_CANDIDATE),
        history_before=before,history_after=check_history(),**policy())
    check_sources();publish('actual_outcome_v1.json',value)
    return dict(status=value['status'],tests=50,fresh_tests=50,retained_tests=0,can_launch=False)


def archive():
    p=check_sources();h=check_history();a=load('actual_outcome_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    actual=binding(OUT/'actual_outcome_v1.json');proto=binding(OUT/'protocol_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==actual and r['protocol_binding']==proto,'Actual raw result review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['actual_outcome_binding']==actual and dr['protocol_binding']==proto
        and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json') and dr['driver_binding']==binding(ROOT/NEW[-1]),'Current documentation review')
    require(len(w['documentation_bindings'])==8 and sorted(r['path'] for r in w['documentation_bindings'])==sorted(basis().DOCS+[RECORD]),'Seven indices and R065')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row,'Exact current documentation')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==set(ARTIFACT_NAMES)-{'final_receipt_v1.json'},'Closed nineteen artifacts before exclusive twentieth final')
    return publish('final_receipt_v1.json',dict(status='COMPLETE_NATIVE_ADMISSION_PREPARATION_ARCHIVE',archive_complete=True,
        actual_status=a['status'],actual_outcome_binding=actual,protocol_binding=proto,source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=[binding(x) for x in sorted(OUT.iterdir())],documentation_bindings=w['documentation_bindings'],protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'],**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_NATIVE',**policy())));return 0
    actions={'--prepare':prepare,'--controls':controls,'--reconcile':reconcile,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result,sort_keys=True));return 1 if result.get('status','').startswith('FAIL') else 0

if __name__=='__main__':raise SystemExit(main())
