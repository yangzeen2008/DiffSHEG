"""E214 explicit bounded CPU metadata pair; no native worker or model authority."""
from pathlib import Path
import ast
import copy
import io
import json
import os
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e214_metadata_pair_cpu_20261012'
PREVIOUS = ROOT/'logs/e213_hash_resource_cpu_20261012'
RECORD = 'paper-workbench/records/2026-10-12-metadata-pair-cpu.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-hash-resource-cpu.md'
NEW = ['assets/development_sampling_identity_plan_v2.py',
       'assets/development_sampling_export_size_v2.py',
       'assets/probe_development_sampling_metadata_pair_v1.py',
       'tests/regression/development_sampling_metadata_pair_v1_checks.py']
TEST_MODULE = 'tests.regression.development_sampling_metadata_pair_v1_checks'
TEST_CLASS = 'MetadataPairChecks'
PAIR_COMPONENTS = ('identity', 'export_pair')
VARIANTS = ('baseline', 'candidate')
ABBA = ('baseline', 'candidate', 'candidate', 'baseline')
BLOCKS = 32
PRIOR_FINAL_SHA = '3b61b5144def6d35e82c65f48015480d714da7b58db01f46c7cb12c3a369226d'


class PairError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise PairError(message)


def previous():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_hash_resource_cost_v1 as d
    return d


def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def load(name): return json.loads((OUT/name).read_bytes())


def policy():
    return dict(actual_authority=False, production_wired=False,
        phase_plan_connected_to_native=False, default_execution_chain_changed=False,
        original_native_attempt_repeated=False, native_worker_launches=0, gpu_queries=0,
        model_calls=0, field_calls=0, optimizer_updates=0, arrays_decoded=False,
        automatic_retries=0, budget_extension=False, scientific_completion=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET',
        full_gradient_scientific_completions='0/2', training_admission='NO_GO')


def publish(name, value):
    raw=(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':'))+'\n').encode('utf8')
    from assets import development_sampling_export_size_v1 as export
    require(len(raw)<=4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20)<=32 << 20,
            'Original bounded evidence file and export caps')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw), 'Complete exclusive paired evidence')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def check_history():
    rows=load('preservation_baseline_v1.json')['protected_snapshots']
    for row in rows:
        require(snapshot(ROOT/row['binding']['path'])==row, 'Prior raw bytes and five physical fields')
    return dict(files=len(rows),bytes=sum(r['binding']['bytes'] for r in rows),
        identity_five_fields_unchanged=True,raw_sha256_unchanged=True,scientific_arrays_decoded=False)


def check_sources():
    p=load('protocol_v1.json'); old=previous().check_sources()
    for row in p['frozen_probe_sources']:
        require(snapshot(ROOT/row['binding']['path'])==row, 'Frozen pair source bytes and five identity fields')
    require(p['measurement_source_rows']==old['measurement_source_rows']
        and p['runtime_snapshot']==old['runtime_snapshot']
        and p['immutable_export_bindings']==old['immutable_export_bindings'],
        'Exact prior 61 source and eight runtime declarations and 26 archived files')
    require(binding(PREVIOUS/'final_receipt_v1.json')==p['prior_final_binding'], 'Original E213 terminal raw archive')
    require({x.name for x in PREVIOUS.iterdir()}=={Path(r['path']).name for r in p['previous_artifact_bindings']}
        and all(x.is_file() for x in PREVIOUS.iterdir()), 'Closed E213 archive including unknown names or subdirectories')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    require(runtime.recheck_runtime(p['runtime_snapshot'],root=ROOT), 'Original eight runtime raw and four physical fields')
    return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[-1]).read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==TEST_CLASS]
    require(len(classes)==1, 'One new fixed CPU control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==6, 'Exactly six new paired CPU controls')
    return [name+' ('+TEST_MODULE+'.'+TEST_CLASS+')' for name in names]


def pair_schedule():
    return [dict(component=component,block=block,position=position,variant=variant)
        for block in range(1,BLOCKS+1) for component in PAIR_COMPONENTS
        for position,variant in enumerate(ABBA,1)]


def timed_pair(row, operation, budget):
    partial=dict(schedule=None,entered=False,operation_returned=False,elapsed_ns=None,facts=None)
    try:
        require(type(row) is dict and set(row)=={'component','block','position','variant'}
            and type(row['component']) is str and row['component'] in PAIR_COMPONENTS
            and type(row['variant']) is str and row['variant'] in VARIANTS
            and type(row['block']) is int and 1<=row['block']<=BLOCKS
            and type(row['position']) is int and 1<=row['position']<=4
            and row['variant']==ABBA[row['position']-1] and callable(operation), 'Closed ABBA observation and callable')
        partial['schedule']=dict(row)
        stage=row['component']+':'+row['variant']
        budget.check(stage+':before'); started=budget.timer()
        require(type(started) is int and started>=budget.last, 'Ordered pair operation start')
        partial['entered']=True; facts=operation(); partial.update(operation_returned=True,facts=facts)
        ended=budget.timer(); require(type(ended) is int and started<=ended, 'Ordered pair operation end')
        partial['elapsed_ns']=ended-started; budget.last=ended; budget.check(stage+':after')
        return dict(row,elapsed_ns=partial['elapsed_ns'],facts=facts)
    except BaseException as error:
        first=budget.fail(error)
        if not hasattr(first,'metadata_pair_partial'): first.metadata_pair_partial=copy.deepcopy(partial)
        raise first


def consume(name, p):
    require(name in ('controls_consumed_v1.json','measurement_consumed_v1.json'), 'Closed once-only CPU stage marker')
    require(p==check_sources(), 'Original frozen pair protocol before consumption')
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def prepare():
    d=previous(); require(not OUT.exists(), 'Fresh E214 namespace before source freeze')
    old=d.load('final_receipt_v1.json'); old_binding=binding(PREVIOUS/'final_receipt_v1.json')
    require(old_binding['sha256']==PRIOR_FINAL_SHA and old['archive_complete'] is True
        and old['actual_status']=='PASS_CPU_HASH_RESOURCE_DIAGNOSTICS_ONLY', 'Exact completed E213 CPU archive')
    p=d.check_sources(); d.check_history()
    for row in old['artifact_bindings']+old['documentation_bindings']:
        require(binding(ROOT/row['path'])==row, 'Current complete E213 artifacts and documentation before E214')
    previous_artifacts=old['artifact_bindings']+[old_binding]
    require({x.name for x in PREVIOUS.iterdir()}=={Path(r['path']).name for r in previous_artifacts}
        and all(x.is_file() for x in PREVIOUS.iterdir()), 'Exact nineteen file closed E213 archive')
    baseline=d.load('preservation_baseline_v1.json')
    protected={r['binding']['path']:r for r in baseline['protected_snapshots']}
    for row in p['frozen_probe_sources']:
        protected[row['binding']['path']]=row
    for row in previous_artifacts+[binding(ROOT/OLD_RECORD)]:
        captured=snapshot(ROOT/row['path']); require(captured['binding']==row, 'Exact new prior raw protection')
        protected[row['path']]=captured
    sources={row['binding']['path']:row for row in p['frozen_probe_sources']}
    for path in NEW: sources[path]=snapshot(ROOT/path)
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16 << 20,
            'Original source count and aggregate byte limits')
    from assets import development_sampling_identity_plan_v2 as identity
    from assets import development_sampling_export_size_v2 as export
    cases=fresh_cases(); schedule=pair_schedule(); OUT.mkdir()
    publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=[r for r in old['documentation_bindings'] if r['path'] in d.previous().DOCS],
        formal_thesis_body=old['formal_thesis_body']))
    protocol=dict(schema='e214_metadata_pair_cpu_protocol_v1',frozen_probe_sources=[sources[k] for k in sorted(sources)],
        source_snapshot_policy='E213_FROZEN65_PLUS_FOUR_PAIRED_CPU_CANDIDATE_SOURCES',
        source_count_limit=128,source_input_bytes_limit=16 << 20,prior_final_binding=old_binding,
        previous_artifact_bindings=previous_artifacts,measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'],immutable_export_bindings=p['immutable_export_bindings'],
        export_directory=p['export_directory'],control_cases=cases,schedule=schedule,
        pair_components=list(PAIR_COMPONENTS),variants=list(VARIANTS),abba=list(ABBA),blocks=BLOCKS,
        expected_observations=256,expected_observations_per_component_variant=64,
        fixed_cpu_wall_seconds=60,observed_self_rss_limit=512 << 20,cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY',
        cooperative_budget_not_os_watchdog=True,blocking_calls_interruptible=False,
        current_os_cache_controlled=False,compile_cost_in_total_not_component_timer=True,
        candidate_identity_scope=identity.describe(),candidate_export_scope=export.describe(),
        fresh_file_reads_and_first_use_directory_reads_preserved=True,
        metadata_observer_python_seams_changed_not_atomic_snapshot=True,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,
        export_is_immutable_archived_directory_not_live_worker_export=True,
        concurrent_publication_or_stop_measured=False,performance_adoption_automatic=False,
        measurement_attempts_allowed=1,control_attempts_allowed=1,raw_custody_before_after=True,**policy())
    publish('protocol_v1.json',protocol)
    return dict(status='FROZEN_CPU_METADATA_PAIR_NOT_EXECUTED',sources=len(sources),
        controls=6,protected_files=len(protected),measurement_source_files=len(p['measurement_source_rows']),observations=len(schedule))


def reviewed():
    p=check_sources(); r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[]
        and r['protocol_binding']==binding(OUT/'protocol_v1.json')
        and r['frozen_probe_sources']==p['frozen_probe_sources'], 'Independent current frozen paired source review')
    return p


def controls():
    p=reviewed(); before=check_history(); consume('controls_consumed_v1.json',p)
    stream=io.StringIO(); started=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=stream.getvalue().encode('utf8')
    with (OUT/'controls_stderr_v1.txt').open('xb') as out:
        require(out.write(raw)==len(raw), 'Complete exclusive once-only CPU control log'); out.flush(); os.fsync(out.fileno())
    headers=[line.rsplit(' ... ',1) for line in raw.decode('utf8').splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==6 and {r[0] for r in headers}==set(p['control_cases']) and all(r[1]=='ok' for r in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==6 and exact else 'FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        exact_named_headers=exact,elapsed_ns=time.perf_counter_ns()-started,
        protocol_binding=binding(OUT/'protocol_v1.json'),raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),
        history_before=before,history_after=None,terminal_errors=[],**policy())
    for stage,fn in (('sources',check_sources),('history',check_history)):
        try:
            observed=fn()
            if stage=='history': value['history_after']=observed
        except BaseException as error:
            value['status']='FAIL'; value['terminal_errors'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
    publish('control_receipt_v1.json',value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped','history_after')}


def measure():
    p=reviewed(); c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==6 and c['exact_named_headers'] is True
        and c['failures']==c['errors']==c['skipped']==0 and c['terminal_errors']==[]
        and c['protocol_binding']==binding(OUT/'protocol_v1.json')
        and c['raw_log_binding']==binding(ROOT/c['raw_log_binding']['path']), 'Exact six once-only current CPU controls')
    before=check_history(); consume('measurement_consumed_v1.json',p)
    budget=previous().CpuBudget()
    value=dict(status='FAIL_CPU_METADATA_PAIR_DIAGNOSIS',errors=[],observations=[],
        history_before=before,history_after=None,protocol_binding=binding(OUT/'protocol_v1.json'),
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,**policy())
    try:
        budget.check('setup_before')
        from assets import development_sampling_cpu_runtime_v1 as runtime
        from assets import development_sampling_identity_plan_v1 as old_identity
        from assets import development_sampling_identity_plan_v2 as new_identity
        from assets import development_sampling_export_size_v1 as old_export
        from assets import development_sampling_export_size_v2 as new_export
        psutil,receipt=runtime.load_psutil(p['runtime_snapshot']['profile'],p['runtime_snapshot'],root=ROOT)
        value['runtime_load_receipt']=receipt; pid=os.getpid(); value['observer_pid']=pid
        budget.rss_reader=lambda:int(psutil.Process(pid).memory_info().rss)
        plans={'baseline':old_identity.compile_plan(p['measurement_source_rows'],p['runtime_snapshot']['files'],root=ROOT),
               'candidate':new_identity.compile_plan(p['measurement_source_rows'],p['runtime_snapshot']['files'],root=ROOT)}
        value['identity_plan_receipts']={key:plan.receipt() for key,plan in plans.items()}
        directory=ROOT/p['export_directory']; expected_bytes=sum(r['bytes'] for r in p['immutable_export_bindings'])
        def export_pair(module):
            def one():
                total=module.export_bytes(directory)
                require(type(total) is int and total==expected_bytes,'Exact immutable archived export sum')
                return total
            return previous().collect_repeated('export_pair',2,one)
        operations={('identity','baseline'):lambda:old_identity.check_plan(plans['baseline']),
            ('identity','candidate'):lambda:new_identity.check_plan(plans['candidate']),
            ('export_pair','baseline'):lambda:export_pair(old_export),
            ('export_pair','candidate'):lambda:export_pair(new_export)}
        budget.check('setup_after')
        for row in p['schedule']:
            observed=timed_pair(row,operations[(row['component'],row['variant'])],budget)
            value['observations'].append(observed)
            if row['position']==4:
                block=value['observations'][-4:]
                require(all(r['facts']==block[0]['facts'] for r in block),'Equal paired identity receipts or export totals')
        require(len(value['observations'])==256,'Exactly fixed ABBA paired observations')
        budget.check('measurement_returned'); value['status']='PASS_CPU_METADATA_PAIR_DIAGNOSTICS_ONLY'
    except BaseException as error:
        value['errors'].append(dict(stage='cpu_measurement',type=type(error).__name__,message=str(error),
            operation_partial=getattr(error,'metadata_pair_partial',None),component_partial=getattr(error,'cost_component_partial',None)))
    finally:
        value['elapsed_ns']=time.perf_counter_ns()-budget.started; value['observed_peak_self_rss_bytes']=budget.peak_rss
    for stage,fn in (('sources',check_sources),('history',check_history)):
        try:
            observed=fn()
            if stage=='history': value['history_after']=observed
        except BaseException as error:
            value['status']='FAIL_CPU_METADATA_PAIR_DIAGNOSIS'; value['errors'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
    publish('cpu_pair_receipt_v1.json',value)
    return {k:value[k] for k in ('status','elapsed_ns','observed_peak_self_rss_bytes','errors','history_after')}


def archive():
    p=reviewed(); a=load('cpu_pair_receipt_v1.json'); w=load('workbench_check_v1.json')
    for name in ('actual_independent_review_v1.json','outcome_documentation_review_v1.json'):
        r=load(name)
        require(r['status']=='PASS' and r['blocking_findings']==[]
            and r['actual_receipt_binding']==binding(OUT/'cpu_pair_receipt_v1.json')
            and r['protocol_binding']==binding(OUT/'protocol_v1.json'), 'Exact independent saved actual and outcome review')
    outcome=load('outcome_documentation_review_v1.json')
    require(outcome['driver_binding']==binding(Path(__file__)) and outcome['documentation_bindings']==w['documentation_bindings']
        and outcome['workbench_check_binding']==binding(OUT/'workbench_check_v1.json'), 'Independent exact documentation closure')
    require(len(w['documentation_bindings'])==8 and {r['path'] for r in w['documentation_bindings']}==set(previous().previous().DOCS)|{RECORD},
        'Exactly seven mutable indices and R056')
    require(load('controls_consumed_v1.json')['attempt']==load('measurement_consumed_v1.json')['attempt']==1
        and a['automatic_retries']==0 and a['budget_extension'] is False and a['model_calls']==a['native_worker_launches']==0
        and a['scientific_completion'] is False,'One bounded control and measurement, no scientific or native authority')
    for r in w['documentation_bindings']: require(binding(ROOT/r['path'])==r,'Reviewed current documentation raw bytes')
    formal=load('preservation_baseline_v1.json')['formal_thesis_body']; require(binding(ROOT/formal['path'])==formal,'Formal thesis raw bytes remain')
    h=check_history()
    value=dict(status='COMPLETE_CPU_METADATA_PAIR_DIAGNOSTICS_ARCHIVE',archive_complete=True,actual_status=a['status'],
        protocol_binding=binding(OUT/'protocol_v1.json'),frozen_probe_sources=p['frozen_probe_sources'],
        source_peer_review_binding=binding(OUT/'source_peer_review_v1.json'),actual_receipt_binding=binding(OUT/'cpu_pair_receipt_v1.json'),
        actual_independent_review_binding=binding(OUT/'actual_independent_review_v1.json'),
        outcome_documentation_review_binding=binding(OUT/'outcome_documentation_review_v1.json'),
        artifact_bindings=[binding(path) for path in sorted(OUT.iterdir()) if path.is_file()],
        documentation_bindings=w['documentation_bindings'],protected_history_after=h,formal_thesis_body=formal,
        control_tests=6,control_status=load('control_receipt_v1.json')['status'],control_attempts=1,measurement_attempts=1,
        actual_failure_preserved=a['status'].startswith('FAIL'),E212_native_failure_preserved=True,performance_adoption_automatic=False,**policy())
    saved=publish('final_receipt_v1.json',value)
    return dict(status=value['status'],actual_status=a['status'],final_receipt_binding=saved,protected_history_after=h)


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_CPU_METADATA_PAIR',execution_ready=False,native_calls=0,process_launches=0,**policy()))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--measure':measure,'--archive':archive}
    require(len(args)==1 and args[0] in actions,'One explicitly requested CPU stage')
    value=actions[args[0]](); print(json.dumps(value,sort_keys=True))
    return 2 if value['status'].startswith('FAIL') else 0


if __name__=='__main__': raise SystemExit(main())
