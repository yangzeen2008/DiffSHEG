"""E217 explicit one-shot CPU ABBA for fresh metadata implementation candidates.

Threads change cross-file observation order. No candidate is wired to native
initialization, GPU, model, training or default inference by this diagnostic.
"""
from pathlib import Path
import ast
import io
import json
import os
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e217_metadata_thread_pair_r2_20261012'
REJECTED = ROOT/'logs/e217_metadata_thread_pair_20261012'
PRIOR = ROOT/'logs/e216_checkpoint_cpu_20261012'
RECORD = 'paper-workbench/records/2026-10-12-metadata-thread-pair.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-checkpoint-cpu-decomposition.md'
NEW = ['assets/development_sampling_identity_threaded_v2.py',
       'assets/development_sampling_export_size_v3.py',
       'tests/regression/development_sampling_metadata_thread_pair_v2_checks.py',
       'assets/probe_development_sampling_metadata_thread_pair_v2.py']
TEST_MODULE = 'tests.regression.development_sampling_metadata_thread_pair_v2_checks'
SCOPES = ('identity', 'export_pair', 'combined_proxy')
ABBA = ('baseline', 'candidate', 'candidate', 'baseline')
BLOCKS = 32


def require(ok, message):
    if not ok: raise ValueError(message)


def previous():
    if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
    from assets import probe_development_sampling_checkpoint_cpu_v1 as d
    return d


def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def load(name): return previous().previous().helpers()[1].read_json(OUT/name,max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False,production_wired=False,real_native_guard_measured=False,
        native_worker_launches=0,explicit_native_resource_api_calls=0,gpu_queries=0,model_calls=0,
        torch_imported=False,checkpoint_read=False,arrays_decoded=False,optimizer_updates=0,
        sealed_outputs_read=False,scientific_completion=False,full_gradient_scientific_completions='0/2',
        quality='NOT_EVALUATED',formal_margin='NOT_SET',training_admission='NO_GO',
        automatic_retries=0,budget_extension=False,default_execution_changed=False,
        candidate_adoption_automatic=False)


def publish(name,value):
    from assets import development_sampling_export_size_v2 as export
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20)<=32 << 20,
        'Bounded CPU evidence and final reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete exclusive evidence');stream.flush();os.fsync(stream.fileno())
    return binding(OUT/name)


def assert_pure():
    require(not any(n=='torch' or n.startswith('torch.') or n=='numpy' or n.startswith('numpy.') or
        n=='psutil' or n.startswith('psutil.') for n in sys.modules),'No framework or process library imported')


def check_history():
    p=load('protocol_v1.json')
    require(binding(OUT/'preservation_baseline_v1.json')==p['preservation_baseline_binding'],'Protocol-bound history baseline')
    b=load('preservation_baseline_v1.json');previous().previous().recheck_snapshots(b['protected_snapshots'])
    require(binding(ROOT/'article/thesis_draft.md')==b['formal_thesis_body'],'Original formal manuscript unchanged')
    return dict(files=len(b['protected_snapshots']),bytes=sum(r['binding']['bytes'] for r in b['protected_snapshots']),
        raw_sha256_unchanged=True,identity_five_fields_unchanged=True)


def check_rejected(p):
    declared=p['rejected_source_archive']
    require(all(x.is_file() for x in REJECTED.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in REJECTED.iterdir()}=={r['path'] for r in declared},
        'Exact source-rejected unexecuted R1 closed archive')
    for row in declared:require(binding(resolve(row['path']))==row,'Original source-rejected R1 bytes unchanged')


def check_sources():
    p=load('protocol_v1.json');check_rejected(p);d=previous();old=d.check_sources()
    d.previous().recheck_snapshots(p['frozen_probe_sources']);d.previous().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'],'Immutable E216 completed archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['previous_artifact_bindings']},'Exact twenty-file E216 closed archive')
    require(p['measurement_source_rows']==old['measurement_source_rows'] and
        p['runtime_snapshot']==old['runtime_snapshot'] and
        p['immutable_export_bindings']==old['immutable_export_bindings'],'Same original63/runtime8/E215 export declarations')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'],'Same CPU interpreter raw bytes')
    assert_pure();return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[2]).read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and
        any(isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest'
            and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1,'One fresh metadata pair control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==8,'Eight distinct current CPU methods')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]


def pair_schedule():
    return [dict(scope=scope,block=block,position=position,variant=variant)
        for block in range(1,BLOCKS+1) for scope in SCOPES for position,variant in enumerate(ABBA,1)]


def prepare():
    d=previous();require(not OUT.exists(),'Fresh E217 namespace before freeze')
    p=d.check_sources();d.check_history();old=d.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='8acf15c3a3f73749774773e33fd5c77c7092fba5924d3dbc69f26a55453e0efe'
        and old['archive_complete'] and old['actual_status']=='PASS_CPU_CHECKPOINT_DIAGNOSTICS_ONLY',
        'Exact archived E216 CPU result, never GPU or model authority')
    artifacts=old['artifact_bindings']+[final]
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts},'Closed E216 flat namespace')
    for row in artifacts+old['documentation_bindings']:require(binding(resolve(row['path']))==row,'Current prior artifacts/documents')
    prior_reader=d.previous().helpers()[1]
    rejected_final=prior_reader.read_json(REJECTED/'final_receipt_v1.json',max_bytes=4 << 20)
    rejected_protocol=prior_reader.read_json(REJECTED/'protocol_v1.json',max_bytes=4 << 20)
    require(binding(REJECTED/'final_receipt_v1.json')['sha256']=='0e62d3b305469ea87131319efeb1b29c43b385c34fb07bbafb7cd20dd9ffd42c'
        and rejected_final['status']=='CLOSED_BEFORE_EXECUTION_SOURCE_REVIEW_REJECTED'
        and rejected_final['controls_executed']==0 and rejected_final['measurement_observations']==0
        and rejected_final['archive_closed'] is True,'R1 terminated before every execution stage')
    rejected_artifacts=rejected_final['artifact_bindings']+[binding(REJECTED/'final_receipt_v1.json')]
    require(all(x.is_file() for x in REJECTED.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in REJECTED.iterdir()}=={r['path'] for r in rejected_artifacts},
        'Source-rejected R1 exact closed namespace')
    for row in rejected_artifacts:require(binding(resolve(row['path']))==row,'Closed R1 evidence raw bytes')
    d.previous().recheck_snapshots(rejected_protocol['frozen_probe_sources'])
    baseline=d.load('preservation_baseline_v1.json')
    protected={r['binding']['path']:r for r in baseline['protected_snapshots']}
    for row in p['frozen_probe_sources']+p['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in rejected_protocol['frozen_probe_sources']:protected[row['binding']['path']]=row
    for row in artifacts+rejected_artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    sources={r['binding']['path']:r for r in p['frozen_probe_sources']}
    for row in rejected_protocol['frozen_probe_sources']:sources[row['binding']['path']]=row
    for name in NEW:sources[name]=snapshot(ROOT/name)
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16 << 20,
        'Original bounded project source count and input bytes')
    import pathlib,threading,concurrent.futures.thread,concurrent.futures._base
    refs={r['binding']['path']:r for r in p['stdlib_reference_snapshots']}
    for module in (pathlib,os,threading,concurrent.futures.thread,concurrent.futures._base):
        row=snapshot(Path(module.__file__));refs[row['binding']['path']]=row
    from assets import development_sampling_identity_threaded_v2 as threaded
    from assets import development_sampling_export_size_v3 as export
    cases=fresh_cases();assert_pure();OUT.mkdir()
    preserved=publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=old['documentation_bindings'],formal_thesis_body=old['formal_thesis_body']))
    protocol=dict(schema='e217_metadata_thread_pair_cpu_protocol_r2',rejected_source_archive=rejected_artifacts,
        rejected_source_review_binding=binding(REJECTED/'source_peer_review_v1.json'),preservation_baseline_binding=preserved,
        frozen_probe_sources=[sources[k] for k in sorted(sources)],stdlib_reference_snapshots=[refs[k] for k in sorted(refs)],
        stdlib_or_ABI_closure_claimed=False,source_count_cap=128,source_input_byte_cap=16 << 20,
        prior_final_binding=final,previous_artifact_bindings=artifacts,measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'],control_interpreter=p['control_interpreter'],
        immutable_export_bindings=p['immutable_export_bindings'],export_directory=d.PRIOR.relative_to(ROOT).as_posix(),
        control_cases=cases,control_attempts_allowed=1,measurement_attempts_allowed=1,
        schedule=pair_schedule(),scopes=list(SCOPES),variants=['baseline','candidate'],abba=list(ABBA),blocks=BLOCKS,
        expected_observations=384,baseline_identity='development_sampling_identity_plan_v1',
        baseline_export='development_sampling_export_size_v2',candidate_identity=threaded.describe(),candidate_export=export.describe(),
        candidate_max_workers=4,candidate_batch_size=4,directory_barrier_preserved=True,
        submit_failure_unreturned_task_may_be_enqueued=True,submit_failure_counts_and_drain_unknown=True,
        submit_failure_pool_poisoned_until_owned_shutdown=True,
        unproven_batch_completion_poisoned_until_owned_shutdown=True,
        returned_future_drain_is_not_whole_queue_custody=True,
        success_per_file_two_fresh_reads_preserved=True,cross_file_read_order_equivalent=False,
        serial_fail_fast_equivalent=False,parallel_failure_selection='ORIGINAL_LOGICAL_ORDINAL_AFTER_BATCH_DRAIN',
        speculative_later_files_in_current_batch_may_be_observed=True,metadata_cached_across_passes=False,
        cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY',fixed_cpu_wall_seconds=60,cooperative_budget_not_OS_watchdog=True,
        budget_checked_only_main_thread_at_operation_boundaries=True,join_and_shutdown_interruptible=False,
        candidate_submit_join_and_aggregation_in_component_timer=True,candidate_lazy_thread_start_in_first_component_timer=False,
        pool_constructor_prestarts_four_threads_using_no_file_readiness_tasks=True,
        pool_constructor_and_shutdown_costs_separately_saved_and_in_total_budget=True,
        observed_self_RSS_bytes=None,RSS_cap_enforced=False,current_OS_cache_controlled=False,
        no_extra_metadata_warmup=True,preflight_source_custody_reads_metadata=True,
        combined_proxy_contains_identity_and_two_exports=True,combined_proxy_excludes_QPC_STOP_Job_process_RSS=True,
        archived_export_is_not_live_worker_publication=True,**policy())
    publish('protocol_v1.json',protocol)
    return dict(status='FROZEN_CPU_METADATA_THREAD_PAIR_NOT_EXECUTED',sources=len(sources),protected_files=len(protected),controls=8,observations=384)


def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and
        r['protocol_binding']==binding(OUT/'protocol_v1.json') and r['frozen_probe_sources']==p['frozen_probe_sources'],
        'Independent current frozen source review before one-shot stages')
    return p


def consume(name):
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed();before=check_history();consume('controls_consumed_v1.json')
    output=io.StringIO();started=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=output.getvalue().encode()
    with (OUT/'controls_stderr_v1.txt').open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete once-only control log');stream.flush();os.fsync(stream.fileno())
    headers=[line.rsplit(' ... ',1) for line in output.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==8 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==8 and exact else 'FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        exact_named_headers=exact,elapsed_ns=time.perf_counter_ns()-started,protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),history_before=before,history_after=check_history(),**policy())
    check_sources();publish('control_receipt_v1.json',value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped')}


class CpuBudget:
    def __init__(self):
        self.timer=time.perf_counter_ns
        self.started=self.last=self.timer();self.deadline=self.started+60*1000000000
    def check(self,label):
        now=self.timer();require(self.last<=now<self.deadline,'Fixed CPU deadline/nonregressing clock: '+label)
        self.last=now


def timed_pair(row,operation,budget):
    partial=dict(schedule=row,entered=False,operation_returned=False,elapsed_ns=None,facts=None)
    try:
        require(type(row) is dict and set(row)=={'scope','block','position','variant'} and row['scope'] in SCOPES
            and type(row['block']) is int and 1<=row['block']<=BLOCKS
            and type(row['position']) is int and 1<=row['position']<=4 and row['variant']==ABBA[row['position']-1]
            and callable(operation),'One declared ABBA operation')
        budget.check('pair_before');started=budget.timer();partial['entered']=True
        require(type(started) is int and started>=budget.last,'Ordered CPU operation start sample')
        facts=operation();partial.update(operation_returned=True,facts=facts)
        end=budget.timer();require(type(end) is int and end>=started,'Ordered CPU operation end sample')
        partial['elapsed_ns']=end-started;budget.check('pair_after')
        return dict(row,elapsed_ns=partial['elapsed_ns'],facts=facts)
    except BaseException as error:
        if not hasattr(error,'pair_operation_partial'):error.pair_operation_partial=partial
        raise


def measure():
    p=reviewed();c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==8 and c['failures']==c['errors']==c['skipped']==0 and c['exact_named_headers']
        and c['protocol_binding']==binding(OUT/'protocol_v1.json') and c['raw_log_binding']==binding(resolve(c['raw_log_binding']['path'])),
        'Eight current CPU controls and original raw log')
    before=check_history();consume('measurement_consumed_v1.json');budget=CpuBudget();pool=None
    value=dict(status='FAIL_CPU_METADATA_THREAD_PAIR',protocol_binding=binding(OUT/'protocol_v1.json'),
        observations=[],errors=[],history_before=before,history_after=None,pool_before_close=None,pool_after_close=None,**policy())
    def remember(stage,error):
        try:message=str(error)[:1024]
        except BaseException:message='<exception message unavailable>'
        value['errors'].append(dict(stage=stage,type=type(error).__name__,message=message,
            operation_partial=getattr(error,'pair_operation_partial',None),identity_partial=getattr(error,'identity_threaded_partial',None),
            pool_initialization_partial=getattr(error,'file_pool_initialization_partial',None),
            pool_cleanup_partial=getattr(error,'identity_threaded_pool_partial',None),
            export_partial=getattr(error,'pair_export_partial',None),combined_partial=getattr(error,'pair_combined_partial',None)))
    try:
        from assets import development_sampling_identity_plan_v1 as serial
        from assets import development_sampling_identity_threaded_v2 as threaded
        from assets import development_sampling_export_size_v2 as old_export
        from assets import development_sampling_export_size_v3 as new_export
        budget.check('setup_before');setup=time.perf_counter_ns()
        plans={v:serial.compile_plan(p['measurement_source_rows'],p['runtime_snapshot']['files'],root=ROOT)
            for v in ('baseline','candidate')}
        pool=threaded.FilePool(max_workers=4)
        value['setup_elapsed_ns']=time.perf_counter_ns()-setup;budget.check('setup_after')
        export_dir=resolve(p['export_directory'])
        def identity(variant):
            return serial.check_plan(plans[variant]) if variant=='baseline' else threaded.check_plan(plans[variant],pool=pool)
        def exports(variant):
            completed=[];module=old_export if variant=='baseline' else new_export
            try:
                for unused in range(2):completed.append(module.export_bytes(export_dir))
                return dict(bytes=completed)
            except BaseException as error:error.pair_export_partial=dict(completed=completed);raise
        def operation(scope,variant):
            if scope=='identity':return identity(variant)
            if scope=='export_pair':return exports(variant)
            completed={}
            try:
                completed['identity']=identity(variant);completed['export_pair']=exports(variant);return completed
            except BaseException as error:error.pair_combined_partial=completed;raise
        for row in p['schedule']:
            value['observations'].append(timed_pair(row,lambda row=row:operation(row['scope'],row['variant']),budget))
        budget.check('all_pairs_complete');value['status']='PASS_CPU_METADATA_THREAD_PAIR_DIAGNOSTICS_ONLY'
    except BaseException as error:remember('measurement',error)
    finally:
        if pool is not None:
            try:value['pool_before_close']=pool.receipt()
            except BaseException as error:remember('pool_before_cleanup_receipt',error);value['status']='FAIL_CPU_METADATA_THREAD_PAIR'
            closing=time.perf_counter_ns()
            try:pool.close()
            except BaseException as error:remember('pool_cleanup',error);value['status']='FAIL_CPU_METADATA_THREAD_PAIR'
            value['pool_close_elapsed_ns']=time.perf_counter_ns()-closing
            try:
                value['pool_after_close']=pool.receipt()
                observed=value['pool_after_close']
                require(observed['closed'] is True and observed['close_attempted'] is True
                    and observed['shutdown_returned'] is True and observed['threads_alive']==0
                    and observed['pass_active'] is False and observed['close_failure'] is None
                    and observed['final_custody_closed'] is True and observed['close_required'] is False,
                    'Owned thread shutdown returned with no live threads or active identity pass')
            except BaseException as error:remember('pool_cleanup_validation',error);value['status']='FAIL_CPU_METADATA_THREAD_PAIR'
        try:budget.check('including_pool_cleanup');value['total_cpu_elapsed_ns']=budget.last-budget.started
        except BaseException as error:remember('final_cpu_budget',error);value['status']='FAIL_CPU_METADATA_THREAD_PAIR'
    for stage,fn in (('sources',check_sources),('history',check_history),('pure',assert_pure)):
        try:
            result=fn()
            if stage=='history':value['history_after']=result
        except BaseException as error:remember(stage,error);value['status']='FAIL_CPU_METADATA_THREAD_PAIR'
    publish('cpu_pair_receipt_v1.json',value)
    return dict(status=value['status'],observations=len(value['observations']),errors=value['errors'],
        total_cpu_elapsed_ns=value.get('total_cpu_elapsed_ns'),pool_after_close=value['pool_after_close'])


def archive():
    p=check_sources();h=check_history();a=load('cpu_pair_receipt_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==binding(OUT/'cpu_pair_receipt_v1.json')
        and r['protocol_binding']==binding(OUT/'protocol_v1.json'),'Independent actual raw result review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['actual_outcome_binding']==binding(OUT/'cpu_pair_receipt_v1.json')
        and dr['protocol_binding']==binding(OUT/'protocol_v1.json') and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json')
        and dr['driver_binding']==binding(ROOT/NEW[3]),'Current documentation review raw bindings')
    require(len(w['documentation_bindings'])==8 and sorted(r['path'] for r in w['documentation_bindings'])==
        sorted(previous().previous().DOCS+[RECORD]),'Seven exact indices and R059')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row,'Current exact documentation')
    artifacts=[binding(x) for x in sorted(OUT.iterdir()) if x.is_file()]
    return publish('final_receipt_v1.json',dict(status='COMPLETE_CPU_METADATA_THREAD_PAIR_ARCHIVE',archive_complete=True,
        actual_status=a['status'],actual_outcome_binding=binding(OUT/'cpu_pair_receipt_v1.json'),
        protocol_binding=binding(OUT/'protocol_v1.json'),source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=artifacts,documentation_bindings=w['documentation_bindings'],protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'],**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_THREADS',**policy())));return 0
    actions={'--prepare':prepare,'--controls':controls,'--measure':measure,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result,sort_keys=True));return 1 if result.get('status','').startswith('FAIL') else 0


if __name__=='__main__':raise SystemExit(main())
