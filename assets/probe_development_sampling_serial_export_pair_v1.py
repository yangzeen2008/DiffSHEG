"""E218 explicit one-shot CPU ABBA with fixed serial V1 identity checks.

Only the export-size implementation varies. This diagnostic creates no pool,
threads, native/model/GPU capability, or automatic production adoption.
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
OUT = ROOT/'logs/e218_serial_export_pair_20261012'
PRIOR = ROOT/'logs/e217_metadata_thread_pair_r2_20261012'
RECORD = 'paper-workbench/records/2026-10-12-serial-export-pair.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-metadata-thread-pair.md'
NEW = ['tests/regression/development_sampling_serial_export_pair_v1_checks.py',
       'assets/probe_development_sampling_serial_export_pair_v1.py']
TEST_MODULE = 'tests.regression.development_sampling_serial_export_pair_v1_checks'
SCOPES = ('identity_control', 'export_pair', 'combined_serial_proxy')
ABBA = ('baseline', 'candidate', 'candidate', 'baseline')
BLOCKS = 32
ARTIFACT_NAMES = ('actual_independent_review_v1.json', 'component_source_review_v1.json',
    'control_receipt_v1.json', 'controls_consumed_v1.json', 'controls_stderr_v1.txt',
    'cpu_pair_receipt_v1.json', 'measurement_consumed_v1.json', 'outcome_documentation_review_v1.json',
    'preservation_baseline_v1.json', 'protocol_v1.json', 'root_reconcile_workbench_v1.py',
    'saved_cpu_pair_summary_v1.json', 'source_peer_review_v1.json', 'workbench_check_v1.json',
    'workbench_reconcile_consumed_v1.json', 'workbench_status_v1.json', 'workbench_strict_v1.json',
    'workbench_update_v1.json', 'final_receipt_v1.json')


def require(ok, message):
    if not ok: raise ValueError(message)


def previous():
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_metadata_thread_pair_v2 as d
    return d


def snapshot(path): return previous().snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def reader(): return previous().previous().previous().helpers()[1]
def load(name): return reader().read_json(OUT/name, max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False, production_wired=False, real_native_guard_measured=False,
        native_worker_launches=0, explicit_native_resource_api_calls=0, gpu_queries=0, model_calls=0,
        torch_imported=False, checkpoint_read=False, arrays_decoded=False, optimizer_updates=0,
        sealed_outputs_read=False, scientific_completion=False, full_gradient_scientific_completions='0/2',
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        automatic_retries=0, budget_extension=False, default_execution_changed=False,
        candidate_adoption_automatic=False, pool_instances_created=0, new_threads_created=0,
        threaded_identity_used=False)


def publish(name, value):
    from assets import development_sampling_export_size_v2 as export
    require(type(name) is str and name in ARTIFACT_NAMES, 'Closed E218 artifact name')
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
    b=load('preservation_baseline_v1.json');previous().previous().previous().recheck_snapshots(b['protected_snapshots'])
    require(binding(ROOT/'article/thesis_draft.md')==b['formal_thesis_body'], 'Original formal manuscript unchanged')
    return dict(files=len(b['protected_snapshots']), bytes=sum(r['binding']['bytes'] for r in b['protected_snapshots']),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def check_sources():
    p=load('protocol_v1.json');d=previous();old=d.check_sources()
    d.previous().previous().recheck_snapshots(p['frozen_probe_sources'])
    d.previous().previous().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'], 'Immutable E217 R2 completed archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['previous_artifact_bindings']}, 'Exact nineteen-file E217 R2 archive')
    for row in p['previous_artifact_bindings']:
        require(binding(resolve(row['path']))==row, 'Original E217 R2 artifact bytes unchanged')
    require(p['measurement_source_rows']==old['measurement_source_rows'] and
        p['runtime_snapshot']==old['runtime_snapshot'] and
        p['immutable_export_bindings']==old['immutable_export_bindings'], 'Same original63/runtime8/E215 export declarations')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'], 'Same CPU interpreter raw bytes')
    assert_pure();return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[0]).read_bytes())
    classes=[n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1, 'One fresh serial export control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==6, 'Six distinct current CPU methods')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]


def pair_schedule():
    return [dict(scope=scope, block=block, position=position, variant=variant)
        for block in range(1, BLOCKS+1) for scope in SCOPES for position, variant in enumerate(ABBA, 1)]


def prepare():
    d=previous();require(not OUT.exists(), 'Fresh E218 namespace before freeze')
    p=d.check_sources();history=d.check_history();old=d.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='bb4b07a2635bde11720a42ab64e357349a240ac5c31c73b4112b1242f87ae3d5'
        and old['archive_complete'] is True and old['actual_status']=='PASS_CPU_METADATA_THREAD_PAIR_DIAGNOSTICS_ONLY'
        and old['status']=='COMPLETE_CPU_METADATA_THREAD_PAIR_ARCHIVE', 'Exact archived E217 R2 CPU result')
    require(len(p['frozen_probe_sources'])==73 and len(p['stdlib_reference_snapshots'])==7 and history['files']==526
        and old['protected_history_after']==history and old['source_snapshot']==p['frozen_probe_sources'],
        'Original E217 R2 sources, references and protected history')
    artifacts=old['artifact_bindings']+[final]
    require(len(artifacts)==19 and len({r['path'] for r in artifacts})==19 and
        all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts}, 'Closed nineteen-file R2 namespace')
    require(len(old['documentation_bindings'])==8 and
        sorted(r['path'] for r in old['documentation_bindings'])==sorted(d.previous().previous().DOCS+[OLD_RECORD]),
        'Exact seven indices and R059 before new evidence')
    for row in artifacts+old['documentation_bindings']:
        require(binding(resolve(row['path']))==row, 'Current prior artifacts and documents')
    baseline=d.load('preservation_baseline_v1.json')
    protected={r['binding']['path']:r for r in baseline['protected_snapshots']}
    for row in p['frozen_probe_sources']+p['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    sources={r['binding']['path']:r for r in p['frozen_probe_sources']}
    for name in NEW:sources[name]=snapshot(ROOT/name)
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16 << 20,
        'Original bounded project source count and input bytes')
    from assets import development_sampling_identity_plan_v1 as serial
    from assets import development_sampling_export_size_v3 as export
    cases=fresh_cases();assert_pure();OUT.mkdir()
    preserved=publish('preservation_baseline_v1.json', dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=old['documentation_bindings'], formal_thesis_body=old['formal_thesis_body']))
    protocol=dict(schema='e218_serial_export_pair_cpu_protocol_v1', preservation_baseline_binding=preserved,
        frozen_probe_sources=[sources[k] for k in sorted(sources)], stdlib_reference_snapshots=p['stdlib_reference_snapshots'],
        stdlib_or_ABI_closure_claimed=False, source_count_cap=128, source_input_byte_cap=16 << 20,
        prior_final_binding=final, previous_artifact_bindings=artifacts, measurement_source_rows=p['measurement_source_rows'],
        runtime_snapshot=p['runtime_snapshot'], control_interpreter=p['control_interpreter'],
        immutable_export_bindings=p['immutable_export_bindings'], export_directory=p['export_directory'],
        control_cases=cases, control_attempts_allowed=1, measurement_attempts_allowed=1,
        schedule=pair_schedule(), scopes=list(SCOPES), variants=['baseline', 'candidate'], abba=list(ABBA), blocks=BLOCKS,
        expected_observations=384, baseline_identity='development_sampling_identity_plan_v1',
        candidate_identity='development_sampling_identity_plan_v1', identity_description=serial.describe(),
        baseline_export='development_sampling_export_size_v2', candidate_export=export.describe(),
        identity_control_same_implementation_for_both_variants=True, operation_order=['identity', 'export', 'export'],
        serial_fail_fast_preserved=True, cross_file_identity_read_order_preserved=True,
        export_read_order_preserved_for_ordinary_CPython_paths=True, metadata_cached_across_passes=False,
        cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY', fixed_cpu_wall_seconds=60, cooperative_budget_not_OS_watchdog=True,
        budget_checked_only_main_thread_at_operation_boundaries=True, metadata_calls_interruptible_deadline=False,
        setup_cost_separately_saved_and_in_total_budget=True, observed_self_RSS_bytes=None, RSS_cap_enforced=False,
        returned_fact_validation_in_component_timer=True,
        component_timer_scope='CLOSED_SERIAL_WRAPPER_INCLUDING_RETURNED_FACT_VALIDATION',
        direct_timing_comparison_with_E217_intervals_claimed=False, pure_os_stat_cost_measured=False,
        identity_control_usage='UNCHANGED_IMPLEMENTATION_NOISE_OBSERVATION_ONLY',
        identity_control_used_to_correct_other_scopes=False, slow_blocks_deleted=False,
        current_OS_cache_controlled=False, no_extra_metadata_warmup=True, preflight_source_custody_reads_metadata=True,
        combined_serial_proxy_contains_identity_and_two_exports=True,
        combined_serial_proxy_excludes_QPC_STOP_Job_process_RSS=True, archived_export_is_not_live_worker_publication=True,
        unknown_operation_facts_veto_complete_sample=True, **policy())
    publish('protocol_v1.json', protocol)
    return dict(status='FROZEN_CPU_SERIAL_EXPORT_PAIR_NOT_EXECUTED', sources=len(sources),
        protected_files=len(protected), controls=6, observations=384)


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
    exact=len(headers)==6 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==6 and exact else 'FAIL',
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


def execute_export_pair(export_bytes, export_directory):
    require(callable(export_bytes), 'Explicit serial export callback')
    completed=[]
    try:
        for unused in range(2):completed.append(export_bytes(export_directory))
        return dict(bytes=completed)
    except BaseException as error:
        error.pair_export_partial=dict(completed=completed);raise


def execute_operation(scope, variant, *, identity, export_pair):
    require(scope in SCOPES and variant in ('baseline', 'candidate') and callable(identity) and callable(export_pair),
        'Explicit declared serial operation callbacks')
    if scope=='identity_control':return identity(variant)
    if scope=='export_pair':return export_pair(variant)
    completed={}
    try:
        completed['identity']=identity(variant);completed['export_pair']=export_pair(variant);return completed
    except BaseException as error:
        error.pair_combined_partial=completed;raise


def validate_operation_facts(scope, facts):
    if scope=='combined_serial_proxy':
        require(type(facts) is dict and set(facts)=={'identity', 'export_pair'}, 'Known closed serial combination facts')
        validate_operation_facts('identity_control', facts['identity']);validate_operation_facts('export_pair', facts['export_pair']);return
    if scope=='export_pair':
        require(type(facts) is dict and set(facts)=={'bytes'} and type(facts['bytes']) is list and len(facts['bytes'])==2
            and all(type(x) is int and x>=0 for x in facts['bytes']), 'Known two serial export sizes');return
    require(scope=='identity_control' and type(facts) is dict and set(facts)=={
        'status', 'source_files', 'runtime_files', 'directory_lstat_calls', 'file_lstat_calls', 'total_lstat_calls',
        'declared_source_bytes', 'source_identity_fields', 'runtime_identity_fields', 'directory_cache_scope',
        'raw_sha256_verified', 'metadata_only', 'actual_authority', 'execution_ready'}, 'Known complete serial identity facts')
    require(all(type(facts[k]) is int for k in ('source_files', 'runtime_files', 'directory_lstat_calls',
        'file_lstat_calls', 'total_lstat_calls', 'declared_source_bytes')) and 1<=facts['source_files']<=128
        and facts['runtime_files']==8 and facts['directory_lstat_calls']>0
        and facts['file_lstat_calls']==2*(facts['source_files']+8)
        and facts['total_lstat_calls']==facts['directory_lstat_calls']+facts['file_lstat_calls']
        and 0<=facts['declared_source_bytes']<=16 << 20, 'Original serial identity counts and declaration bounds')
    require(facts['status']=='PASS_METADATA_IDENTITIES_ONLY' and facts['source_identity_fields']==
        ['device', 'inode', 'size', 'mtime_ns', 'ctime_ns'] and facts['runtime_identity_fields']==
        ['device', 'inode', 'size', 'mtime_ns'] and facts['directory_cache_scope']=='CURRENT_PASS_ONLY'
        and facts['raw_sha256_verified'] is False and facts['metadata_only'] is True
        and facts['actual_authority'] is False and facts['execution_ready'] is False, 'Original metadata-only identity authority')


def timed_pair(row, operation, budget):
    partial=dict(schedule=row, entered=False, operation_returned=False, elapsed_ns=None, facts=None)
    try:
        require(type(row) is dict and set(row)=={'scope', 'block', 'position', 'variant'} and row['scope'] in SCOPES
            and type(row['block']) is int and 1<=row['block']<=BLOCKS and type(row['position']) is int
            and 1<=row['position']<=4 and row['variant']==ABBA[row['position']-1] and callable(operation), 'One declared ABBA operation')
        budget.check('pair_before');started=budget.timer();partial['entered']=True
        require(type(started) is int and started>=budget.last, 'Ordered CPU operation start sample')
        facts=operation();partial.update(operation_returned=True, facts=facts);validate_operation_facts(row['scope'], facts)
        end=budget.timer();require(type(end) is int and end>=started, 'Ordered CPU operation end sample')
        partial['elapsed_ns']=end-started;budget.check('pair_after')
        return dict(row, elapsed_ns=partial['elapsed_ns'], facts=facts)
    except BaseException as error:
        if not hasattr(error, 'pair_operation_partial'):error.pair_operation_partial=partial
        raise


def measure():
    p=reviewed();c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==6 and c['failures']==c['errors']==c['skipped']==0 and c['exact_named_headers']
        and c['protocol_binding']==binding(OUT/'protocol_v1.json') and c['raw_log_binding']==binding(resolve(c['raw_log_binding']['path'])),
        'Six current CPU controls and original raw log')
    before=check_history();consume('measurement_consumed_v1.json');budget=CpuBudget()
    value=dict(status='FAIL_CPU_SERIAL_EXPORT_PAIR', protocol_binding=binding(OUT/'protocol_v1.json'),
        observations=[], errors=[], history_before=before, history_after=None, **policy())
    def remember(stage, error):
        try:message=str(error)[:1024]
        except BaseException:message='<exception message unavailable>'
        value['errors'].append(dict(stage=stage, type=type(error).__name__, message=message,
            operation_partial=getattr(error, 'pair_operation_partial', None), export_partial=getattr(error, 'pair_export_partial', None),
            combined_partial=getattr(error, 'pair_combined_partial', None)))
    try:
        from assets import development_sampling_identity_plan_v1 as serial
        from assets import development_sampling_export_size_v2 as old_export
        from assets import development_sampling_export_size_v3 as new_export
        budget.check('setup_before');setup=time.perf_counter_ns()
        plans={v:serial.compile_plan(p['measurement_source_rows'], p['runtime_snapshot']['files'], root=ROOT)
            for v in ('baseline', 'candidate')}
        value['setup_elapsed_ns']=time.perf_counter_ns()-setup;budget.check('setup_after')
        export_dir=resolve(p['export_directory'])
        def identity(variant):return serial.check_plan(plans[variant])
        def exports(variant):return execute_export_pair(
            (old_export if variant=='baseline' else new_export).export_bytes, export_dir)
        for row in p['schedule']:
            value['observations'].append(timed_pair(row, lambda row=row:execute_operation(
                row['scope'], row['variant'], identity=identity, export_pair=exports), budget))
        budget.check('all_pairs_complete');value['status']='PASS_CPU_SERIAL_EXPORT_PAIR_DIAGNOSTICS_ONLY'
    except BaseException as error:remember('measurement', error)
    finally:
        try:budget.check('final_cpu_scope');value['total_cpu_elapsed_ns']=budget.last-budget.started
        except BaseException as error:remember('final_cpu_budget', error);value['status']='FAIL_CPU_SERIAL_EXPORT_PAIR'
    for stage, fn in (('sources', check_sources), ('history', check_history), ('pure', assert_pure)):
        try:
            result=fn()
            if stage=='history':value['history_after']=result
        except BaseException as error:remember(stage, error);value['status']='FAIL_CPU_SERIAL_EXPORT_PAIR'
    publish('cpu_pair_receipt_v1.json', value)
    return dict(status=value['status'], observations=len(value['observations']), errors=value['errors'],
        total_cpu_elapsed_ns=value.get('total_cpu_elapsed_ns'))


def archive():
    p=check_sources();h=check_history();a=load('cpu_pair_receipt_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==binding(OUT/'cpu_pair_receipt_v1.json')
        and r['protocol_binding']==binding(OUT/'protocol_v1.json'), 'Independent actual raw result review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['actual_outcome_binding']==binding(OUT/'cpu_pair_receipt_v1.json')
        and dr['protocol_binding']==binding(OUT/'protocol_v1.json') and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json')
        and dr['driver_binding']==binding(ROOT/NEW[1]), 'Current documentation review raw bindings')
    require(len(w['documentation_bindings'])==8 and sorted(r['path'] for r in w['documentation_bindings'])==
        sorted(previous().previous().previous().DOCS+[RECORD]), 'Seven exact indices and R060')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row, 'Current exact documentation')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==
        set(ARTIFACT_NAMES)-{'final_receipt_v1.json'}, 'Closed eighteen artifacts before exclusive nineteenth final receipt')
    artifacts=[binding(x) for x in sorted(OUT.iterdir())]
    return publish('final_receipt_v1.json', dict(status='COMPLETE_CPU_SERIAL_EXPORT_PAIR_ARCHIVE', archive_complete=True,
        actual_status=a['status'], actual_outcome_binding=binding(OUT/'cpu_pair_receipt_v1.json'),
        protocol_binding=binding(OUT/'protocol_v1.json'), source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=artifacts, documentation_bindings=w['documentation_bindings'], protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'], **policy()))


def main():
    args=sys.argv[1:]
    if args in ([], ['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_THREADS', **policy())));return 0
    actions={'--prepare':prepare, '--controls':controls, '--measure':measure, '--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result, sort_keys=True));return 1 if result.get('status', '').startswith('FAIL') else 0


if __name__=='__main__':raise SystemExit(main())
