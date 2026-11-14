"""E213 explicit CPU cost diagnosis and unwired phase plan; no model authority."""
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
OUT = ROOT/'logs/e213_hash_resource_cpu_20261012'
PREVIOUS = ROOT/'logs/e212_hash_guard_model_init_20261012'
RECORD = 'paper-workbench/records/2026-10-12-hash-resource-cpu.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-hash-guard-model-init.md'
NEW = ['assets/development_sampling_model_init_phase_plan_v1.py',
       'assets/probe_development_sampling_hash_resource_cost_v1.py',
       'tests/regression/development_sampling_hash_resource_cost_v1_checks.py']
REFERENCE = 'assets/probe_development_sampling_guard_fastpath_v1.py'
TEST_MODULE = 'tests.regression.development_sampling_hash_resource_cost_v1_checks'
TEST_CLASS = 'HashResourceCostChecks'
SCOPES = ('clock_triplet', 'identity', 'process_pair', 'export_pair', 'combined')
ITERATIONS = 64
WALL_SECONDS = 60
RSS_BYTES = 512 << 20
PRIOR_FINAL_SHA = 'ad3dfa202b3fc3dbf94db9224c12cffbccca22e9a2ddc04bf30b8ac280b1f205'


class CostError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise CostError(message)


def previous():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_native_model_init_v9 as d
    return d


def snapshot(path): return previous().capture_snapshot(path)
def binding(path): return snapshot(path)['binding']
def load(name): return json.loads((OUT/name).read_bytes())


def publish(name, value):
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'))+'\n').encode('utf8')
    from assets import development_sampling_export_size_v1 as export
    require(len(raw) <= 4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20) <= 32 << 20,
            'Fixed CPU evidence export cap and reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive saved CPU evidence')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def check_history():
    baseline = load('preservation_baseline_v1.json')
    for row in baseline['protected_snapshots']:
        require(snapshot(ROOT/row['binding']['path']) == row, 'Historical raw bytes and five physical fields')
    rows = baseline['protected_snapshots']
    return dict(files=len(rows), bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True, scientific_arrays_decoded=False)


def check_sources():
    p = load('protocol_v1.json')
    for row in p['frozen_probe_sources']:
        require(snapshot(ROOT/row['binding']['path']) == row, 'Frozen CPU source/reference bytes and five physical fields')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    require(runtime.recheck_runtime(p['runtime_snapshot']), 'Original eight runtime raw bytes and four identity fields')
    require(binding(PREVIOUS/'final_receipt_v1.json') == p['prior_final_binding'], 'E212 terminal archive remains unchanged')
    require(p['measurement_source_rows'] == json.loads((PREVIOUS/'protocol_v1.json').read_bytes())['sources'],
            'Measure E212 current61 declarations, not the new diagnostic source count')
    require({path.name for path in PREVIOUS.iterdir() if path.is_file()} ==
        {Path(row['path']).name for row in p['immutable_export_bindings']},
        'Exact immutable E212 file namespace, including unexpected zero-byte files')
    require(all(path.is_file() for path in PREVIOUS.iterdir()), 'No added subdirectories in flat E212 archive')
    return p


def fresh_cases():
    tree = ast.parse((ROOT/NEW[2]).read_bytes())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == TEST_CLASS]
    require(len(classes) == 1, 'One fixed fresh CPU control class')
    names = sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names) == len(set(names)) == 6, 'Exactly six distinct current CPU controls')
    return [n+' ('+TEST_MODULE+'.'+TEST_CLASS+')' for n in names]


def prepare():
    d = previous(); require(not OUT.exists(), 'Fresh E213 namespace before freeze')
    old = json.loads((PREVIOUS/'final_receipt_v1.json').read_bytes())
    old_binding = binding(PREVIOUS/'final_receipt_v1.json')
    require(old_binding['sha256'] == PRIOR_FINAL_SHA and old['archive_complete'] is True
        and old['actual_status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and old['forward_calls'] is None, 'Exact immutable E212 failed attempt and unknown terminal')
    p = d.check_sources(); d.check_history()
    for row in old['artifact_bindings']+old['documentation_bindings']:
        require(binding(ROOT/row['path']) == row, 'Complete E212 archive and current documentation before new freeze')
    require({path.name for path in PREVIOUS.iterdir() if path.is_file()} ==
        {Path(row['path']).name for row in old['artifact_bindings']}|{'final_receipt_v1.json'},
        'Exact E212 closed artifact namespace')
    baseline = json.loads((PREVIOUS/'preservation_baseline_v1.json').read_bytes())
    protected = {r['binding']['path']:r for r in baseline['protected_snapshots']}
    for row in p['sources']:
        protected[row['binding']['path']] = row
    for row in old['artifact_bindings']+[old_binding, binding(ROOT/OLD_RECORD), binding(ROOT/REFERENCE)]:
        captured = snapshot(ROOT/row['path']); require(captured['binding'] == row, 'Exact added previous raw protection')
        protected[row['path']] = captured
    sources = {row['binding']['path']:row for row in p['sources']}
    for path in NEW+[REFERENCE]: sources[path] = snapshot(ROOT/path)
    require(len(sources)<=128 and sum(row['binding']['bytes'] for row in sources.values())<=16 << 20,
            'Original bounded source-count and source-input caps')
    from assets import development_sampling_model_init_phase_plan_v1 as phase
    phase_plan = phase.describe()
    cases = fresh_cases(); OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=[row for row in old['documentation_bindings'] if row['path'] in d.DOCS],
        formal_thesis_body=old['formal_thesis_body']))
    protocol = dict(schema='e213_hash_resource_cpu_protocol_v1', frozen_probe_sources=[sources[k] for k in sorted(sources)],
        source_snapshot_policy='E212_FROZEN61_PLUS_THREE_CURRENT_CPU_SOURCES_AND_ONE_RAW_REFERENCE',
        source_count_limit=128,source_input_bytes_limit=16 << 20,
        measurement_source_rows=p['sources'], runtime_snapshot=p['runtime_snapshot'], prior_final_binding=old_binding,
        query_ledger_reference=snapshot(ROOT/REFERENCE), export_directory=PREVIOUS.relative_to(ROOT).as_posix(),
        immutable_export_bindings=old['artifact_bindings']+[old_binding], control_cases=cases,
        phase_plan=phase_plan, phase_plan_connected_to_native=False, fixed_iterations_per_scope=ITERATIONS,
        scopes=list(SCOPES), iteration_order='ROUND_ROBIN_CLOCK_IDENTITY_PROCESS_PAIR_EXPORT_PAIR_COMBINED',
        fixed_cpu_wall_seconds=WALL_SECONDS, observed_self_rss_limit=RSS_BYTES,
        cpu_limits_cooperative_not_os_watchdog=True, blocking_calls_interruptible=False,
        cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY', current_os_cache_controlled=False,
        query_pid_scope='CURRENT_SELF_TWICE_NOT_ORIGINAL_OWNER_WORKER', query_access=0x1000,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,
        standalone_clock_is_current_local_domain_not_original_owned_TTL=True,
        combined_scope_is_component_proxy_not_original_full_gate_or_original_order=True,
        minimum_original_gate_static_counts=dict(clock_samples=3,process_observations=2,export_passes=2,STOP_checks=2),
        concurrent_publication_or_stop_measured=False, export_is_immutable_archived_directory_not_live_worker_export=True,
        raw_custody_before_after=True, measurement_attempts_allowed=1, control_attempts_allowed=1,
        original_native_attempt_repeated=False, actual_authority=False, production_wired=False,
        native_worker_launches=0, gpu_queries=0, model_calls=0, field_calls=0, optimizer_updates=0, arrays_decoded=False,
        automatic_retries=0, budget_extension=False, default_execution_chain_changed=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        full_gradient_scientific_completions='0/2')
    publish('protocol_v1.json', protocol)
    return dict(status='FROZEN_CPU_DIAGNOSIS_NOT_EXECUTED', sources=len(sources), controls=6,
        protected_files=len(protected), measurement_source_files=len(p['sources']), model_calls=0)


def reviewed():
    p = check_sources(); peer = load('source_peer_review_v1.json')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and peer['frozen_probe_sources'] == p['frozen_probe_sources'], 'Current source review before each explicit CPU stage')
    return p


def controls():
    p = reviewed(); history = check_history()
    publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0, protocol_binding=binding(OUT/'protocol_v1.json')))
    stream = io.StringIO(); started = time.perf_counter_ns()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw = stream.getvalue().encode('utf8')
    with (OUT/'controls_stderr_v1.txt').open('xb') as out:
        require(out.write(raw) == len(raw), 'Complete once-only control log'); out.flush(); os.fsync(out.fileno())
    text = raw.decode('utf8'); headers = [line.rsplit(' ... ', 1) for line in text.splitlines() if line.startswith('test_') and ' ... ' in line]
    exact = len(headers) == 6 and {r[0] for r in headers} == set(p['control_cases']) and all(r[1] == 'ok' for r in headers)
    value = dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun == 6 and exact else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        exact_named_headers=exact, elapsed_ns=time.perf_counter_ns()-started, protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'), history_before=history, history_after=None,
        terminal_errors=[], actual_authority=False, native_worker_launches=0, gpu_queries=0, model_calls=0, automatic_retries=0)
    for name, fn in (('sources',check_sources), ('history',check_history)):
        try:
            observed=fn()
            if name == 'history': value['history_after']=observed
        except BaseException as error:
            value['status']='FAIL'; value['terminal_errors'].append(dict(stage=name,type=type(error).__name__,message=str(error)))
    publish('control_receipt_v1.json', value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped','history_after')}


class CpuBudget:
    def __init__(self, timer=time.perf_counter_ns, rss_reader=None):
        require(callable(timer) and (rss_reader is None or callable(rss_reader)), 'Explicit CPU timer and optional current RSS reader')
        self.timer, self.rss_reader, self._first_failure = timer, rss_reader, None
        started = timer(); require(type(started) is int and started >= 0, 'Exact nonnegative CPU start nanoseconds')
        self.started = self.last = started; self.deadline = started+WALL_SECONDS*1000000000; self.peak_rss = 0

    def fail(self, error):
        if self._first_failure is None: self._first_failure = error
        return self._first_failure

    def check(self, stage):
        if self._first_failure is not None: raise self._first_failure
        try:
            require(type(stage) is str and 0 < len(stage) <= 160, 'Closed CPU budget observation label')
            now = self.timer(); require(type(now) is int and self.last <= now < self.deadline,
                                       'Fixed original CPU deadline and nonregressing counter')
            self.last = now
            rss = self.rss_reader() if self.rss_reader is not None else None
            if self.rss_reader is not None:
                require(type(rss) is int and 0 <= rss <= RSS_BYTES, 'Fixed observed current self RSS cap')
                self.peak_rss = max(self.peak_rss, rss)
            return dict(sample_ns=now, remaining_ns=self.deadline-now, elapsed_ns=now-self.started,
                        observed_self_rss_bytes=rss)
        except BaseException as error:
            raise self.fail(error)


def timed_operation(scope, operation, budget):
    partial = dict(scope=scope, entered=False, operation_returned=False, elapsed_ns=None, facts=None)
    try:
        require(type(scope) is str and scope in SCOPES and callable(operation), 'Closed timed CPU scope and callable operation')
        budget.check(scope+':before'); started=budget.timer()
        require(type(started) is int and started >= budget.last, 'Ordered operation start CPU sample')
        partial['entered']=True; facts=operation(); partial.update(operation_returned=True,facts=facts)
        ended=budget.timer(); require(type(ended) is int and started <= ended, 'Ordered operation end CPU sample')
        partial['elapsed_ns']=ended-started; budget.last=ended; budget.check(scope+':after')
        return dict(scope=scope,elapsed_ns=partial['elapsed_ns'],facts=facts)
    except BaseException as error:
        first=budget.fail(error)
        if not hasattr(first, 'cost_operation_partial'): first.cost_operation_partial=copy.deepcopy(partial)
        raise first


def execute_component(scope, operations):
    require(type(scope) is str and scope in SCOPES and type(operations) is dict
        and set(operations) == {'clock_triplet','identity','process_pair','export_pair'} and all(callable(v) for v in operations.values()),
        'Exactly declared fresh CPU component functions')
    if scope != 'combined': return operations[scope]()
    result={}
    try:
        for name, key in (('clock_triplet','clock_triplet'),('identity','identity'),
                          ('process_pair','process_pair'),('export_pair','export_bytes_pair')):
            result[key]=operations[name]()
        return result
    except BaseException as error:
        error.cost_combined_partial=copy.deepcopy(result)
        raise


def collect_repeated(scope, count, operation):
    require(scope in ('clock_triplet','process_pair','export_pair')
        and type(count) is int and count == (3 if scope=='clock_triplet' else 2),
        'Closed number of repeated fresh component observations')
    completed=[]
    try:
        for unused in range(count): completed.append(operation())
        return completed
    except BaseException as error:
        error.cost_component_partial=dict(scope=scope,completed=copy.deepcopy(completed))
        raise


class QueryLedger:
    """Observe explicit original query Open/Close calls, never intercept semantics."""
    def __init__(self, api, pid):
        self.api, self.pid, self.owned, self.rows = api, pid, {}, []

    def __getattr__(self, name):
        require(name in ('OpenProcess','CloseHandle','GetProcessId','GetProcessTimes','GetExitCodeProcess'), 'Only self query observer API')
        original = getattr(self.api[2], name)
        def invoke(*args):
            if name == 'OpenProcess':
                require(args == (0x1000,False,self.pid), 'Original query-only noninheritable self handle')
            handle = int(args[0].value) if name == 'CloseHandle' else None
            if handle is not None:
                require(handle in self.owned and not self.owned[handle]['close_attempted'], 'Unique owned Close attempt')
                self.owned[handle]['close_attempted'] = True
            try:
                value = original(*args)
            except BaseException as error:
                if handle is not None:
                    row = self.owned[handle]; row.update(returned=None, failure_type=type(error).__name__)
                    self.rows.append(copy.deepcopy(row))
                raise
            if name == 'OpenProcess' and value:
                h = int(value); require(h not in self.owned, 'No retained opened handle alias')
                self.owned[h] = dict(handle=h,pid=self.pid,access=0x1000,inheritable=False,close_attempted=False)
            if handle is not None:
                row = self.owned[handle]; row.update(returned=bool(value),last_error=int(self.api[0].get_last_error()),checked=bool(value))
                self.rows.append(copy.deepcopy(row))
                if value: del self.owned[handle]
            return value
        return invoke

    def cleanup_unattempted(self):
        errors = []
        for handle, row in list(self.owned.items()):
            if row['close_attempted']:
                errors.append(dict(handle=handle,message='Failed original close retained; no retry')); continue
            row['close_attempted'] = True
            try:
                value = self.api[2].CloseHandle(self.api[1].HANDLE(handle))
                row.update(returned=bool(value),checked=bool(value),source='UNATTEMPTED_ONLY_FINALLY')
                self.rows.append(copy.deepcopy(row)); require(bool(value), 'Unattempted query Close must succeed')
                del self.owned[handle]
            except BaseException as error:
                errors.append(dict(handle=handle,type=type(error).__name__,message=str(error)))
        return errors


def measure():
    p=reviewed(); control=load('control_receipt_v1.json')
    require(control['status']=='PASS' and control['tests']==6 and control['exact_named_headers'] is True
        and control['failures']==control['errors']==control['skipped']==0
        and control['protocol_binding']==binding(OUT/'protocol_v1.json')
        and binding(ROOT/control['raw_log_binding']['path'])==control['raw_log_binding'], 'Exactly six fresh passing CPU controls')
    history=check_history(); publish('measurement_consumed_v1.json',dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))
    budget=CpuBudget(); ledger=None
    value=dict(status='FAIL_CPU_HASH_RESOURCE_DIAGNOSIS',errors=[],observations=[],query_close_ledger=[],
        unclosed_handles=[],cleanup_failures=[],history_before=history,history_after=None,
        protocol_binding=binding(OUT/'protocol_v1.json'),phase_plan_connected_to_native=False,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,actual_authority=False,
        native_worker_launches=0,gpu_queries=0,model_calls=0,field_calls=0,optimizer_updates=0,arrays_decoded=False,
        automatic_retries=0,budget_extension=False,scientific_completion=False,quality='NOT_EVALUATED',
        formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    try:
        budget.check('setup_before')
        from assets import development_sampling_cpu_runtime_v1 as runtime
        from assets import development_sampling_native_custody_v3 as native
        from assets import development_sampling_identity_plan_v1 as identity
        from assets import development_sampling_process_observer_v1 as process
        from assets import development_sampling_export_size_v1 as export
        from assets import development_sampling_qpc_contract_v1 as qpc
        psutil, receipt=runtime.load_psutil(p['runtime_snapshot']['profile'],p['runtime_snapshot'],root=ROOT)
        value['runtime_load_receipt']=receipt
        pid=os.getpid(); value['observer_pid']=pid
        budget.rss_reader=lambda:int(psutil.Process(pid).memory_info().rss)
        plan=identity.compile_plan(p['measurement_source_rows'],p['runtime_snapshot']['files'],root=ROOT)
        value['identity_plan_receipt']=plan.receipt()
        api=native._windows(); ledger=QueryLedger(api,pid); observed_api=(api[0],api[1],ledger)
        clock=qpc.clock_module().NativeQPC(); initial_sample=clock.sample()
        qpc.validate_sample(initial_sample)
        value['standalone_clock_setup']=dict(sample=initial_sample,receipt=native._clock_receipt(clock,initial_sample))
        clock_last=initial_sample['tick']
        def clock_once():
            nonlocal clock_last
            sample=None
            try:
                sample=clock.sample(); receipt=native._clock_receipt(clock,sample)
                require(all(sample[k]==initial_sample[k] for k in ('backend','host_id','boot_id','frequency_hz'))
                    and sample['tick']>=clock_last, 'Current standalone native clock domain and nonregressing samples')
                clock_last=sample['tick']; return dict(sample=sample,receipt=receipt)
            except BaseException as error:
                if not hasattr(error,'owned_clock_native_receipt'):
                    error.owned_clock_native_receipt=copy.deepcopy(clock.last_receipt)
                error.standalone_clock_failed_sample=sample
                raise
        def clock_triplet(): return collect_repeated('clock_triplet',3,clock_once)
        def observe():
            (observed,argv,rss),query=process.observe_process_with_receipt(psutil,observed_api,pid)
            require(type(rss) is int and 0 <= rss <= RSS_BYTES, 'Fresh process observation current self RSS cap')
            budget.peak_rss=max(budget.peak_rss,rss)
            return dict(identity=observed,argv=argv,rss_bytes=rss,query_receipt=query)
        def process_pair(): return collect_repeated('process_pair',2,observe)
        def export_size():
            observed=export.export_bytes(PREVIOUS)
            require(type(observed) is int and observed==sum(row['bytes'] for row in p['immutable_export_bindings']),
                    'Exact immutable E212 export bytes per observation')
            return observed
        def export_pair(): return collect_repeated('export_pair',2,export_size)
        operations=dict(clock_triplet=clock_triplet,identity=lambda:identity.check_plan(plan),
                        process_pair=process_pair,export_pair=export_pair)
        budget.check('setup_after')
        for index in range(ITERATIONS):
            for scope in SCOPES:
                row=timed_operation(scope,lambda scope=scope:execute_component(scope,operations),budget)
                row['iteration']=index+1; value['observations'].append(row)
        budget.check('measurement_returned')
        require(len(value['observations'])==320 and len(ledger.rows)==256 and not ledger.owned,
                'Exact fixed 320 observations and 256 explicit self query closures')
        value['status']='PASS_CPU_HASH_RESOURCE_DIAGNOSTICS_ONLY'
    except BaseException as error:
        value['errors'].append(dict(stage='cpu_measurement',type=type(error).__name__,message=str(error),
            partial_operation=getattr(error,'cost_operation_partial',None),
            component_partial=getattr(error,'cost_component_partial',None),
            combined_partial=getattr(error,'cost_combined_partial',None),
            process_basic_information_receipt=getattr(error,'process_basic_information_receipt',None),
            process_observer_parent_receipt=getattr(error,'process_observer_parent_receipt',None),
            native_observer_close_failure=getattr(error,'native_observer_close_failure',None),
            owned_clock_native_receipt=getattr(error,'owned_clock_native_receipt',None),
            standalone_clock_failed_sample=getattr(error,'standalone_clock_failed_sample',None)))
    finally:
        if ledger is not None:
            value['cleanup_failures']=ledger.cleanup_unattempted()
            value['query_close_ledger']=ledger.rows; value['unclosed_handles']=list(ledger.owned.values())
            if value['cleanup_failures'] or value['unclosed_handles']: value['status']='FAIL_CPU_HASH_RESOURCE_DIAGNOSIS'
        value['elapsed_ns']=time.perf_counter_ns()-budget.started; value['observed_peak_self_rss_bytes']=budget.peak_rss
    for stage, fn in (('sources',check_sources),('history',check_history)):
        try:
            observed=fn()
            if stage=='history': value['history_after']=observed
        except BaseException as error:
            value['status']='FAIL_CPU_HASH_RESOURCE_DIAGNOSIS'; value['errors'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
    publish('cpu_cost_receipt_v1.json',value)
    return {k:value[k] for k in ('status','elapsed_ns','errors','observed_peak_self_rss_bytes','history_after')}


def archive():
    p=reviewed(); actual=load('cpu_cost_receipt_v1.json'); outcome=load('outcome_documentation_review_v1.json'); w=load('workbench_check_v1.json')
    actual_peer=load('actual_independent_review_v1.json')
    require(actual_peer['status']=='PASS' and actual_peer['blocking_findings']==[]
        and actual_peer['actual_receipt_binding']==binding(OUT/'cpu_cost_receipt_v1.json')
        and actual_peer['protocol_binding']==binding(OUT/'protocol_v1.json'), 'Independent actual CPU observation review')
    require(outcome['status']=='PASS' and outcome['blocking_findings']==[]
        and outcome['actual_receipt_binding']==binding(OUT/'cpu_cost_receipt_v1.json')
        and outcome['protocol_binding']==binding(OUT/'protocol_v1.json')
        and outcome['driver_binding']==binding(Path(__file__))
        and outcome['documentation_bindings']==w['documentation_bindings']
        and outcome['workbench_check_binding']==binding(OUT/'workbench_check_v1.json'),
        'Exact independent saved actual and documentation review')
    require(len(w['documentation_bindings'])==8 and {row['path'] for row in w['documentation_bindings']}==
        set(previous().DOCS)|{RECORD}, 'Exactly seven indices and new R055 record')
    require(load('controls_consumed_v1.json')['attempt']==load('measurement_consumed_v1.json')['attempt']==1
        and actual['automatic_retries']==0 and actual['budget_extension'] is False
        and actual['model_calls']==actual['native_worker_launches']==actual['optimizer_updates']==0
        and actual['scientific_completion'] is False, 'One explicit CPU control and measurement, no model/scientific authority')
    for row in w['documentation_bindings']: require(binding(ROOT/row['path'])==row, 'Reviewed final documentation raw bytes')
    formal=load('preservation_baseline_v1.json')['formal_thesis_body']; require(binding(ROOT/formal['path'])==formal, 'Formal thesis body unchanged')
    history=check_history()
    value=dict(status='COMPLETE_CPU_HASH_RESOURCE_DIAGNOSTICS_ARCHIVE',archive_complete=True,actual_status=actual['status'],
        protocol_binding=binding(OUT/'protocol_v1.json'),frozen_probe_sources=p['frozen_probe_sources'],
        source_peer_review_binding=binding(OUT/'source_peer_review_v1.json'),actual_receipt_binding=binding(OUT/'cpu_cost_receipt_v1.json'),
        actual_independent_review_binding=binding(OUT/'actual_independent_review_v1.json'),
        outcome_documentation_review_binding=binding(OUT/'outcome_documentation_review_v1.json'),
        artifact_bindings=[binding(path) for path in sorted(OUT.iterdir()) if path.is_file()],
        documentation_bindings=w['documentation_bindings'],protected_history_after=history,formal_thesis_body=formal,
        control_tests=6,control_status=load('control_receipt_v1.json')['status'],control_attempts=1,measurement_attempts=1,
        actual_failure_preserved=actual['status'].startswith('FAIL'),E212_native_failure_preserved=True,
        phase_plan_connected_to_native=False,original_native_attempt_repeated=False,actual_authority=False,production_wired=False,
        native_worker_launches=0,gpu_queries=0,model_calls=0,field_calls=0,optimizer_updates=0,arrays_decoded=False,
        automatic_retries=0,budget_extension=False,default_execution_chain_changed=False,scientific_completion=False,
        quality='NOT_EVALUATED',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    saved=publish('final_receipt_v1.json',value)
    return dict(status=value['status'],actual_status=actual['status'],final_receipt_binding=saved,protected_history_after=history)


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_CPU_COST_DIAGNOSIS',model_calls=0,native_calls=0,process_launches=0,execution_ready=False))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--measure':measure,'--archive':archive}
    require(len(args)==1 and args[0] in actions,'One explicitly requested CPU stage')
    value=actions[args[0]](); print(json.dumps(value,sort_keys=True))
    return 2 if value['status'].startswith('FAIL') else 0


if __name__=='__main__': raise SystemExit(main())
