"""E203 fixed CPU-only candidate controls, paired measurements and custody.

Stages are explicit, consumed once and never retried automatically. The fresh
self process and immutable archive are not the original native owner/worker,
Job, STOP, lifetime, model or GPU. Performance limits are cooperative checks.
"""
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
OUT = ROOT/'logs/e203_guard_fastpath_20261012'
PREVIOUS = ROOT/'logs/e202_material_guard_cost_20261011'
EXPORT = ROOT/'logs/e201_native_model_init_20261011'
PRIOR_FINAL_SHA = 'eee3f1811178c6e03ea719df929650289b91693589615238ec2fa11d208cb8a6'
NEW = [
    'assets/development_sampling_identity_plan_v1.py',
    'assets/development_sampling_process_observer_v1.py',
    'assets/development_sampling_guard_fastpath_v1.py',
    'assets/probe_development_sampling_guard_fastpath_v1.py',
    'tests/regression/development_sampling_identity_plan_v1_checks.py',
    'tests/regression/development_sampling_process_observer_v1_checks.py',
    'tests/regression/development_sampling_guard_fastpath_v1_checks.py',
]
MODULES = [
    'tests.regression.development_sampling_identity_plan_v1_checks',
    'tests.regression.development_sampling_process_observer_v1_checks',
    'tests.regression.development_sampling_guard_fastpath_v1_checks',
]
DOCS = ['paper-workbench/'+name for name in ('tasks.md','claims.md','figures.md',
        'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
RECORD = 'paper-workbench/records/2026-10-12-guard-fastpath-cpu.md'
ITERATIONS = 64
WALL_SECONDS = 60
RSS_BYTES = 512 << 20


def previous_driver():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_guard_cost_v1 as previous
    return previous


def support():
    return previous_driver().modules()


def binding(path):
    return previous_driver().binding(path)


def load(name):
    return support().read_json(OUT/name, max_bytes=4 << 20)


def publish(name, value):
    raw = (support().canonical(value)+'\n').encode('utf8')
    support().require(len(raw) <= 4 << 20 and support().export_bytes(OUT)+len(raw)+support().SEAL_RESERVE
                      <= support().CAPS['raw_export_bytes'], 'Original bounded exclusive evidence export')
    with (OUT/name).open('xb') as stream:
        support().require(stream.write(raw) == len(raw), 'Complete exclusive evidence bytes')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def check_sources(protocol):
    for row in protocol['frozen_probe_sources']:
        support().require(previous_driver().capture_source(row['binding']['path']) == row,
                          'Frozen original raw source and five identity fields')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    support().require(runtime.recheck_runtime(protocol['runtime_snapshot']), 'Same eight original raw runtime files')
    support().require(binding(PREVIOUS/'final_receipt_v1.json') == protocol['prior_final_binding'], 'Unchanged E202 archive')


def check_history():
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support().require(binding(ROOT/row['path']) == row, 'Original protected raw evidence remains unchanged')
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows), raw_sha256_unchanged=True,
                scientific_arrays_decoded=False)


def case_names():
    result = []
    for name in MODULES:
        tree = ast.parse((ROOT/(name.replace('.','/')+'.py')).read_bytes())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and any(isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                           and base.value.id == 'unittest' and base.attr == 'TestCase' for base in node.bases)]
        support().require(len(classes) == 1, 'One fixed CPU test class per module')
        names = sorted(node.name for node in classes[0].body if isinstance(node, ast.FunctionDef)
                       and node.name.startswith('test_'))
        support().require(4 <= len(names) <= 20, 'Small fixed named CPU controls')
        result.extend(case+' ('+name+'.'+classes[0].name+')' for case in names)
    support().require(len(result) == len(set(result)), 'Distinct fixed named CPU controls')
    return result


def prepare():
    s = support(); s.require(not OUT.exists(), 'Fresh E203 namespace')
    prior_final = s.read_json(PREVIOUS/'final_receipt_v1.json', max_bytes=4 << 20)
    prior_binding = binding(PREVIOUS/'final_receipt_v1.json')
    s.require(prior_binding['sha256'] == PRIOR_FINAL_SHA and prior_final['archive_complete'] is True
              and prior_final['candidate_connected_to_production'] is False, 'Exact preserved unconnected CPU archive')
    prior = s.read_json(PREVIOUS/'protocol_v1.json', max_bytes=4 << 20)
    for row in prior['frozen_probe_sources']:
        s.require(previous_driver().capture_source(row['binding']['path']) == row, 'Preserve prior source identities')
    protected = {row['path']:row for row in s.read_json(PREVIOUS/'preservation_baseline_v1.json', max_bytes=4 << 20)['protected_files']}
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); protected[row['path']] = row
    for row in prior['frozen_probe_sources']:
        protected[row['binding']['path']] = row['binding']
    old_record = ROOT/'paper-workbench/records/2026-10-11-material-guard-cpu-cost.md'
    protected[old_record.relative_to(ROOT).as_posix()] = binding(old_record)
    for row in protected.values():
        s.require(binding(ROOT/row['path']) == row, 'Previous complete raw source/history before new freeze')
    paths = sorted({row['binding']['path'] for row in prior['frozen_probe_sources']} | set(NEW))
    sources = [previous_driver().capture_source(path) for path in paths]
    by_path = {row['binding']['path']:row for row in sources}
    s.require(all(by_path[row['binding']['path']] == row for row in prior['frozen_probe_sources']), 'No prior same-byte replacement')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    snapshot = prior['runtime_snapshot']
    s.require(runtime.capture_runtime(snapshot['profile']) == snapshot, 'Same original bound CPU runtime')
    cases = case_names()
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(protected_files=sorted(protected.values(), key=lambda row:row['path']),
        mutable_workbench_before=[binding(ROOT/path) for path in DOCS], formal_thesis_body=binding(ROOT/'article/thesis_draft.md')))
    protocol = dict(schema='e203_guard_fastpath_cpu_protocol_v1', frozen_probe_sources=sources,
        measurement_source_rows=sources, runtime_snapshot=snapshot, prior_final_binding=prior_binding,
        export_directory=EXPORT.relative_to(ROOT).as_posix(), control_cases=cases,
        fixed_paired_iterations=ITERATIONS, paired_components=['identity','process','export','combined'],
        paired_order='ALTERNATING_ORIGINAL_CANDIDATE_THEN_CANDIDATE_ORIGINAL',
        fixed_cpu_wall_seconds=WALL_SECONDS, observed_self_rss_limit=RSS_BYTES,
        cpu_limits_cooperative_not_os_watchdog=True, blocking_calls_interruptible=False,
        cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY', current_os_cache_controlled=False,
        query_pid_scope='CURRENT_SELF_ONLY_NOT_ORIGINAL_OWNER_WORKER',
        original_native_guard_or_Job_or_STOP_or_entry_measured=False,
        directory_policy='ONE_CALL_FIRST_USE_ONLY_NOT_STRICT_OLD_EQUIVALENCE',
        immutable_declarations_only_no_observation_cache=True, raw_custody_before_after=True,
        nt_query_failure_no_fallback_or_rights_upgrade=True, query_access=0x1000,
        original_native_attempt_repeated=False, control_attempts_allowed=1, measurement_attempts_allowed=1,
        production_wired=False, actual_authority=False, native_worker_launches=0, gpu_queries=0,
        model_calls=0, field_calls=0, optimizer_updates=0, arrays_decoded=False, automatic_retries=0,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        full_gradient_scientific_completions='0/2', budget_extension=False, default_execution_chain_changed=False)
    publish('protocol_v1.json', protocol)
    return dict(status='FROZEN_CPU_CANDIDATES_NOT_EXECUTED', sources=len(sources), controls=len(cases), protected_files=len(protected))


def reviewed():
    protocol = load('protocol_v1.json'); check_sources(protocol)
    peer = load('source_peer_review_v1.json')
    support().require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and peer['frozen_probe_sources'] == protocol['frozen_probe_sources'], 'Exact source peer review first')
    return protocol


def controls():
    protocol = reviewed(); history = check_history()
    publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0, protocol_binding=binding(OUT/'protocol_v1.json')))
    stream = io.StringIO(); started = time.perf_counter_ns()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in MODULES))
    raw = stream.getvalue().encode('utf8')
    with (OUT/'controls_stderr_v1.txt').open('xb') as out:
        out.write(raw); out.flush(); os.fsync(out.fileno())
    exact = all(stream.getvalue().count(name+' ... ') == 1 for name in protocol['control_cases'])
    receipt = dict(status='PASS' if result.wasSuccessful() and not result.skipped and exact and result.testsRun == len(protocol['control_cases']) else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        exact_named_headers=exact, elapsed_ns=time.perf_counter_ns()-started,
        protocol_binding=binding(OUT/'protocol_v1.json'), raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),
        history_before=history, history_after=None, terminal_check_errors=[], actual_authority=False,
        native_worker_launches=0, gpu_queries=0, model_calls=0, automatic_retries=0)
    for label, operation in (('sources',lambda:check_sources(protocol)),('history',check_history)):
        try:
            value = operation()
            if label == 'history': receipt['history_after'] = value
        except BaseException as error:
            receipt['status'] = 'FAIL'; receipt['terminal_check_errors'].append(dict(stage=label,type=type(error).__name__,message=str(error)))
    publish('control_receipt_v1.json', receipt)
    return dict(status=receipt['status'], tests=receipt['tests'], failures=receipt['failures'], errors=receipt['errors'])


class QueryLedger:
    """Observe explicit original query Open/Close calls, never intercept semantics."""
    def __init__(self, api, pid):
        self.api, self.pid, self.owned, self.rows = api, pid, {}, []

    def __getattr__(self, name):
        support().require(name in ('OpenProcess','CloseHandle','GetProcessId','GetProcessTimes','GetExitCodeProcess'), 'Only self query observer API')
        original = getattr(self.api[2], name)
        def invoke(*args):
            if name == 'OpenProcess':
                support().require(args == (0x1000,False,self.pid), 'Original query-only noninheritable self handle')
            handle = int(args[0].value) if name == 'CloseHandle' else None
            if handle is not None:
                support().require(handle in self.owned and not self.owned[handle]['close_attempted'], 'Unique owned Close attempt')
                self.owned[handle]['close_attempted'] = True
            try:
                value = original(*args)
            except BaseException as error:
                if handle is not None:
                    row = self.owned[handle]; row.update(returned=None, failure_type=type(error).__name__)
                    self.rows.append(copy.deepcopy(row))
                raise
            if name == 'OpenProcess' and value:
                h = int(value); support().require(h not in self.owned, 'No retained opened handle alias')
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
                self.rows.append(copy.deepcopy(row)); support().require(bool(value), 'Unattempted query Close must succeed')
                del self.owned[handle]
            except BaseException as error:
                errors.append(dict(handle=handle,type=type(error).__name__,message=str(error)))
        return errors


def measure():
    protocol = reviewed(); control = load('control_receipt_v1.json')
    support().require(control['status'] == 'PASS' and control['tests'] == len(protocol['control_cases'])
        and control['failures'] == control['errors'] == control['skipped'] == 0 and control['exact_named_headers'] is True
        and control['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and binding(ROOT/control['raw_log_binding']['path']) == control['raw_log_binding'], 'Exact new controls all pass first')
    history = check_history()
    publish('measurement_consumed_v1.json', dict(attempt=1, automatic_retries=0, protocol_binding=binding(OUT/'protocol_v1.json')))
    value = dict(status='FAIL_CPU_FASTPATH_DIAGNOSTICS', errors=[], pairs=[], query_close_ledger=[], unclosed_handles=[],
        cleanup_failures=[], history_before=history, history_after=None, observed_peak_self_rss=0,
        protocol_binding=binding(OUT/'protocol_v1.json'), production_wired=False, actual_authority=False,
        original_native_guard_or_Job_or_STOP_or_entry_measured=False, native_worker_launches=0,
        gpu_queries=0, model_calls=0, field_calls=0, optimizer_updates=0, arrays_decoded=False, automatic_retries=0,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', training_admission='NO_GO',
        full_gradient_scientific_completions='0/2', default_execution_chain_changed=False)
    started = time.perf_counter_ns(); ledger = None
    def checkpoint():
        support().require(time.perf_counter_ns()-started < WALL_SECONDS*1000000000, 'Original fixed cooperative CPU deadline')
    try:
        from assets import development_sampling_cpu_runtime_v1 as runtime
        from assets import development_sampling_native_custody_v3 as native
        from assets import development_sampling_identity_pass_v1 as original_id
        from assets import development_sampling_identity_plan_v1 as candidate_id
        from assets import development_sampling_process_observer_v1 as candidate_process
        from assets import development_sampling_export_size_v1 as candidate_export
        from assets import development_sampling_guard_fastpath_v1 as candidate_guard
        snapshot = protocol['runtime_snapshot']; sources = protocol['measurement_source_rows']
        psutil, runtime_receipt = runtime.load_psutil(snapshot['profile'],snapshot,root=ROOT)
        value['runtime_load_receipt'] = runtime_receipt
        identity_plan = candidate_id.compile_plan(sources,snapshot['files'],root=ROOT)
        guard_plan = candidate_guard.compile_guard(sources,snapshot['files'],root=ROOT,export_directory=EXPORT)
        value['plan_receipt'] = identity_plan.receipt()
        api = native._windows(); pid = os.getpid(); value['observer_pid'] = pid
        ledger = QueryLedger(api,pid); observed_api = api[0],api[1],ledger
        def process(original):
            if original:
                observed, argv, rss = native._observe_process(psutil,observed_api,pid); query = None
            else:
                (observed, argv, rss), query = candidate_process.observe_process_with_receipt(psutil,observed_api,pid)
            support().require(type(rss) is int and 0 <= rss <= RSS_BYTES, 'Observed self RSS within fixed CPU cap')
            value['observed_peak_self_rss'] = max(value['observed_peak_self_rss'],rss)
            return dict(identity=observed,argv=argv,rss_bytes=rss,query_receipt=query)
        def identity(original):
            return original_id.identity_pass(sources,snapshot['files'],root=ROOT) if original else candidate_id.check_plan(identity_plan)
        def export(original):
            size = support().export_bytes(EXPORT) if original else candidate_export.export_bytes(EXPORT)
            support().require(type(size) is int and 0 <= size+support().SEAL_RESERVE <= support().CAPS['raw_export_bytes'], 'Original aggregate archive export cap')
            return size
        def combined(original):
            if original:
                return dict(identities=identity(True),process=process(True),export_bytes=export(True))
            receipt = candidate_guard.check_components(guard_plan,psutil,observed_api,pid)
            rss = receipt['rss_bytes']; support().require(type(rss) is int and 0 <= rss <= RSS_BYTES, 'Fresh composite self RSS within CPU cap')
            value['observed_peak_self_rss'] = max(value['observed_peak_self_rss'],rss)
            size = receipt['export_bytes']; support().require(size+support().SEAL_RESERVE <= support().CAPS['raw_export_bytes'], 'Composite original aggregate export cap')
            return dict(identities=receipt['identities'],process=dict(identity=receipt['process_identity'],argv=receipt['argv'],rss_bytes=rss,
                query_receipt=receipt['process_query_receipt']),export_bytes=size,candidate_receipt=receipt)
        functions = dict(identity=identity,process=process,export=export,combined=combined)
        identity_keys = ['status','source_files','runtime_files','directory_lstat_calls','file_lstat_calls','total_lstat_calls',
            'declared_source_bytes','source_identity_fields','runtime_identity_fields','directory_cache_scope',
            'raw_sha256_verified','metadata_only','actual_authority','execution_ready']
        for component in protocol['paired_components']:
            for index in range(ITERATIONS):
                checkpoint(); row = dict(component=component,iteration=index+1,
                    order=['original','candidate'] if index%2 == 0 else ['candidate','original'])
                value['pairs'].append(row)
                for name in row['order']:
                    checkpoint(); begin = time.perf_counter_ns()
                    facts = functions[component](name == 'original')
                    row[name] = dict(elapsed_ns=time.perf_counter_ns()-begin,facts=facts)
                    checkpoint()
                old,new = row['original']['facts'],row['candidate']['facts']
                if component == 'identity':
                    equal = all(old[key] == new[key] for key in identity_keys)
                elif component == 'process':
                    equal = old['identity'] == new['identity'] and old['argv'] == new['argv']
                elif component == 'export': equal = old == new
                else:
                    equal = all(old['identities'][key] == new['identities'][key] for key in identity_keys) and old['process']['identity'] == new['process']['identity'] and old['process']['argv'] == new['process']['argv'] and old['export_bytes'] == new['export_bytes']
                row['matched_declared_facts'] = equal
                support().require(equal, 'Same paired fresh identity/process/argv/export facts; RSS observed independently')
        value['status'] = 'PASS_CPU_FASTPATH_DIAGNOSTICS_ONLY'
    except BaseException as error:
        value['errors'].append(dict(type=type(error).__name__,message=str(error)))
        for attr in ('guard_fastpath_partial_receipt','native_observer_close_failure',
                     'process_basic_information_receipt','process_observer_parent_receipt'):
            if hasattr(error,attr): value[attr] = getattr(error,attr)
    finally:
        if ledger is not None:
            value['cleanup_failures'] = ledger.cleanup_unattempted()
            value['query_close_ledger'] = ledger.rows; value['unclosed_handles'] = list(ledger.owned.values())
            if value['cleanup_failures'] or value['unclosed_handles']: value['status'] = 'FAIL_CPU_FASTPATH_DIAGNOSTICS'
        value['elapsed_ns'] = time.perf_counter_ns()-started
    for label,operation in (('sources',lambda:check_sources(protocol)),('history',check_history)):
        try:
            facts = operation()
            if label == 'history': value['history_after'] = facts
        except BaseException as error:
            value['status'] = 'FAIL_CPU_FASTPATH_DIAGNOSTICS'; value['errors'].append(dict(stage=label,type=type(error).__name__,message=str(error)))
    publish('cpu_cost_receipt_v1.json',value)
    return dict(status=value['status'],elapsed_ns=value['elapsed_ns'],pairs=len(value['pairs']),errors=value['errors'])


def archive():
    protocol = reviewed(); actual = load('cpu_cost_receipt_v1.json'); peer = load('outcome_documentation_review_v1.json')
    docs = [binding(ROOT/path) for path in DOCS+[RECORD]]
    support().require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['actual_receipt_binding'] == binding(OUT/'cpu_cost_receipt_v1.json')
        and peer['documentation_bindings'] == docs and peer['driver_binding'] == binding(Path(__file__)), 'Exact saved outcomes and final documents independently reviewed')
    baseline = load('preservation_baseline_v1.json')
    support().require(binding(ROOT/'article/thesis_draft.md') == baseline['formal_thesis_body'], 'Formal thesis body unchanged')
    history = check_history()
    result = dict(status='COMPLETE_CPU_FASTPATH_DIAGNOSTICS_ARCHIVE',actual_status=actual['status'],archive_complete=True,
        actual_failure_preserved=actual['status'] != 'PASS_CPU_FASTPATH_DIAGNOSTICS_ONLY',
        protocol_binding=binding(OUT/'protocol_v1.json'),frozen_probe_sources=protocol['frozen_probe_sources'],
        artifact_bindings=[binding(path) for path in sorted(OUT.rglob('*')) if path.is_file() and '__pycache__' not in path.parts],
        documentation_bindings=docs,protected_history_after=history,formal_thesis_body=baseline['formal_thesis_body'],
        control_status=load('control_receipt_v1.json')['status'],control_tests=load('control_receipt_v1.json')['tests'],
        source_peer_review='PASS',outcome_documentation_review='PASS',control_attempts=1,measurement_attempts=1,
        original_native_attempt_repeated=False,production_wired=False,actual_authority=False,
        native_worker_launches=0,gpu_queries=0,model_calls=0,field_calls=0,optimizer_updates=0,arrays_decoded=False,
        quality='NOT_EVALUATED',formal_margin='NOT_SET',training_admission='NO_GO',
        full_gradient_scientific_completions='0/2',default_execution_chain_changed=False,automatic_retries=0,budget_extension=False)
    publish('final_receipt_v1.json',result)
    return dict(status=result['status'],actual_status=result['actual_status'],final_receipt=binding(OUT/'final_receipt_v1.json'))


if __name__ == '__main__':
    support().require(len(sys.argv) == 2 and sys.argv[1] in ('--prepare','--controls','--measure','--archive'), 'One explicit E203 stage only')
    value = {'--prepare':prepare,'--controls':controls,'--measure':measure,'--archive':archive}[sys.argv[1]]()
    print(json.dumps(value,ensure_ascii=True,sort_keys=True))
    if value.get('status','').startswith('FAIL'): raise SystemExit(1)
