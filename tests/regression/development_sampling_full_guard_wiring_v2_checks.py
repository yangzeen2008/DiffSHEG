"""Eight CPU source-bound wiring controls; no live bootstrap or native work.

Only source/protocol bytes are read. The E219 pure fixture supplies fake leaves;
selected new bootstrap definitions replace its old check functions. Registration,
context admission, OS handles, real processes, models and GPU APIs are not replayed.
"""
import ast
import builtins
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_full_guard_protocol_v1 as fixtures
from assets import development_sampling_guard_timing_v1 as timing_module
from assets import development_sampling_diagnostic_spans_v1 as spans_module
from assets import development_sampling_cleanup_ledger_shield_v1 as shield
from assets import development_sampling_native_model_init_bootstrap_v11 as boot
from assets import development_sampling_native_model_init_parent_v11 as parent
from assets import probe_development_sampling_full_guard_wiring_v2 as driver

ROOT = Path(__file__).absolute().parents[2]
CASE_FACTS = {}
BASES = ('development_sampling_native_model_init_bootstrap',
    'development_sampling_native_model_init_parent', 'development_sampling_native_model_init_worker',
    'development_sampling_model_init_admission', 'development_sampling_actual_model_monitor',
    'development_sampling_native_gpu_target', 'development_sampling_source_bound_model_init_backend',
    'probe_development_sampling_native_model_init')
MIGRATIONS = tuple((name+'_v10', name+'_v11') for name in BASES) + (
    ('development_sampling_inference_source_loader_v11', 'development_sampling_inference_source_loader_v12'),)
BOOT = 'assets/development_sampling_native_model_init_bootstrap_v11.py'
PARENT = 'assets/development_sampling_native_model_init_parent_v11.py'


def protocol():
    return json.loads((driver.OUT/'protocol_v1.json').read_bytes())


def raw_source(path):
    rows = {row['binding']['path']:row['binding'] for row in protocol()['frozen_probe_sources']}
    raw = (ROOT/path).read_bytes(); binding = rows[path]
    if len(raw) != binding['bytes'] or hashlib.sha256(raw).hexdigest() != binding['sha256']:
        raise AssertionError('Frozen current source bytes: '+path)
    return raw


def node(path, name):
    tree = ast.parse(raw_source(path), filename=path)
    for piece in name.split('.'):
        tree = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == piece)
    return copy.deepcopy(tree)


def saved(case, **facts):
    value = dict(synthetic_only=True, actual_authority=False, native_calls=0,
        model_calls=0, physical_release_certified=False, **facts)
    CASE_FACTS[case] = json.loads(json.dumps(value, allow_nan=False))


class Timer:
    def __init__(self, values=None):
        self.values = None if values is None else iter(values)
        self.calls = 0
    def __call__(self):
        self.calls += 1
        value = self.calls*10 if self.values is None else next(self.values)
        if isinstance(value, BaseException): raise value
        return value


def fake_guard(config=None, timer=None):
    paths = fixtures.source_names(); payloads = {p:raw_source(p) for p in paths}
    bindings = {p:dict(path=p, bytes=len(v), sha256=hashlib.sha256(v).hexdigest()) for p,v in payloads.items()}
    guard = fixtures.build_synthetic_guard(fixtures.load_bound_sources(payloads, bindings), config=config)
    names = ('require', '_identity_checks', '_process_observation', '_sample', '_stop',
        '_guard_timing_note', '_guard_timing_for', '_guard_timing_receipt', '_timed_guard_call',
        '_check_unobserved', '_check_instrumented', '_check')
    selected = [node(BOOT, name) for name in names]
    namespace = guard.bound
    original_import = namespace['__builtins__']['__import__']
    def imported(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'assets.development_sampling_guard_timing_v1' and not level and tuple(fromlist) == ('GuardTiming',):
            return timing_module
        return original_import(name, globals, locals, fromlist, level)
    namespace['__builtins__'] = dict(namespace['__builtins__'], __import__=imported)
    namespace['PARENT'] = boot.PARENT
    guard.state['context']['command'] = ['synthetic-python', '-I', '-S', '-B',
        str(guard.root/boot.WORKER), '--native-model-init-worker']
    namespace['time'].perf_counter_ns = Timer() if timer is None else timer
    exec(compile(ast.Module(body=selected, type_ignores=[]), BOOT, 'exec'), namespace)
    guard.state.update(guard_timing=timing_module.GuardTiming(namespace['time'].perf_counter_ns), guard_timing_failure=None)
    return guard


def counts(guard):
    return {name:dict(values) for name,values in guard.leaf_counts.items()}


class Unwrap(ast.NodeTransformer):
    def visit_Call(self, call):
        call = self.generic_visit(call)
        if isinstance(call.func, ast.Name) and call.func.id == '_timed_guard_call':
            if len(call.args) != 4 or not isinstance(call.args[3], ast.Lambda):
                raise AssertionError('Only the closed explicit timing callback')
            return call.args[3].body
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and (
                call.func.value.id, call.func.attr) == ('barrier', 'wait_singleton'):
            budget, sleep = call.args[2:4]
            if isinstance(budget, ast.Lambda):
                if ast.dump(budget.body, include_attributes=False) != ast.dump(ast.parse('budget()', mode='eval').body, include_attributes=False):
                    raise AssertionError('Original singleton budget callback')
                call.args[2] = ast.Name(id='budget', ctx=ast.Load())
            if isinstance(sleep, ast.Lambda):
                if ast.unparse(sleep) != 'lambda seconds: time.sleep(seconds)':
                    raise AssertionError('Original singleton sleep callback')
                call.args[3] = ast.Attribute(value=ast.Name(id='time', ctx=ast.Load()), attr='sleep', ctx=ast.Load())
        return call


def parent_original_fixture(*, clock_error=None, first_time_error=None):
    trace = []; times = iter((10.0, 10.5))
    def monotonic():
        trace.append('monotonic')
        if first_time_error is not None: raise first_time_error
        return next(times)
    def leaf(name, value=None): trace.append(name); return value
    job = types.SimpleNamespace(handle=7, hard_stop=lambda:leaf('hard_stop'), close=lambda:leaf('job_close', dict(closed=True)))
    process = types.SimpleNamespace(wait=lambda timeout:leaf(('wait', timeout)), poll=lambda:leaf('poll', 0))
    closer = types.SimpleNamespace(close_original_popen_handle=lambda original:leaf('popen_close', dict(synthetic_only=True)))
    debug = types.SimpleNamespace(job_stop=None, cleanup_drained=True,
        drain_cleanup=lambda:leaf('debug_drain', dict(synthetic_only=True)),
        observe_original_exit=lambda cleanup:leaf('debug_exit', dict(synthetic_only=True)),
        close_owned_queries_after_failed_drain=lambda:leaf('debug_abandoned'))
    def sample():
        trace.append('cleanup_clock')
        if clock_error is not None: raise clock_error
        raise AssertionError('Fixture explicitly requires a scripted cleanup clock error')
    clock = types.SimpleNamespace(sample=sample)
    native = types.SimpleNamespace(_job=lambda original:dict(api='SYNTHETIC'),
        _member_ids=lambda api,handle:leaf('members', []))
    def imported(name, globals=None, locals=None, fromlist=(), level=0):
        mapping = dict(development_sampling_qpc_contract_v1=types.SimpleNamespace(), development_sampling_native_custody_v3=native)
        if name != 'assets' or level or len(fromlist) != 1 or fromlist[0] not in mapping:
            raise AssertionError('Closed fake cleanup inline import')
        return types.SimpleNamespace(**{fromlist[0]:mapping[fromlist[0]]})
    namespace = dict(__builtins__=dict(vars(builtins), __import__=imported), copy=copy,
        time=types.SimpleNamespace(monotonic=monotonic, sleep=lambda duration:leaf(('sleep', duration))))
    exec(compile(ast.Module(body=[node(PARENT, '_require'), node(PARENT, '_cleanup_original')], type_ignores=[]), PARENT, 'exec'), namespace)
    return namespace['_cleanup_original'], process, job, closer, debug, clock, trace


class FullGuardWiringChecks(unittest.TestCase):
    def test_canonical_leaf_migration_and_original_source_body_parity(self):
        leaf_names = (BASES[3], BASES[4], BASES[5], BASES[6])
        verified = []
        for base in leaf_names + ('development_sampling_inference_source_loader',):
            old, new = (base+'_v11', base+'_v12') if base.endswith('loader') else (base+'_v10', base+'_v11')
            raw = raw_source('assets/'+new+'.py'); inverse = raw
            for before, after in MIGRATIONS: inverse = inverse.replace(after.encode(), before.encode())
            self.assertEqual(inverse, raw_source('assets/'+old+'.py'))
            verified.append(new)
        for name in ('_sample', '_stop', '_identity_checks', '_process_observation'):
            self.assertEqual(ast.dump(node(BOOT, name), include_attributes=False),
                ast.dump(node('assets/development_sampling_native_model_init_bootstrap_v10.py', name), include_attributes=False))
        original = node('assets/development_sampling_native_model_init_bootstrap_v10.py', '_check')
        plain = node(BOOT, '_check_unobserved'); plain.name = '_check'
        instrumented = Unwrap().visit(node(BOOT, '_check_instrumented')); instrumented.name = '_check'
        self.assertEqual(ast.dump(plain, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(ast.dump(instrumented, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(ast.dump(node(PARENT, '_cleanup_original'), include_attributes=False),
            ast.dump(node('assets/development_sampling_native_model_init_parent_v10.py', '_cleanup_original'), include_attributes=False))
        for path in (PARENT, 'assets/probe_development_sampling_native_model_init_v11.py'):
            old_path=path.replace('_v11.py','_v10.py')
            before=node(old_path,'run.check');after=node(path,'run._check_unobserved');after.name='check'
            self.assertEqual(ast.dump(after,include_attributes=False),ast.dump(before,include_attributes=False))
        for old, new in MIGRATIONS:
            tree = ast.parse(raw_source('assets/'+new+'.py'))
            imports = [alias.name for item in ast.walk(tree) if isinstance(item, ast.ImportFrom) for alias in item.names]
            self.assertFalse(any(name in {a for a,b in MIGRATIONS} for name in imports))
        saved(self._testMethodName, exact_leaf_inverse_bytes=verified, original_check_AST_parity=True,
            instrumented_reverse_AST_parity=True, original_cleanup_AST_parity=True, nine_current_names=[new for old,new in MIGRATIONS])

    def test_new_worker_zero_two_wait_leaf_order_counts_fresh_pass_and_timing(self):
        reports = []
        for waits, config in ((0, None), (2, dict(members=[[101,103],[101,103],[101]]))):
            original = fake_guard(config); original.bound['_check_unobserved'](original.state, 'comparison')
            guard = fake_guard(config); remaining = guard.check('comparison')
            self.assertEqual(guard.trace, original.trace)
            self.assertEqual(counts(guard), counts(original))
            for leaf, expected in (('clock.sample', 2*waits+3), ('stop.lstat', 2*waits+2),
                    ('export_bytes', 2*waits+2), ('native.members', waits+1), ('sleep', waits)):
                self.assertEqual(guard.leaf_counts.get(leaf, {}).get('attempted', 0), expected)
            report = guard.state['guard_timing_last_receipt']; stats = report['stage_stats']
            self.assertTrue(report['diagnostic_healthy'])
            self.assertEqual(stats['worker_check_total']['completed'], 1)
            self.assertEqual(stats['singleton_budget']['attempts'], 2*waits+1)
            self.assertEqual(stats['singleton_member_query']['attempts'], waits+1)
            self.assertEqual(stats['singleton_wait']['attempts'], waits)
            self.assertEqual(guard.state['guard_timing_last_returned_remaining_seconds'], remaining)
            reports.append(dict(waits=waits, remaining_seconds=remaining, leaf_counts=counts(guard), stage_stats=stats))
        guard = fake_guard(); guard.check('first'); guard.check('second')
        self.assertEqual(guard.state['identity_pass_invocations'], 2)
        self.assertEqual(guard.state['process_observer_invocations'], 4)
        self.assertEqual(guard.leaf_counts['clock.sample']['attempted'], 6)
        saved(self._testMethodName, comparisons=reports, second_pass_fresh_leaf_counts=counts(guard), trace_equivalence=True)

    def test_stop_domain_deadline_and_original_failure_prefix_survive_timing_faults(self):
        reports = []
        cases = ((dict(stop=True), 'OWNED_STOP', 'stop'), (dict(ticks=[2500]), 'deadline', 'deadline'),
            (dict(flags=1), 'query', 'flags'), (dict(in_job=False), 'membership', 'job'),
            (dict(identities={'WORKER':dict(pid=101,native_create_time_100ns=999,image='synthetic-python',parent_pid=100)}), 'births', 'birth'))
        for config, text, name in cases:
            plain = fake_guard(config)
            with self.assertRaises(BaseException) as old_error: plain.bound['_check_unobserved'](plain.state, name)
            guard = fake_guard(config)
            with self.assertRaises(BaseException) as caught: guard.check(name)
            self.assertEqual(type(caught.exception), type(old_error.exception))
            self.assertEqual(str(caught.exception), str(old_error.exception))
            self.assertEqual(guard.trace, plain.trace)
            self.assertEqual(guard.state['failure'], plain.state['failure'])
            self.assertIn(text.lower(), str(caught.exception).lower())
            self.assertEqual(guard.state['guard_timing_last_receipt']['stage_stats']['worker_check_total']['unknown'], 1)
            self.assertTrue(guard.state['guard_timing_last_receipt']['diagnostic_healthy'])
            reports.append(dict(case=name, leaf_counts=counts(guard), first_failure=guard.state['failure']))
        primary = OSError('original identity guard refusal')
        guard = fake_guard(dict(failures={'identity.check_plan':primary}), Timer([RuntimeError('secondary timer failed')]*8))
        with self.assertRaises(OSError) as caught: guard.check('original_primary')
        self.assertIs(caught.exception, primary)
        self.assertEqual(guard.state['failure']['message'], str(primary))
        self.assertEqual(guard.leaf_counts['identity.check_plan']['attempted'], 1)
        self.assertNotIn('observer.OWNER', guard.leaf_counts)
        self.assertFalse(guard.state['guard_timing_last_receipt']['diagnostic_healthy'])
        bad_sample=dict(backend='WINDOWS_QPC_RAW_V1',host_id='b'*64,boot_id='00000000-0000-0000-0000-000000000000',frequency_hz=10,tick=101)
        guard = fake_guard(dict(ticks=[bad_sample]))
        with self.assertRaises(ValueError): guard.check('domain')
        self.assertEqual(guard.state['last_tick'], 100)
        self.assertEqual(guard.state['trace'], [])
        saved(self._testMethodName, failed_prefixes=reports, original_error_identity_preserved=True,
            timing_secondary=True, domain_failure_committed_sample=False)

    def test_guard_timing_faults_once_nested_unknown_window_and_returned_worker_veto(self):
        value = object(); trace = []; operation = lambda:(trace.append('operation'), value)[1]
        timer = Timer(); timing = timing_module.GuardTiming(timer); self.assertEqual(timer.calls, 0)
        self.assertIs(timing.observe('worker_identity', 'worker_check_total', operation), value)
        for seam in ('constructor', 'observation', 'receipt', 'record'):
            timing = timing_module.GuardTiming(Timer()); trace.clear(); failure=OSError('diagnostic '+seam)
            with ExitStack() as stack:
                if seam=='constructor': stack.enter_context(mock.patch.object(timing_module, 'SpanCollector', side_effect=failure))
                elif seam=='observation': stack.enter_context(mock.patch.object(spans_module.SpanCollector, 'observe', side_effect=failure))
                elif seam=='receipt': stack.enter_context(mock.patch.object(spans_module.SpanCollector, 'receipt', side_effect=failure))
                else: stack.enter_context(mock.patch.object(timing, '_record', side_effect=failure))
                self.assertIs(timing.observe('worker_identity', 'worker_check_total', operation), value)
            self.assertEqual(trace, ['operation']); self.assertFalse(timing.receipt()['diagnostic_healthy'])
        primary = OSError('original operation failure')
        def fail(): raise primary
        timing = timing_module.GuardTiming(Timer())
        with self.assertRaises(OSError) as caught: timing.observe('worker_identity', 'worker_check_total', fail)
        self.assertIs(caught.exception, primary)
        self.assertTrue(timing.receipt()['diagnostic_healthy'])
        self.assertEqual(timing.receipt()['stage_stats']['worker_identity']['unknown'], 1)
        timing = timing_module.GuardTiming(Timer([0,3,8,10]+list(range(20,278))))
        self.assertIs(timing.observe('worker_check_total', None,
            lambda:timing.observe('worker_identity','worker_check_total',lambda:value)), value)
        stats=timing.receipt()['stage_stats'];self.assertEqual(stats['worker_check_total']['complete_elapsed_sum_ns'],10)
        self.assertEqual(stats['worker_identity']['complete_elapsed_sum_ns'],5)
        self.assertFalse(timing.receipt()['parent_child_sums_are_additive'])
        for index in range(129): timing.observe('worker_export', 'worker_check_total', lambda:None)
        report=timing.receipt();self.assertEqual(report['raw_rows_retained'],64);self.assertEqual(report['raw_rows_dropped'],67)
        self.assertEqual(report['stage_stats']['worker_export']['completed'],129)
        self.assertTrue(report['diagnostic_healthy'])
        guard=fake_guard(timer=Timer([OSError('first endpoint missing')]+list(range(1,80))))
        with self.assertRaises(RuntimeError) as caught: guard.check('returned_then_veto')
        self.assertEqual(guard.state['identity_pass_invocations'],1)
        self.assertEqual(guard.leaf_counts['clock.sample']['attempted'],3)
        self.assertEqual(guard.leaf_counts['export_bytes']['attempted'],2)
        self.assertGreater(caught.exception.guard_timing_partial['returned_remaining_seconds'],0)
        self.assertTrue(guard.state['failure']['diagnostic_only'])
        adapter_cases=[]
        for behavior in ('skip','swallow','replace'):
            primary=OSError('original error must survive swallowed callback')
            config=dict(failures={'identity.check_plan':primary}) if behavior=='swallow' else None
            candidate=fake_guard(config); original_timing=candidate.state['guard_timing']
            def observe(stage,parent_stage,operation):
                if stage!='worker_check_total':return operation()
                if behavior=='skip':return 999.0
                if behavior=='swallow':
                    try:operation()
                    except BaseException:return None
                    raise AssertionError('Scripted original exception required')
                operation();return object()
            candidate.state['guard_timing']=types.SimpleNamespace(observe=observe,receipt=original_timing.receipt)
            if behavior=='swallow':
                with self.assertRaises(OSError) as error:candidate.check('hostile_adapter')
                self.assertIs(error.exception,primary)
                self.assertEqual(candidate.leaf_counts['identity.check_plan']['attempted'],1)
                self.assertNotIn('observer.OWNER',candidate.leaf_counts)
            else:
                with self.assertRaises(RuntimeError) as error:candidate.check('hostile_adapter')
                self.assertEqual(candidate.leaf_counts['clock.sample']['attempted'],3)
                self.assertEqual(candidate.leaf_counts['export_bytes']['attempted'],2)
                self.assertAlmostEqual(error.exception.guard_timing_partial['returned_remaining_seconds'],239.7)
            self.assertFalse(candidate.state['guard_timing_last_receipt']['diagnostic_healthy'])
            adapter_cases.append(dict(behavior=behavior,leaf_counts=counts(candidate),
                first_failure=candidate.state['failure'],diagnostic_health=False))
        saved(self._testMethodName, adapter_fault_operation_calls=1, operation_error_healthy=True,
            inclusive_parent_ns=10,inclusive_child_ns=5,raw_rows_retained=64,raw_rows_dropped=67,
            observations_exceeding_128_completed=129,hostile_adapter_cases=adapter_cases,
            returned_before_diagnostic_veto=True, worker_leaf_counts=counts(guard))

    def test_parent_primary_ledger_secondary_original_order_and_shared_two_seconds(self):
        execution=OSError('first original execution failure');cleanup_error=RuntimeError('cleanup original clock failure');ledger_error=OSError('ledger callback failed')
        def remember(stage,error): raise ledger_error
        ledger=parent.ParentFailureLedger(remember);ledger.record('execution',execution)
        original,process,job,closer,debug,clock,trace=parent_original_fixture(clock_error=cleanup_error)
        token=shield.CleanupAttempt();collector=spans_module.SpanCollector(Timer())
        result=parent._guarded_parent_cleanup(original,process,job,None,closer,ledger.cleanup_remember,
            debug,clock,None,shield_module=shield,attempt=token,collector=collector)
        self.assertIs(ledger.first_error,execution)
        self.assertEqual(result['wrapper_invocations'],1);self.assertEqual(result['original_invocations'],1)
        self.assertTrue(token.consumed);self.assertTrue(result['cleanup_returned'])
        self.assertEqual(trace,['monotonic','cleanup_clock','hard_stop','debug_drain','debug_exit','monotonic',('wait',1.5),'poll','popen_close','members','job_close'])
        self.assertEqual(result['cleanup']['cleanup_wait_start'],10.0)
        self.assertEqual(result['cleanup']['cleanup_wait_deadline'],12.0)
        self.assertEqual(result['cleanup']['ledger_shield']['first_observed_cleanup_failure']['message'],str(cleanup_error))
        value={};parent._refresh_parent_failure_fields(value,ledger,result)
        self.assertEqual(value['first_operation_failure']['message'],str(execution))
        self.assertEqual(len(value['ledger_secondary_failure_facts']),2)
        with self.assertRaises(ValueError):parent._require_parent_cleanup_guard_complete(result)
        saved(self._testMethodName, original_first_cause_preserved=True,first_failure=value['first_operation_failure'],
            ledger_secondary_count=2,cleanup_returned=True,wrapper_invocations=1,original_invocations=1,
            original_shared_horizon_seconds=2,wait_timeout=1.5,debug_precedes_wait=True,original_trace=trace)

    def test_parent_nonledger_escape_adapter_fault_token_spend_and_returned_postveto(self):
        primary=RuntimeError('original cleanup start failure')
        original,process,job,closer,debug,clock,trace=parent_original_fixture(first_time_error=primary)
        token=shield.CleanupAttempt()
        with self.assertRaises(RuntimeError) as caught:
            parent._guarded_parent_cleanup(original,process,job,None,closer,lambda stage,error:None,
                debug,clock,None,shield_module=shield,attempt=token,collector=spans_module.SpanCollector(Timer()))
        self.assertIs(caught.exception,primary);partial=primary.parent_cleanup_guard_partial
        self.assertFalse(partial['cleanup_returned']);self.assertIsNone(partial['cleanup'])
        self.assertFalse(partial['cleanup_partial']['original_cleanup_returned'])
        self.assertEqual(partial['original_invocations'],1);self.assertEqual(trace,['monotonic'])
        calls=[];original=lambda *args,**kwargs:(calls.append('original'),dict(marker='returned'))[1]
        result=parent._guarded_parent_cleanup(original,None,None,None,None,lambda stage,error:None,
            shield_module=shield,attempt=shield.CleanupAttempt(),collector=spans_module.SpanCollector(Timer([1,OSError('endpoint failed')])) )
        self.assertTrue(result['cleanup_returned']);self.assertEqual(result['cleanup']['marker'],'returned');self.assertEqual(calls,['original'])
        with self.assertRaises(ValueError):parent._require_parent_cleanup_guard_complete(result)
        ledger=parent.ParentFailureLedger(lambda stage,error:None);post=OSError('later final QPC failure');ledger.record('final_clock',post)
        value={};parent._refresh_parent_failure_fields(value,ledger,result)
        self.assertTrue(value['cleanup_returned']);self.assertIs(ledger.first_error,post)
        token=shield.CleanupAttempt();calls.clear();adapter_error=OSError('adapter before original operation')
        collector=spans_module.SpanCollector(Timer())
        with mock.patch.object(collector,'observe',side_effect=adapter_error):
            with self.assertRaises(OSError) as caught:
                parent._guarded_parent_cleanup(original,None,None,None,None,lambda stage,error:None,
                    shield_module=shield,attempt=token,collector=collector)
        self.assertIs(caught.exception,adapter_error);self.assertEqual(calls,['original']);self.assertTrue(token.consumed)
        self.assertTrue(adapter_error.parent_cleanup_guard_partial['cleanup_returned'])
        with self.assertRaises(ValueError):
            parent._guarded_parent_cleanup(original,None,None,None,None,lambda stage,error:None,
                shield_module=shield,attempt=token,collector=spans_module.SpanCollector(Timer()))
        self.assertEqual(calls,['original'])
        cleanup_adapter_cases=[]
        for behavior in ('swallow','replace'):
            original_error=RuntimeError('original nonledger cleanup error '+behavior)
            replacement=OSError('secondary cleanup adapter replacement');invocations=[]
            def original_failure(*args,**kwargs):invocations.append('original');raise original_error
            def malicious(stage,parent_stage,operation,validate,*,critical):
                try:operation()
                except BaseException:
                    if behavior=='replace':raise replacement
                    return None
                raise AssertionError('Scripted cleanup error required')
            token=shield.CleanupAttempt();collector=spans_module.SpanCollector(Timer())
            with mock.patch.object(collector,'observe',side_effect=malicious):
                with self.assertRaises(RuntimeError) as error:
                    parent._guarded_parent_cleanup(original_failure,None,None,None,None,lambda stage,error:None,
                        shield_module=shield,attempt=token,collector=collector)
            self.assertIs(error.exception,original_error);self.assertEqual(invocations,['original']);self.assertTrue(token.consumed)
            partial=original_error.parent_cleanup_guard_partial
            self.assertFalse(partial['cleanup_returned']);self.assertIsNone(partial['cleanup'])
            self.assertEqual(partial['original_invocations'],1)
            self.assertFalse(partial['cleanup_partial']['original_cleanup_returned'])
            if behavior=='replace':self.assertEqual(partial['secondary_failure_facts'][0]['message'],str(replacement))
            cleanup_adapter_cases.append(dict(behavior=behavior,original_error_identity=True,
                original_invocations=1,token_consumed=True,cleanup_returned=False))
        outer=importlib.import_module('assets.probe_development_sampling_native_model_init_v11')
        owner_checks=[]
        for stage,check in (('parent_check_total',lambda operation,timing:parent._observe_parent_guard_check(operation,timing)),
                ('outer_watchdog_check_total',lambda operation,timing:outer._observe_outer_watchdog_check(operation,timing,parent_api=parent))):
            original_value=dict(synthetic_owner_tick=123);invocations=[]
            operation=lambda:(invocations.append('check'),original_value)[1]
            timing=timing_module.GuardTiming(Timer())
            self.assertIs(check(operation,timing),original_value);self.assertEqual(invocations,['check'])
            self.assertEqual(timing.receipt()['stage_stats'][stage]['completed'],1)
            invocations.clear();timing=timing_module.GuardTiming(Timer([1,OSError('owner endpoint failed')]))
            with self.assertRaises(ValueError) as error:check(operation,timing)
            self.assertEqual(invocations,['check'])
            self.assertTrue(error.exception.parent_guard_partial['operation_returned'])
            self.assertEqual(error.exception.parent_guard_partial['operation_facts'],original_value)
            owner_primary=OSError('original '+stage+' failure')
            def failing_owner():
                invocations.append('check');raise owner_primary
            invocations.clear()
            with self.assertRaises(OSError) as error:check(failing_owner,timing_module.GuardTiming(Timer()))
            self.assertIs(error.exception,owner_primary);self.assertEqual(invocations,['check'])
            self.assertFalse(owner_primary.parent_guard_partial['operation_returned'])
            owner_checks.append(dict(stage=stage,normal_original_value_identity=True,
                original_error_identity=True,diagnostic_veto_preserved_returned_facts=True,operation_calls_per_case=1))
        outer_calls=[]
        def outer_original(process,job,closer,remember):
            outer_calls.append('original');return dict(marker='outer returned',ledger_failure_facts=[])
        outer_token=shield.CleanupAttempt();outer_timing=timing_module.GuardTiming(Timer())
        outer_result=outer._guarded_outer_cleanup(outer_original,None,None,None,lambda stage,error:None,
            parent_api=parent,shield_module=shield,attempt=outer_token,guard_timing=outer_timing)
        self.assertEqual(outer._require_outer_cleanup_guard_complete(outer_result)['status'],'OUTER_CLEANUP_WIRING_FACTS_CONSISTENT')
        self.assertEqual(outer_calls,['original']);self.assertTrue(outer_token.consumed)
        self.assertEqual(outer_result['diagnostic_spans']['stage_stats']['outer_cleanup_total']['completed'],1)
        for endpoints in ([OSError('precleanup diagnostic failed'),20],[10,OSError('postcleanup diagnostic failed')]):
            outer_calls.clear();outer_result=outer._guarded_outer_cleanup(outer_original,None,None,None,lambda stage,error:None,
                parent_api=parent,shield_module=shield,attempt=shield.CleanupAttempt(),
                guard_timing=timing_module.GuardTiming(Timer(endpoints)))
            self.assertEqual(outer_calls,['original']);self.assertTrue(outer_result['cleanup_returned'])
            self.assertEqual(outer_result['cleanup']['marker'],'outer returned')
            with self.assertRaises(ValueError):outer._require_outer_cleanup_guard_complete(outer_result)
        outer_error=OSError('original outer cleanup escape');outer_calls.clear()
        def outer_escape(process,job,closer,remember):outer_calls.append('original');raise outer_error
        with self.assertRaises(OSError) as error:
            outer._guarded_outer_cleanup(outer_escape,None,None,None,lambda stage,error:None,
                parent_api=parent,shield_module=shield,attempt=shield.CleanupAttempt(),guard_timing=timing_module.GuardTiming(Timer()))
        self.assertIs(error.exception,outer_error);self.assertEqual(outer_calls,['original'])
        self.assertFalse(outer_error.parent_cleanup_guard_partial['cleanup_returned'])
        outer_execution=OSError('first outer execution cause');outer_ledger_error=OSError('outer ledger failed')
        def original_ledger(stage,error):raise outer_ledger_error
        outer_ledger=parent.ParentFailureLedger(original_ledger);outer_ledger.record('outer_execution',outer_execution)
        def outer_operation_fault(process,job,closer,remember):
            remember('outer_hard_stop',RuntimeError('later original outer stop fault'))
            return dict(marker='outer returned with faults',ledger_failure_facts=[])
        outer_result=outer._guarded_outer_cleanup(outer_operation_fault,None,None,None,outer_ledger.cleanup_remember,
            parent_api=parent,shield_module=shield,attempt=shield.CleanupAttempt(),guard_timing=timing_module.GuardTiming(Timer()))
        self.assertIs(outer_ledger.first_error,outer_execution)
        self.assertEqual(len(outer_result['cleanup']['ledger_shield']['ledger_callback_failure_facts']),1)
        with self.assertRaises(ValueError):outer._require_outer_cleanup_guard_complete(outer_result)
        saved(self._testMethodName, original_error_identity_preserved=True,escape_cleanup_returned=False,
            escape_original_calls=1,nonledger_escape_physical_facts_unknown=True,returned_before_endpoint_veto=True,
            returned_before_final_clock_veto=True,preoperation_adapter_fallback_original_calls=1,token_retry_original_calls=0,
            malicious_cleanup_adapter_cases=cleanup_adapter_cases,
            actual_owner_check_seams=owner_checks,outer_cleanup_normal_original_calls=1,
            outer_cleanup_stage_completed=1,outer_cleanup_preendpoint_fault_kept_returned_facts=True,
            outer_cleanup_postendpoint_fault_kept_returned_facts=True,
            outer_original_escape_identity=True,outer_escape_cleanup_returned=False,
            outer_execution_first_error_preserved=True,outer_shield_ledger_secondary_count=1)

    def test_monitor_hash_scopes_registry_types_and_unissued_model_entries(self):
        admission=importlib.import_module('assets.development_sampling_model_init_admission_v11')
        monitor=importlib.import_module('assets.development_sampling_actual_model_monitor_v11')
        for token in (None,{},types.SimpleNamespace(),type('ModelInitCapability',(),{})()):
            with self.assertRaises(ValueError):admission.require_model_init_capability(token)
        with self.assertRaises(ValueError):admission.ModelInitCapability()
        with self.assertRaises(ValueError):monitor.ActualModelMonitor()
        state_hash=node('assets/development_sampling_source_bound_model_init_backend_v11.py','SourceBoundModelInitBackend.state_hash')
        old_hash=node('assets/development_sampling_source_bound_model_init_backend_v10.py','SourceBoundModelInitBackend.state_hash')
        self.assertEqual(ast.dump(state_hash,include_attributes=False),ast.dump(old_hash,include_attributes=False))
        action=node('assets/development_sampling_actual_model_monitor_v11.py','ActualModelMonitor.action')
        old_action=node('assets/development_sampling_actual_model_monitor_v10.py','ActualModelMonitor.action')
        for imported in ast.walk(action):
            if isinstance(imported,ast.ImportFrom):
                for alias in imported.names:
                    alias.name=next((old for old,new in MIGRATIONS if alias.name==new),alias.name)
        self.assertEqual(ast.dump(action,include_attributes=False),ast.dump(old_action,include_attributes=False))
        self.assertIn('loaded_model',raw_source('assets/development_sampling_source_bound_model_init_backend_v11.py').decode())
        self.assertIn('terminal_model',raw_source('assets/development_sampling_source_bound_model_init_backend_v11.py').decode())
        self.assertEqual(admission.describe()['stage'],'UNISSUED')
        self.assertFalse(admission.describe()['full_job_authority'])
        saved(self._testMethodName, forged_token_cases=4,constructors_refused=2,hash_scope_source_parity=True,
            action_source_parity=True,loaded_and_terminal_hash_scopes_preserved=True,entry_stage='UNISSUED')

    def test_reserved_native_namespace_disabled_entries_and_default_cpu_dispatch_pure(self):
        native_namespace=ROOT/'logs/e221_full_guard_native_candidate_20261012'
        self.assertFalse(native_namespace.exists());self.assertFalse(boot.NATIVE_ACTIVATION_ENABLED)
        actor_modules=[importlib.import_module('assets.'+name) for name in (
            'development_sampling_native_model_init_worker_v11','probe_development_sampling_native_model_init_v11')]
        with ExitStack() as stack:
            for owner,method in ((Path,'read_bytes'),(Path,'open'),(Path,'lstat'),(Path,'stat'),(os,'lstat'),(os,'stat')):
                stack.enter_context(mock.patch.object(owner,method,side_effect=AssertionError('staged/default touched filesystem')))
            for entry in (boot.load,parent.run,actor_modules[0].run,actor_modules[1].prepare,
                    actor_modules[1].controls,actor_modules[1].run,actor_modules[1].archive):
                with self.assertRaises((ValueError,RuntimeError)):entry()
            for stage in ('prepare','controls','archive'):
                stack.enter_context(mock.patch.object(driver,stage,side_effect=AssertionError('automatic CPU stage')))
            for args,expected in (([],0),(['--describe'],0),(['--native-resource'],2),(['--run-model'],2)):
                with mock.patch.object(driver.sys,'argv',['driver']+args),redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(driver.main(),expected)
                if expected==0:
                    value=json.loads(output.getvalue());self.assertFalse(value['actual_authority']);self.assertFalse(value['full_model_protocol_issued'])
        p=protocol();self.assertFalse(p['full_model_protocol_issued'])
        self.assertFalse(p['native_activation_enabled']);self.assertEqual(p['native_attempts_allowed'],0)
        self.assertEqual(p['control_attempts_allowed'],1)
        self.assertEqual(len(p['control_cases']),8)
        saved(self._testMethodName, native_namespace_created=False,native_activation_enabled=False,
            direct_staged_entries_refused=7,default_or_invalid_dispatches=4,model_protocol_issued=False,native_attempts_allowed=0)
