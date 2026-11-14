"""Eight source-bound synthetic guard controls; never native/GPU evidence.

Only source bytes are read. Selected original functions use closed fake leaves,
scripted ticks, and fake cleanup objects. No old suite, benchmark, native API,
thread, process, model, checkpoint payload or physical release is executed.
"""
import ast
import builtins
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_full_guard_protocol_v1 as support
from assets import development_sampling_cleanup_ledger_shield_v1 as shield
from assets import probe_development_sampling_full_guard_protocol_v1 as driver

ROOT = Path(__file__).absolute().parents[2]
THIS = 'tests/regression/development_sampling_full_guard_protocol_v1_checks.py'


def sources(names):
    raw = {name:(ROOT/name).read_bytes() for name in names}
    rows = {name:dict(path=name, bytes=len(value), sha256=hashlib.sha256(value).hexdigest())
            for name, value in raw.items()}
    return raw, rows


def bundle():
    return support.load_bound_sources(*sources(support.source_names()))


def attempts(guard, stage):
    return guard.leaf_counts.get(stage, {}).get('attempted', 0)


def selection(path, dotted):
    node = ast.parse((ROOT/path).read_bytes(), filename=path)
    for name in dotted.split('.'):
        node = next(child for child in node.body if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and child.name == name)
    return node


def calls(node, target):
    return sum(isinstance(child, ast.Call) and ast.unparse(child.func) == target for child in ast.walk(node))


def outer_cleanup_fixture():
    path = 'assets/development_sampling_native_reference_support_v2.py'
    raw, rows = sources((path,)); trace = []; values = iter((1.0, 1.4))
    def fail(stage, error): trace.append(('ledger', stage)); raise error
    def timed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name != 'time' or level or fromlist: raise AssertionError('Closed fake time import only')
        return types.SimpleNamespace(monotonic=lambda:next(values), sleep=lambda duration:trace.append(('sleep', duration)))
    safe = dict(vars(builtins)); safe['__import__'] = timed_import
    namespace = dict(__builtins__=safe)
    nodes = [selection(path, name) for name in ('failure', 'cleanup_original')]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), namespace)
    def require(value, message):
        if not value: raise ValueError(message)
    namespace['require'] = require
    primary = OSError('original outer stop refusal')
    def hard_stop(): trace.append(('hard_stop',)); raise primary
    job = types.SimpleNamespace(hard_stop=hard_stop, members=lambda:[], close=lambda:trace.append(('job_close',)))
    process = types.SimpleNamespace(poll=lambda:0, kill=lambda:trace.append(('kill',)),
        wait=lambda timeout:trace.append(('wait', timeout)))
    closer = lambda original:trace.append(('popen_close',))
    return namespace['cleanup_original'], process, job, closer, fail, trace, primary, rows[path]


class FullGuardProtocolChecks(unittest.TestCase):
    def test_original_check_order_and_zero_two_wait_success_cardinality(self):
        bound = bundle()
        expected = ['clock.sample', 'clock.receipt', 'identity.check_plan', 'observer.OWNER', 'observer.WORKER',
            'native.in_job', 'clock.sample', 'clock.receipt', 'stop.lstat', 'rss', 'export_bytes', 'native.members',
            'query.set_last_error', 'query.flags', 'export_bytes', 'clock.sample', 'clock.receipt', 'stop.lstat']
        first = support.build_synthetic_guard(bound)
        remaining = first.check('success0')
        self.assertEqual([row['stage'] for row in first.trace], expected)
        self.assertIs(type(remaining), float)
        self.assertEqual(first.state['singleton_barrier_last']['waits'], 0)
        self.assertEqual(first.state['identity_pass_invocations'], 1)
        self.assertEqual(first.state['process_observer_invocations'], 2)
        for waits, guard in ((0, first), (2, support.build_synthetic_guard(bound,
                config=dict(members=[[101, 103], [101, 103], [101]])))):
            if waits: guard.check('success2')
            self.assertEqual(attempts(guard, 'clock.sample'), 2*waits+3)
            self.assertEqual(attempts(guard, 'stop.lstat'), 2*waits+2)
            self.assertEqual(attempts(guard, 'export_bytes'), 2*waits+2)
            self.assertEqual(attempts(guard, 'native.members'), waits+1)
            self.assertEqual(attempts(guard, 'sleep'), waits)
            self.assertIsNone(guard.state['failure'])
            stop_rows = [row for row in guard.trace if row['stage'] == 'stop.lstat']
            self.assertTrue(all(not row['returned'] and row['failure']['type'] == 'FileNotFoundError' for row in stop_rows))
        first.check('fresh_second_pass')
        self.assertEqual(first.state['identity_pass_invocations'], 2)
        self.assertEqual(first.state['process_observer_invocations'], 4)
        self.assertEqual(attempts(first, 'export_bytes'), 4)
        self.assertTrue(first.receipt()['synthetic_only']); self.assertFalse(first.receipt()['actual_authority'])

    def test_static_monitor_layers_and_real_span_returned_veto_nested_nonadditivity(self):
        raw, bindings = sources(driver.SOURCE_NAMES)
        with mock.patch.object(driver, 'source_payloads', return_value=(raw, bindings)):
            graph, plan = driver.source_plans({})
        self.assertEqual((graph['normal_monitor_check_minimum_worker_full_gates_static'],
            graph['tensor_hash_callback_minimum_worker_full_gates_static']), (5, 1))
        self.assertTrue(graph['static_counts_are_not_measured_native_cost'])
        self.assertFalse(plan['inclusive_parent_spans_added_to_children'])
        self.assertFalse(plan['extra_QPC_samples_for_diagnostic_endpoints_allowed'])
        monitor = 'assets/development_sampling_actual_model_monitor_v10.py'
        clock = 'assets/development_sampling_owned_clock_v1.py'
        self.assertEqual(calls(selection(monitor, '_InitGuard.check'), 'self.entry.check'), 1)
        self.assertEqual(calls(selection(clock, 'Guard.check'), 'self._sample'), 2)
        self.assertEqual(calls(selection(monitor, 'ActualModelMonitor.tensor_hash_check'), 'self._native.check'), 1)
        returned = dict(synthetic=True); parent_timer, child_timer = iter((0, 100)), iter((10, 40))
        child = []
        def parent_operation():
            child.append(driver.observe_span('child', 'parent', lambda:returned, lambda:next(child_timer), lambda facts:None, lambda:None))
            return dict(child=child[0])
        parent = driver.observe_span('parent', None, parent_operation, lambda:next(parent_timer), lambda facts:None, lambda:None)
        self.assertEqual((parent['elapsed_ns'], child[0]['elapsed_ns']), (100, 30))
        self.assertTrue(parent['complete']); self.assertTrue(child[0]['complete'])
        veto = OSError('original diagnostic after veto')
        def after(): raise veto
        values = iter((100, 150))
        with self.assertRaises(OSError) as caught:
            driver.observe_span('after_veto', None, lambda:returned, lambda:next(values), lambda facts:None, after)
        self.assertIs(caught.exception, veto); saved = veto.diagnostic_span_partial
        self.assertTrue(saved['operation_returned']); self.assertIs(saved['operation_facts'], returned)
        self.assertTrue(saved['elapsed_ns_known']); self.assertFalse(saved['complete'])
        end_error = OSError('original diagnostic end clock refusal'); timer_calls = []
        def broken_timer():
            timer_calls.append(True)
            if len(timer_calls) == 2: raise end_error
            return 10
        def nested_error():
            return driver.observe_span('failed_child', 'failed_parent', lambda:returned, broken_timer, lambda facts:None, lambda:None)
        with self.assertRaises(OSError) as caught:
            driver.observe_span('failed_parent', None, nested_error, lambda:0, lambda facts:None, lambda:None)
        self.assertIs(caught.exception, end_error)
        self.assertEqual([row['stage_id'] for row in end_error.diagnostic_span_partials], ['failed_child', 'failed_parent'])
        self.assertIs(end_error.diagnostic_span_partial['operation_facts'], returned)
        self.assertTrue(end_error.diagnostic_span_partial['operation_returned'])
        self.assertFalse(end_error.diagnostic_span_partial['elapsed_ns_known'])
        self.assertFalse(end_error.diagnostic_span_partials[1]['operation_returned'])

    def test_typed_stop_exact_position_late_veto_and_captured_terminal_latch(self):
        bound = bundle(); guard = support.build_synthetic_guard(bound, config=dict(stop=True))
        with self.assertRaisesRegex(RuntimeError, 'OWNED_STOP'): guard.check('early_budget_stop')
        self.assertEqual(attempts(guard, 'clock.sample'), 2)
        self.assertEqual(attempts(guard, 'observer.OWNER'), 1); self.assertEqual(attempts(guard, 'observer.WORKER'), 1)
        for stage in ('rss', 'export_bytes', 'native.members', 'sleep', 'query.flags'): self.assertEqual(attempts(guard, stage), 0)
        first_count = attempts(guard, 'stop.lstat')
        self.assertTrue(guard.bound['_stop'](guard.state))
        self.assertEqual(attempts(guard, 'stop.lstat'), first_count)
        good = copy.deepcopy(guard.state['stop_observation']['capture']['value'])
        for change in (dict(owner_nonce='c'*32), dict(owner_pid=True), dict(owner_native_create_time_100ns=True),
                dict(owner_native_create_time_100ns=10001), dict(stop=1), dict(extra=True)):
            bad = support.build_synthetic_guard(bound, config=dict(stop=good | change))
            with self.assertRaisesRegex(RuntimeError, 'Exact original owner typed STOP'): bad.check('bad_stop')
            self.assertIsNone(bad.state['stop_observation']); self.assertEqual(attempts(bad, 'export_bytes'), 0)
        late = support.build_synthetic_guard(bound, config=dict(stop=['absent', True]))
        with self.assertRaisesRegex(RuntimeError, 'OWNED_STOP'): late.check('late_stop')
        self.assertEqual(attempts(late, 'clock.sample'), 3); self.assertEqual(attempts(late, 'export_bytes'), 2)
        self.assertEqual(attempts(late, 'native.members'), 1)

    def test_raw_clock_domain_regression_inclusive_deadlines_and_cleanup_observation_only(self):
        bound = bundle(); template = support.build_synthetic_guard(bound).state['last_sample']
        drift = dict(template, tick=101, frequency_hz=11)
        for ticks, committed in (([drift], 100), ([99], 100), ([110, 109], 110)):
            guard = support.build_synthetic_guard(bound, config=dict(ticks=ticks))
            with self.assertRaises(BaseException): guard.check('domain_or_regression')
            self.assertEqual(guard.state['last_tick'], committed)
            self.assertTrue(guard.trace[0]['returned']); self.assertEqual(attempts(guard, 'export_bytes'), 0)
        for ticks, exports, stops in (([2500], 0, 0), ([110, 2500], 0, 0), ([110, 120, 2500], 2, 1)):
            guard = support.build_synthetic_guard(bound, config=dict(ticks=ticks))
            with self.assertRaisesRegex(RuntimeError, 'inclusive model-init deadline'): guard.check('deadline')
            self.assertEqual(guard.state['last_tick'], 2500); self.assertEqual(guard.state['trace'][-1]['sample']['tick'], 2500)
            self.assertEqual(attempts(guard, 'export_bytes'), exports); self.assertEqual(attempts(guard, 'stop.lstat'), stops)
        short = copy.deepcopy(support.build_synthetic_guard(bound).state['context']['descriptor'])
        short.update(wall_seconds=5, owner_deadline_tick=150)
        guard = support.build_synthetic_guard(bound, config=dict(descriptor=short, ticks=[150]))
        with self.assertRaisesRegex(RuntimeError, 'inclusive model-init deadline'): guard.check('earlier_owner')
        self.assertEqual(attempts(guard, 'identity.check_plan'), 0)
        guard = support.build_synthetic_guard(bound, config=dict(ticks=[2500, 2501]))
        with self.assertRaises(RuntimeError): guard.check('normal_expired')
        primary = guard.state['failure']; value = guard.cleanup_sample('cleanup_after_expiry')
        self.assertEqual(value['tick'], 2501); self.assertIs(guard.state['failure'], primary)
        self.assertTrue(guard.state['trace'][-1]['cleanup_clock_observation_only'])
        self.assertEqual(attempts(guard, 'identity.check_plan'), 0)

    def test_identity_system_path_owner_worker_birth_argv_and_job_veto_prefixes(self):
        bound = bundle(); first = PermissionError('original identity refusal')
        guard = support.build_synthetic_guard(bound, config=dict(failures={'identity.check_plan':first}))
        with self.assertRaises(PermissionError) as caught: guard.check('identity_fail')
        self.assertIs(caught.exception, first); self.assertEqual(guard.state['identity_pass_invocations'], 0)
        self.assertEqual(guard.state['process_observer_invocations'], 0)
        path = support.build_synthetic_guard(bound, config=dict(sys_path=['unbound-path']))
        with self.assertRaisesRegex(RuntimeError, 'Only original base'): path.check('path_fail')
        self.assertEqual(path.state['identity_pass_invocations'], 1); self.assertEqual(path.state['process_observer_invocations'], 0)
        for role in ('OWNER', 'WORKER'):
            identity = copy.deepcopy(support.build_synthetic_guard(bound).state['context'][role.lower()])
            for field, replacement in (('native_create_time_100ns', 999), ('image', 'other-image'), ('pid', 999)):
                changed = dict(identity, **{field:replacement})
                guard = support.build_synthetic_guard(bound, config=dict(identities={role:changed}))
                with self.assertRaisesRegex(RuntimeError, 'live owner/worker'): guard.check('birth_or_image')
                self.assertEqual(guard.state['process_observer_invocations'], 2); self.assertEqual(attempts(guard, 'native.in_job'), 0)
            guard = support.build_synthetic_guard(bound, config=dict(argv={role:['bad-argv']}))
            with self.assertRaisesRegex(RuntimeError, 'live owner/worker'): guard.check('argv')
            self.assertEqual(guard.state['process_observer_invocations'], 2)
        guard = support.build_synthetic_guard(bound, config=dict(in_job=False))
        with self.assertRaisesRegex(ValueError, 'Job membership veto'): guard.check('job')
        self.assertEqual(attempts(guard, 'stop.lstat'), 0); self.assertEqual(attempts(guard, 'native.members'), 0)

    def test_membership_query_flags_rss_export_caps_and_original_partial_prefix(self):
        bound = bundle()
        for members in ([101, 101], [102], [True, 101], [101, 102, 103, 104]):
            guard = support.build_synthetic_guard(bound, config=dict(members=[members]))
            with self.assertRaises(ValueError): guard.check('members')
            self.assertIsNone(guard.state['singleton_barrier_last'])
            self.assertEqual(guard.state['singleton_barrier_calls'], 0); self.assertEqual(attempts(guard, 'query.flags'), 0)
        guard = support.build_synthetic_guard(bound, config=dict(flags=1))
        with self.assertRaisesRegex(RuntimeError, 'non-inheritable query'): guard.check('flags')
        self.assertEqual(attempts(guard, 'export_bytes'), 1); self.assertEqual(attempts(guard, 'clock.sample'), 2)
        template = support.build_synthetic_guard(bound)
        rss_cap = template.bound['DIAGNOSTIC_CAPS']['host_rss_bytes']
        export_cap = template.bound['CAPS']['raw_export_bytes']-template.state['support'].SEAL_RESERVE
        exact = support.build_synthetic_guard(bound, config=dict(rss=rss_cap, export_bytes=export_cap))
        exact.check('exact_caps'); self.assertEqual(exact.state['peak_rss_bytes'], rss_cap)
        for config, message in ((dict(rss=rss_cap+1), 'RSS cap while waiting'), (dict(export_bytes=export_cap+1), 'export cap while waiting')):
            guard = support.build_synthetic_guard(bound, config=config)
            with self.assertRaisesRegex(RuntimeError, message): guard.check('over_caps')
            self.assertEqual(attempts(guard, 'native.members'), 0); self.assertEqual(attempts(guard, 'query.flags'), 0)
        observer_error = OSError('original observer failure')
        observer_error.process_basic_information_receipt = dict(status='PARENT_QUERY_FAILED')
        observer_error.native_observer_close_failure = dict(close_handle_checked=False)
        guard = support.build_synthetic_guard(bound, config=dict(failures={'observer.OWNER':observer_error}))
        with self.assertRaises(OSError) as caught: guard.check('observer_partial')
        self.assertIs(caught.exception, observer_error); self.assertEqual(guard.state['process_observer_invocations'], 1)
        last = guard.state['process_parent_query_receipts'][-1]
        self.assertFalse(last['returned']); self.assertEqual(last['process_basic_information_receipt'], observer_error.process_basic_information_receipt)
        self.assertEqual(last['native_observer_close_failure'], observer_error.native_observer_close_failure)
        self.assertEqual(attempts(guard, 'observer.WORKER'), 0)

    def test_first_failure_dictionary_closed_bindings_and_pure_default_refuse_native(self):
        raw, bindings = sources(support.source_names()); bound = support.load_bound_sources(raw, bindings)
        a, b = OSError('first identity cause'), PermissionError('second identity cause')
        guard = support.build_synthetic_guard(bound, config=dict(failures={'identity.check_plan':[a, b]}))
        with self.assertRaises(OSError) as caught: guard.check('first')
        self.assertIs(caught.exception, a); primary = guard.state['failure']
        with self.assertRaises(PermissionError) as caught: guard.check('second')
        self.assertIs(caught.exception, b); self.assertIs(guard.state['failure'], primary)
        self.assertEqual(primary, dict(type='OSError', message=str(a), stage='first'))
        self.assertIs(guard.last_error, b)
        name = support.source_names()[0]
        bad = copy.deepcopy(bindings); bad[name]['sha256'] = '0'*64
        with self.assertRaises(ValueError): support.load_bound_sources(raw, bad)
        with self.assertRaises(ValueError): support.load_bound_sources(dict(raw, extra=b'x'), bindings)
        with self.assertRaises(ValueError): support.build_synthetic_guard(bound, config=dict(unrecognized=True))
        touched = []
        def denied(*args, **kwargs): touched.append(True); raise AssertionError('Pure default touched IO or native')
        with ExitStack() as stack:
            for owner, attr in ((Path, 'read_bytes'), (Path, 'open'), (Path, 'stat'), (Path, 'lstat'),
                    (os, 'stat'), (os, 'lstat'), (builtins, 'open')):
                stack.enter_context(mock.patch.object(owner, attr, denied))
            for name in ('prepare', 'controls', 'replay', 'archive'): stack.enter_context(mock.patch.object(driver, name, denied))
            self.assertEqual(support.describe()['timing_kind'], 'SCRIPTED_LOGICAL_TICKS_NOT_NATIVE_ELAPSED')
            self.assertFalse(shield.describe()['physical_release_certified'])
            for args, code in (([], 0), (['--describe'], 0), (['--unknown'], 2), (['--replay', '--replay'], 2)):
                output = io.StringIO()
                with mock.patch.object(driver.sys, 'argv', ['fake-driver']+args), redirect_stdout(output): self.assertEqual(driver.main(), code)
                if code == 0: self.assertFalse(json.loads(output.getvalue())['actual_authority'])
        self.assertEqual(touched, [])
        parsed = ast.parse((ROOT/THIS).read_bytes())
        cls = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == 'FullGuardProtocolChecks')
        self.assertEqual(len([node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]), 8)
        self.assertEqual(driver.CASE_NAMES, support.CASE_NAMES)
        self.assertEqual(support.describe()['monitor_full_gate_count_kind'], 'STATIC_SOURCE_GRAPH_ONLY')
        self.assertFalse(support.describe()['monitor_full_gate_count_replayed'])

    def test_old_parent_ledger_escape_shield_continuation_outer_protection_and_one_attempt(self):
        bound = bundle()
        old = support.run_case('parent_unshielded_ledger_failure', bound)
        new = support.run_case('parent_shielded_ledger_failure', bound)
        self.assertTrue(old['outcome_matches_expected']); self.assertTrue(new['outcome_matches_expected'])
        self.assertFalse(old['operation_returned']); self.assertIsNone(old['facts'])
        self.assertTrue(new['operation_returned']); self.assertFalse(new['physical_release_certified'])
        shielded = new['facts']; self.assertEqual(shielded['cleanup_wait_start'], 1.0)
        self.assertEqual(shielded['cleanup_wait_deadline'], 3.0)
        self.assertEqual(shielded['ledger_shield_status'], 'RETURNED_WITH_LEDGER_FAILURES')
        trace = [row['stage'] for row in new['receipt']['trace']]
        self.assertLess(trace.index('parent.job.hard_stop'), trace.index('parent.popen.wait'))
        self.assertLess(trace.index('parent.popen.close'), trace.index('parent.job.close'))
        original, process, job, closer, ledger, operations, primary, row = outer_cleanup_fixture()
        result = original(process, job, closer, ledger)
        self.assertEqual(result['failure_facts'][0]['type'], 'OSError')
        self.assertEqual(result['ledger_failure_facts'][0]['type'], 'OSError')
        self.assertEqual([entry[0] for entry in operations], ['hard_stop', 'ledger', 'wait', 'popen_close', 'job_close'])
        self.assertAlmostEqual(operations[2][1], 1.6)
        self.assertEqual(result['cleanup_wait_horizon_seconds'], 2)
        token = shield.CleanupAttempt(); invoked = []
        def original_once(*args, **kwargs): invoked.append(True); return dict(synthetic=True)
        result = shield.cleanup_with_guarded_ledger(original_once, None, None, None, None, lambda stage, error:None, attempt=token)
        self.assertTrue(token.consumed); self.assertEqual(result['ledger_shield_status'], 'RETURNED_CLEANUP_FACTS')
        with self.assertRaises(ValueError):
            shield.cleanup_with_guarded_ledger(original_once, None, None, None, None, lambda stage, error:None, attempt=token)
        self.assertEqual(invoked, [True])
        token = shield.CleanupAttempt()
        with self.assertRaises(ValueError): shield.cleanup_with_guarded_ledger(None, None, None, None, None, None, attempt=token)
        self.assertTrue(token.consumed)
        escaped = OSError('original nonledger cleanup escape')
        def fail_original(*args, **kwargs): raise escaped
        with self.assertRaises(OSError) as caught:
            shield.cleanup_with_guarded_ledger(fail_original, None, None, None, None, lambda stage, error:None, attempt=shield.CleanupAttempt())
        self.assertIs(caught.exception, escaped); self.assertFalse(escaped.cleanup_ledger_shield_partial['original_cleanup_returned'])
        self.assertIsNone(escaped.cleanup_ledger_shield_partial['original_cleanup_facts'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
