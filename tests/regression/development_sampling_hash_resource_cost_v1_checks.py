"""Six CPU-only source-bound controls for E213 resource cost diagnosis.

Only selected production AST executes, with fake readers, clocks and handles.
These controls do not call the native observer, open a real process, load a
framework, model, GPU or scientific array, or grant later native execution.
Saved E212 checks are immutable custody and are not rerun by this module.
"""
import ast
import builtins
import copy
import hashlib
import json
from pathlib import Path
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'logs/e213_hash_resource_cpu_20261012'
PREVIOUS = ROOT / 'logs/e212_hash_guard_model_init_20261012'
DRIVER = 'assets/probe_development_sampling_hash_resource_cost_v1.py'
PHASE = 'assets/development_sampling_model_init_phase_plan_v1.py'
OBSERVER = 'assets/development_sampling_process_observer_v1.py'
IDENTITY = 'assets/development_sampling_identity_plan_v1.py'
EXPORT = 'assets/development_sampling_export_size_v1.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v9.py'
THIS_CONTROL = 'tests/regression/development_sampling_hash_resource_cost_v1_checks.py'
ORIGINAL_RECORD = 'paper-workbench/records/2026-10-12-hash-guard-model-init.md'


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def dump(node):
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def top_function(tree, name):
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(found) != 1:
        raise AssertionError('One explicit function: ' + name)
    return found[0]


def source_class(tree, name):
    found = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(found) != 1:
        raise AssertionError('One explicit class: ' + name)
    return found[0]


def assignments(tree):
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)}


def literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [literal(value) for value in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else set(values) if isinstance(node, ast.Set) else values
    if isinstance(node, ast.Dict):
        return {literal(key): literal(value) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        return literal(node.left) << literal(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return literal(node.left) * literal(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return literal(node.left) - literal(node.right)
    raise AssertionError('Closed literal expected: ' + dump(node))


def compile_nodes(nodes, namespace, filename):
    module = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(module, filename, 'exec'), namespace)
    return namespace


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_snapshot(relative):
    path = ROOT / relative
    first = path.stat()
    raw = path.read_bytes()
    final = path.stat()
    def identity(info):
        return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                    mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
    if identity(first) != identity(final) or len(raw) != first.st_size:
        raise AssertionError('One unchanged raw fixture')
    return dict(binding=dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                identity=identity(final))


def imported_modules(tree):
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append(node.module)
            if node.module == 'assets':
                result.extend(alias.name for alias in node.names)
    return result


class FakeTimer:
    def __init__(self, values=None):
        self.values = iter(values) if values is not None else None
        self.value = 1000
        self.calls = []

    def __call__(self):
        if self.values is not None:
            value = next(self.values)
        else:
            value = self.value
            self.value += 1000
        self.calls.append(value)
        return value


def runner_namespace(*names, timer=None):
    tree = source_tree(DRIVER)
    declared = assignments(tree)
    namespace = dict(copy=copy, time=types.SimpleNamespace(perf_counter_ns=FakeTimer() if timer is None else timer))
    for name in ('WALL_SECONDS', 'RSS_BYTES', 'ITERATIONS', 'SCOPES'):
        if name in declared:
            namespace[name] = literal(declared[name])
    namespace['WALL_SECONDS'] = 60
    namespace['RSS_BYTES'] = 512 << 20
    nodes = [source_class(tree, 'CostError'), top_function(tree, 'require')]
    for name in names:
        matches = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name == name]
        if len(matches) != 1:
            raise AssertionError('One source-bound CPU component: ' + name)
        nodes.extend(matches)
    return compile_nodes(nodes, namespace, '<E213-source-bound-fake-only>')


def fake_observer(failure=None, close_failure=None):
    """Bind the exact original owned observer AST to explicit fake APIs."""
    trace, handles = [], []
    pid, birth = 101, 10001
    handle = 701
    class Kernel:
        def OpenProcess(self, access, inherit, target):
            trace.append(('open', access, inherit, target))
            return handle

        def CloseHandle(self, original):
            trace.append(('close', original))
            if close_failure is not None:
                raise close_failure
            return 1
    class Native:
        def _checked(self, value, unused):
            trace.append(('checked', value))
            if not value:
                raise ValueError('checked failure')
            return value

        def _native_birth(self, api, original, target):
            trace.append(('birth', original, target))
            return birth

        def _validate_identity(self, value):
            trace.append(('identity', value['pid']))
    class Process:
        def __init__(self, target):
            trace.append(('process', target))
        def create_time(self):
            trace.append(('create_time',))
            return 1.0
        def exe(self):
            trace.append(('exe',))
            return 'fixture-python.exe'
        def cmdline(self):
            trace.append(('argv',))
            return ['fixture-python.exe', '-B']
        def memory_info(self):
            trace.append(('rss',))
            return types.SimpleNamespace(rss=2048)
    def parent(api, original, target, *, expected_birth):
        trace.append(('parent', original, target, expected_birth))
        if failure is not None:
            raise failure
        return dict(status='FRESH_SAME_HANDLE_PARENT_QUERY_VERIFIED_CPU_ONLY',
                    result=dict(parent_pid=99))
    declared = assignments(source_tree(OBSERVER))
    nodes = [source_class(source_tree(OBSERVER), 'ProcessObservationError')]
    nodes += [top_function(source_tree(OBSERVER), name) for name in
              ('_require', '_pid', '_handle', '_observe', 'observe_process_with_receipt')]
    namespace = dict(copy=copy, MAX_PID=literal(declared['MAX_PID']), SCHEMA=literal(declared['SCHEMA']),
                     _native=lambda: Native(), query_parent_pid=parent)
    namespace = compile_nodes(nodes, namespace, '<E213-original-observer-fake-only>')
    api = (object(), types.SimpleNamespace(HANDLE=lambda value: value), Kernel())
    return namespace['observe_process_with_receipt'], types.SimpleNamespace(Process=Process), api, pid, handle, trace


class HashResourceCostChecks(unittest.TestCase):
    """Six exact control cases; execution belongs only to the reviewed driver."""

    def test_phase_slots_preserve_operations_and_postcheck_partial_evidence(self):
        tree = source_tree(PHASE)
        constants = [node for node in tree.body if isinstance(node, ast.Assign)]
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(imported_modules(tree), ['__future__'])
        self.assertFalse(any(isinstance(node, (ast.With, ast.AsyncWith, ast.Await)) for node in ast.walk(tree)))
        ns = compile_nodes(constants + functions, {}, '<E213-pure-phase-plan>')
        plan = ns['phase_plan']()
        self.assertIs(ns['validate_phase_plan'](plan), True)
        contract = plan['candidate_contract']
        self.assertEqual((len(contract['names']), len(set(contract['names'])),
                          contract['maximum_events'], contract['line_cap_bytes']), (22, 22, 44, 2048))
        self.assertEqual(contract['stages'], ['BEFORE', 'AFTER'])
        for name in contract['names']:
            for stage in contract['stages']:
                self.assertEqual(ns['validate_phase_request'](name, stage), (name, stage))
        for name, stage in [('unknown', 'BEFORE'), (True, 'BEFORE'), ('worker_ready', True),
                            ('worker_ready', 'after')]:
            with self.assertRaises(ValueError):
                ns['validate_phase_request'](name, stage)
        replacements = plan['phase_replacements']
        native_names = assignments(source_tree('assets/development_sampling_native_model_init_bootstrap_v9.py'))['PHASE_NAMES']
        self.assertEqual(plan['baseline_phase_names'], sorted(literal(native_names.args[0])))
        self.assertEqual(len(replacements), 4)
        self.assertEqual(plan['unused_old_names'], [])
        self.assertTrue(all(row['old_phase_used_in_e212'] and row['operation_and_existing_gates_retained']
                            and row['remove_only_old_phase_emission'] and row['separate_old_phase_timing_lost']
                            for row in replacements))
        baseline = plan['sequences']['cuda_action_baseline']
        candidate = plan['sequences']['cuda_action_candidate']
        self.assertEqual([value for value in candidate if not value.startswith('model_cuda_postcheck:')], baseline)
        self.assertEqual(candidate[candidate.index('action_after_check')-1: candidate.index('action_after_check')+2],
                         ['model_cuda_postcheck:BEFORE', 'action_after_check', 'model_cuda_postcheck:AFTER'])
        loaded = plan['sequences']['loaded_state_hash_candidate']
        terminal = plan['sequences']['terminal_state_hash_candidate']
        operations = ['state_hash_before_check', 'snapshot_action_before_check', 'original_model_state_dict',
                      'snapshot_action_after_check', 'hash_action_before_check',
                      'original_nested_tensor_hash_and_all_callbacks', 'hash_action_after_check',
                      'state_hash_after_check', 'return_hash']
        self.assertEqual([value for value in loaded if ':' not in value], operations)
        self.assertEqual([value for value in terminal if ':' not in value], operations + ['original_encoder_equality_assertion'])
        self.assertEqual(plan['duplicate_event_policy']['loaded_snapshot_and_tensor_phase_emissions'], 1)
        self.assertEqual(plan['duplicate_event_policy']['terminal_snapshot_and_tensor_phase_emissions'], 0)
        self.assertIs(plan['duplicate_event_policy']['cached_hash_result_reused'], False)
        self.assertIs(plan['after_semantics']['after_is_complete_model_certificate'], False)
        self.assertIs(plan['after_semantics']['missing_after_is_exact_failure_location'], False)
        for key in ('model_calls', 'native_calls', 'file_reads', 'io_calls'):
            self.assertEqual(plan[key], 0)
        for key in ('installed', 'actual_authority', 'scientific_completion', 'model_init_authorized',
                    'sampling_authorized', 'training_authorized', 'gradient_recheck_completed', 'cost_comparison_completed'):
            self.assertIs(plan[key], False)
        changed = ns['phase_plan']()
        changed['fixed_limits']['phase_names'] = 22.0
        with self.assertRaises(ValueError):
            ns['validate_phase_plan'](changed)
        changed = ns['phase_plan']()
        changed['installed'] = True
        with self.assertRaises(ValueError):
            ns['validate_phase_plan'](changed)
        plan['candidate_contract']['names'].append('fixture-mutated')
        self.assertEqual(len(ns['phase_plan']()['candidate_contract']['names']), 22)

        monitor_tree = source_tree(MONITOR)
        action = top_function(source_class(monitor_tree, 'ActualModelMonitor'), 'action')
        action_phases = literal(assignments(monitor_tree)['_ACTION_PHASES'])
        failure = ValueError('fixture post-action gate veto')
        trace = []
        class FakeMonitor:
            actions_started = actions_returned = 0
            last_action = None
            _primary_failure = None
            def check(self, label):
                trace.append(('check', label))
                if label.endswith(':after'):
                    raise failure
            def phase(self, name, *, stage):
                trace.append(('phase', name, stage))
            def failure_facts(self, error):
                self._primary_failure = self._primary_failure or error
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            self.assertEqual((name, fromlist, level), ('assets', ('development_sampling_model_init_admission_v9',), 0))
            admission = types.SimpleNamespace(require_model_init_capability=lambda *args, **kwargs: trace.append(('capability',)))
            return types.SimpleNamespace(development_sampling_model_init_admission_v9=admission)
        ns = compile_nodes([action], dict(_pure_record=lambda unused: True,
            _ACTION_PHASES=action_phases, require=require,
            __builtins__=dict(vars(builtins), __import__=fake_import)), '<E212-action-fake-postcheck>')
        monitor = FakeMonitor()
        monitor._capability = object()
        with self.assertRaises(ValueError) as caught:
            ns['action'](monitor, 'model_cuda_transfer', lambda: trace.append(('operation',)))
        self.assertIs(caught.exception, failure)
        self.assertIs(monitor._primary_failure, failure)
        self.assertEqual((monitor.actions_started, monitor.actions_returned), (1, 1))
        self.assertEqual(trace, [('check', 'model_cuda_transfer:before'), ('capability',),
                                ('phase', 'model_cuda_transfer', 'BEFORE'), ('operation',),
                                ('phase', 'model_cuda_transfer', 'AFTER'), ('check', 'model_cuda_transfer:after')])
        # AFTER proves the operation returned; the later gate veto remains real.
        self.assertTrue(any(row == ('phase', 'model_cuda_transfer', 'AFTER') for row in trace))
        self.assertEqual(candidate[:candidate.index('action_after_check')+1][-1], 'action_after_check')
        self.assertNotIn('model_cuda_postcheck:AFTER', candidate[:candidate.index('action_after_check')+1])

    def test_cpu_timer_deadline_rss_remaining_and_sticky_first_cause(self):
        ns = runner_namespace('CpuBudget', 'timed_operation')
        timer = FakeTimer([100, 150, 200])
        rss_values = iter([500, 800])
        budget = ns['CpuBudget'](timer=timer, rss_reader=lambda: next(rss_values))
        first = budget.check('fixture:first')
        second = budget.check('fixture:second')
        self.assertEqual((budget.started, budget.deadline, budget.last, budget.peak_rss),
                         (100, 100+60000000000, 200, 800))
        self.assertEqual(first, dict(sample_ns=150, remaining_ns=60000000000-50,
                                     elapsed_ns=50, observed_self_rss_bytes=500))
        self.assertEqual(second, dict(sample_ns=200, remaining_ns=60000000000-100,
                                      elapsed_ns=100, observed_self_rss_bytes=800))
        for values, rss in [([100, 99], 0), ([100, 100+60000000000], 0),
                            ([100, True], 0), ([100, 101], True), ([100, 101], None),
                            ([100, 101], (512 << 20)+1)]:
            timer = FakeTimer(values)
            rejected = ns['CpuBudget'](timer=timer, rss_reader=lambda rss=rss: rss)
            with self.assertRaises(ns['CostError']) as cause:
                rejected.check('fixture:first-veto')
            samples = len(timer.calls)
            deadline = rejected.deadline
            with self.assertRaises(ns['CostError']) as repeated:
                rejected.check('fixture:after-veto')
            self.assertIs(cause.exception, repeated.exception)
            self.assertEqual((len(timer.calls), rejected.deadline), (samples, deadline))
            secondary = RuntimeError('secondary cannot replace original')
            self.assertIs(rejected.fail(secondary), cause.exception)
        with self.assertRaises(ns['CostError']):
            ns['CpuBudget'](timer=FakeTimer([True]))

        budget = ns['CpuBudget'](timer=FakeTimer(), rss_reader=lambda: 0)
        scope = literal(assignments(source_tree(DRIVER))['SCOPES'])[0]
        result = ns['timed_operation'](scope, lambda: dict(fixture='returned'), budget)
        self.assertEqual(set(result), {'scope', 'elapsed_ns', 'facts'})
        self.assertEqual(result['scope'], scope)
        self.assertEqual(result['facts'], {'fixture': 'returned'})
        self.assertEqual(result['elapsed_ns'], 1000)
        failure = RuntimeError('operation first cause')
        budget = ns['CpuBudget'](timer=FakeTimer(), rss_reader=lambda: 0)
        def failed_operation():
            raise failure
        with self.assertRaises(RuntimeError) as caught:
            ns['timed_operation'](scope, failed_operation, budget)
        self.assertIs(caught.exception, failure)
        self.assertIs(budget._first_failure, failure)
        self.assertEqual(failure.cost_operation_partial,
                         dict(scope=scope, entered=True, operation_returned=False, elapsed_ns=None, facts=None))
        original_partial = copy.deepcopy(failure.cost_operation_partial)
        with self.assertRaises(RuntimeError) as repeated:
            ns['timed_operation'](scope, lambda: self.fail('Sticky failure must prevent callback entry'), budget)
        self.assertIs(repeated.exception, failure)
        self.assertEqual(failure.cost_operation_partial, original_partial)

        failure = ValueError('after-operation budget veto')
        trace = []
        class FakeBudget:
            last = 0
            timer = FakeTimer()
            def check(self, label):
                trace.append(label)
                if label.endswith(':after'):
                    raise failure
            def fail(self, error):
                return error
        with self.assertRaises(ValueError) as caught:
            ns['timed_operation'](scope, lambda: dict(returned=True), FakeBudget())
        self.assertIs(caught.exception, failure)
        self.assertEqual(trace, [scope+':before', scope+':after'])
        self.assertEqual(failure.cost_operation_partial,
                         dict(scope=scope, entered=True, operation_returned=True, elapsed_ns=1000, facts=dict(returned=True)))
        tree = source_tree(DRIVER)
        self.assertEqual(literal(assignments(tree)['WALL_SECONDS']), 60)
        self.assertEqual(literal(assignments(tree)['RSS_BYTES']), 512 << 20)
        self.assertFalse(any(isinstance(node, ast.Attribute) and node.attr in
                             ('sleep', 'perf_counter', 'monotonic', 'time', 'synchronize')
                             for node in ast.walk(source_class(tree, 'CpuBudget'))))

    def test_query_handle_owned_borrowed_close_failure_and_first_cause(self):
        observer, psutil, api, pid, handle, trace = fake_observer()
        result, parent = observer(psutil, api, pid)
        self.assertEqual(result[2], 2048)
        self.assertEqual(result[0]['parent_pid'], 99)
        self.assertEqual(parent['status'], 'FRESH_SAME_HANDLE_PARENT_QUERY_VERIFIED_CPU_ONLY')
        self.assertEqual([row for row in trace if row[0] == 'open'], [('open', 0x1000, False, pid)])
        self.assertEqual([row for row in trace if row[0] == 'close'], [('close', handle)])
        self.assertEqual([row for row in trace if row[0] == 'checked'], [('checked', handle), ('checked', 1)])
        observer, psutil, api, pid, handle, trace = fake_observer()
        observer(psutil, api, pid, handle=handle)
        self.assertFalse(any(row[0] in ('open', 'close', 'checked') for row in trace))
        for borrowed in (False, True):
            failure = RuntimeError('parent-query original veto')
            close_failure = ValueError('secondary close veto')
            observer, psutil, api, pid, handle, trace = fake_observer(failure, close_failure)
            with self.assertRaises(RuntimeError) as caught:
                observer(psutil, api, pid, **({'handle': handle} if borrowed else {}))
            self.assertIs(caught.exception, failure)
            self.assertEqual(sum(row[0] == 'close' for row in trace), 0 if borrowed else 1)
            if borrowed:
                self.assertFalse(hasattr(failure, 'native_observer_close_failure'))
            else:
                self.assertEqual(failure.native_observer_close_failure,
                    dict(schema='development_sampling_native_observer_close_failure_v3', observer_pid=pid,
                         original_handle=handle, close_handle_checked=False,
                         close_failure_type='ValueError', primary_failure_type='RuntimeError'))
        close_failure = ValueError('close is the original failure')
        observer, psutil, api, pid, handle, trace = fake_observer(close_failure=close_failure)
        with self.assertRaises(ValueError) as caught:
            observer(psutil, api, pid)
        self.assertIs(caught.exception, close_failure)
        self.assertEqual(sum(row[0] == 'close' for row in trace), 1)

        # Only the E203 support.require qualification may change in the ledger.
        reference = source_class(source_tree('assets/probe_development_sampling_guard_fastpath_v1.py'), 'QueryLedger')
        reference = copy.deepcopy(reference)
        for node in ast.walk(reference):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'require' \
                    and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) \
                    and node.func.value.func.id == 'support':
                node.func = ast.Name(id='require', ctx=ast.Load())
        self.assertEqual(dump(source_class(source_tree(DRIVER), 'QueryLedger')), dump(reference))
        ns = runner_namespace('QueryLedger')
        trace = []
        class Kernel:
            next_handle = 701
            close_value = 1
            close_error = None
            def OpenProcess(self, *args):
                trace.append(('open', args))
                value = self.next_handle
                self.next_handle += 1
                return value
            def CloseHandle(self, value):
                trace.append(('close', value.value))
                if self.close_error is not None:
                    raise self.close_error
                return self.close_value
        kernel = Kernel()
        native_api = (types.SimpleNamespace(get_last_error=lambda: 0),
                      types.SimpleNamespace(HANDLE=lambda value: types.SimpleNamespace(value=value)), kernel)
        ledger = ns['QueryLedger'](native_api, 101)
        for args in [(0x1000, False, 102), (0x1010, False, 101), (0x1000, True, 101)]:
            with self.assertRaises(ns['CostError']):
                ledger.OpenProcess(*args)
        self.assertEqual(trace, [])
        for unused in range(64):
            opened = ledger.OpenProcess(0x1000, False, 101)
            self.assertEqual(ledger.CloseHandle(native_api[1].HANDLE(opened)), 1)
        self.assertEqual(len(ledger.rows), 64)
        self.assertEqual(ledger.owned, {})
        self.assertTrue(all(row['close_attempted'] and row['returned'] and row['checked']
                            and row['access'] == 0x1000 and row['inheritable'] is False for row in ledger.rows))
        with self.assertRaises(ns['CostError']):
            ledger.CloseHandle(native_api[1].HANDLE(opened))
        with self.assertRaises(ns['CostError']):
            ledger.CloseHandle(native_api[1].HANDLE(9000))
        opened = ledger.OpenProcess(0x1000, False, 101)
        kernel.close_value = 0
        self.assertEqual(ledger.CloseHandle(native_api[1].HANDLE(opened)), 0)
        close_count = sum(row[0] == 'close' for row in trace)
        errors = ledger.cleanup_unattempted()
        self.assertEqual(len(errors), 1)
        self.assertEqual(sum(row[0] == 'close' for row in trace), close_count)
        self.assertEqual(ledger.owned[opened]['close_attempted'], True)
        self.assertEqual(ledger.rows[-1]['checked'], False)
        ledger = ns['QueryLedger'](native_api, 101)
        opened = ledger.OpenProcess(0x1000, False, 101)
        failure = RuntimeError('CloseHandle original exception')
        kernel.close_error = failure
        with self.assertRaises(RuntimeError) as caught:
            ledger.CloseHandle(native_api[1].HANDLE(opened))
        self.assertIs(caught.exception, failure)
        close_count = sum(row[0] == 'close' for row in trace)
        self.assertEqual(len(ledger.cleanup_unattempted()), 1)
        self.assertEqual(sum(row[0] == 'close' for row in trace), close_count)
        self.assertEqual(ledger.rows[-1]['returned'], None)
        self.assertEqual(ledger.rows[-1]['failure_type'], 'RuntimeError')
        ledger = ns['QueryLedger'](native_api, 101)
        kernel.close_error, kernel.close_value = None, 1
        opened = ledger.OpenProcess(0x1000, False, 101)
        self.assertEqual(ledger.cleanup_unattempted(), [])
        self.assertEqual(ledger.rows[-1]['source'], 'UNATTEMPTED_ONLY_FINALLY')
        self.assertEqual(ledger.owned, {})

    def test_fresh_components_identity_process_pair_export_and_closed_order(self):
        ns = runner_namespace('execute_component')
        scopes = literal(assignments(source_tree(DRIVER))['SCOPES'])
        self.assertEqual(scopes, ('clock_triplet', 'identity', 'process_pair', 'export_pair', 'combined'))
        self.assertEqual(literal(assignments(source_tree(DRIVER))['ITERATIONS']), 64)
        trace, counters = [], dict(clock_triplet=0, identity=0, process_pair=0, export_pair=0)
        def operation(name):
            def current():
                counters[name] += 1
                trace.append((name, counters[name]))
                return dict(fresh_round=counters[name], component=name)
            return current
        operations = {name: operation(name) for name in scopes[:-1]}
        observations = []
        for index in range(64):
            for scope in scopes:
                before = len(trace)
                receipt = ns['execute_component'](scope, operations)
                observations.append(receipt)
                expected = list(scopes[:-1]) if scope == 'combined' else [scope]
                self.assertEqual([row[0] for row in trace[before:]], expected)
                if scope == 'combined':
                    self.assertEqual(set(receipt), {'clock_triplet', 'identity', 'process_pair', 'export_bytes_pair'})
                    self.assertEqual([receipt[name]['fresh_round'] for name in
                                      ('clock_triplet', 'identity', 'process_pair', 'export_bytes_pair')], [2*(index+1)]*4)
        self.assertEqual(len(observations), 320)
        self.assertEqual(counters, dict(clock_triplet=128, identity=128, process_pair=128, export_pair=128))
        saved = len(trace)
        for scope, callbacks in [(True, operations), ('unknown', operations),
                                 ('identity', dict(operations, undeclared=lambda: None)),
                                 ('identity', {k:v for k,v in operations.items() if k != 'export_pair'}),
                                 ('identity', dict(operations, clock_triplet=object()))]:
            with self.assertRaises(ns['CostError']):
                ns['execute_component'](scope, callbacks)
        self.assertEqual(len(trace), saved)
        failure = RuntimeError('fresh identity refusal')
        trace = []
        def rejected():
            trace.append('identity-veto')
            raise failure
        rejected_operations = dict(operations, identity=rejected)
        with self.assertRaises(RuntimeError) as caught:
            ns['execute_component']('combined', rejected_operations)
        self.assertIs(caught.exception, failure)
        self.assertEqual([row[0] if isinstance(row, tuple) else row for row in trace], ['clock_triplet', 'identity-veto'])
        self.assertEqual(set(failure.cost_combined_partial), {'clock_triplet'})

        measure = top_function(source_tree(DRIVER), 'measure')
        nested = {node.name: node for node in measure.body if isinstance(node, ast.Try)
                  for node in node.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({'clock_once', 'clock_triplet', 'observe', 'process_pair', 'export_size', 'export_pair'} <= set(nested))
        trace = []
        functions = compile_nodes([top_function(source_tree(DRIVER), 'collect_repeated'), nested['process_pair'], nested['export_pair']],
            dict(observe=lambda: trace.append('observe') or object(),
                 export_size=lambda: trace.append('export') or object(), require=require, copy=copy), '<E213-fake-pair-functions>')
        process_values = functions['process_pair']()
        export_values = functions['export_pair']()
        self.assertEqual(trace, ['observe', 'observe', 'export', 'export'])
        self.assertIsNot(process_values[0], process_values[1])
        self.assertIsNot(export_values[0], export_values[1])

        # Bind the exact nested triplet in a lexical fake factory, retaining its
        # nonlocal tick state and receipt function rather than rewriting it.
        factory = ast.parse('def fixture_clock_factory(initial_sample, clock, native):\n'
                            '    clock_last = initial_sample["tick"]\n'
                            '    return None\n').body[0]
        factory.body[-1:] = [copy.deepcopy(nested['clock_once']), copy.deepcopy(nested['clock_triplet']),
                            ast.Return(value=ast.Name(id='clock_triplet', ctx=ast.Load()))]
        initial = dict(backend='fixture_qpc', host_id='fixture-host', boot_id='fixture-boot', frequency_hz=100, tick=1)
        class FakeClock:
            sample_count = 0
            last_receipt = {'calls': []}
            def sample(self):
                self.sample_count += 1
                self.last_receipt = {'calls': [dict(index=index) for index in range(6)]}
                return dict(initial, tick=1+self.sample_count)
        clock, receipt_trace = FakeClock(), []
        def receipt(unused_clock, sample):
            receipt_trace.append(sample['tick'])
            return dict(calls=[dict(index=index, sample_tick=sample['tick']) for index in range(6)])
        functions = compile_nodes([top_function(source_tree(DRIVER), 'collect_repeated'), factory],
                                  dict(require=require, copy=copy), '<E213-triplet-fake-native-receipts>')
        triplet = functions['fixture_clock_factory'](initial, clock, types.SimpleNamespace(_clock_receipt=receipt))
        for unused in range(128):
            values = triplet()
            self.assertEqual(len(values), 3)
            self.assertTrue(all(len(value['receipt']['calls']) == 6 for value in values))
        self.assertEqual((clock.sample_count, len(receipt_trace)), (384, 384))
        bad_clock = types.SimpleNamespace(sample=lambda: dict(initial, tick=0), last_receipt=dict(calls=[]))
        triplet = functions['fixture_clock_factory'](initial, bad_clock, types.SimpleNamespace(_clock_receipt=receipt))
        with self.assertRaises(ValueError):
            triplet()
        bad_clock = types.SimpleNamespace(sample=lambda: dict(initial, host_id='different-domain', tick=2), last_receipt=dict(calls=[]))
        triplet = functions['fixture_clock_factory'](initial, bad_clock, types.SimpleNamespace(_clock_receipt=receipt))
        with self.assertRaises(ValueError):
            triplet()
        receipt_failure = RuntimeError('original six-call receipt veto')
        def refused_receipt(*unused):
            raise receipt_failure
        triplet = functions['fixture_clock_factory'](initial, FakeClock(), types.SimpleNamespace(_clock_receipt=refused_receipt))
        with self.assertRaises(RuntimeError) as caught:
            triplet()
        self.assertIs(caught.exception, receipt_failure)
        self.assertEqual(receipt_failure.cost_component_partial, dict(scope='clock_triplet', completed=[]))
        self.assertEqual(receipt_failure.owned_clock_native_receipt['calls'], [dict(index=index) for index in range(6)])
        for component, count in [('clock_triplet', 3), ('process_pair', 2), ('export_pair', 2)]:
            for veto_index in range(count):
                calls, failure = [], RuntimeError('Fixture repeated component veto '+str(veto_index))
                def callback():
                    value = len(calls)
                    calls.append(value)
                    if value == veto_index:
                        raise failure
                    return dict(index=value)
                with self.assertRaises(RuntimeError) as caught:
                    functions['collect_repeated'](component, count, callback)
                self.assertIs(caught.exception, failure)
                self.assertEqual(calls, list(range(veto_index+1)))
                self.assertEqual(failure.cost_component_partial,
                                 dict(scope=component, completed=[dict(index=index) for index in range(veto_index)]))
        for component, count in [('clock_triplet', 2), ('process_pair', 3), ('export_pair', True), ('unknown', 2)]:
            with self.assertRaises(ValueError):
                functions['collect_repeated'](component, count, lambda: self.fail('Invalid repeated scope read a callback'))

        # The immutable lexical plan keeps observations within the current pass.
        lstat_trace = []
        fields = ('device', 'inode', 'size', 'mtime_ns', 'ctime_ns')
        expected = (1, 2, 3, 4, 5)
        class FakePath:
            def __init__(self, name): self.name, self.value = name, expected
            def lstat(self):
                lstat_trace.append(self.name)
                return types.SimpleNamespace(st_dev=self.value[0], st_ino=self.value[1], st_size=self.value[2],
                    st_mtime_ns=self.value[3], st_ctime_ns=self.value[4])
        directory, file = FakePath('directory'), FakePath('file')
        record = types.SimpleNamespace(operations=[('directory', directory, (), (), 'directory'),
            ('file', file, expected, fields, 'source')], source_count=1, source_bytes=3)
        original = types.SimpleNamespace(SOURCE_FIELDS=fields, RUNTIME_FIELDS=fields[:-1],
            _plain=lambda info, **kwargs: True, _require=require)
        functions = compile_nodes([top_function(source_tree(IDENTITY), '_values'),
                                   top_function(source_tree(IDENTITY), 'check_plan')],
            dict(_registered=lambda unused: record, original=original), '<E213-identity-fake-path-observations>')
        for unused in range(3):
            facts = functions['check_plan'](object())
            self.assertEqual((facts['directory_lstat_calls'], facts['file_lstat_calls']), (1, 2))
            self.assertIs(facts['raw_sha256_verified'], False)
            self.assertEqual(facts['directory_cache_scope'], 'CURRENT_PASS_ONLY')
        self.assertEqual(lstat_trace, ['directory', 'file', 'file']*3)
        file.value = (1, 2, 30, 4, 5)
        with self.assertRaises(ValueError):
            functions['check_plan'](object())
        self.assertEqual(lstat_trace[-2:], ['directory', 'file'])

        export_trace, seen = [], []
        class ExportPath:
            def __init__(self, name): self.name = name
            def absolute(self): return self
            def __truediv__(self, name): return ExportPath(self.name+'/'+name)
        def file_size(path, directories):
            export_trace.append(path.name)
            return types.SimpleNamespace(st_size=10+len(export_trace))
        functions = compile_nodes([top_function(source_tree(EXPORT), 'export_bytes')],
            dict(Path=ExportPath, _directory=lambda path, directories: seen.append(directories),
                 _file=file_size, _require=require,
                 os=types.SimpleNamespace(walk=lambda path, followlinks: [('fixture', [], ['a', 'b'])])),
            '<E213-export-fake-fresh-traversal>')
        first = functions['export_bytes']('fixture')
        second = functions['export_bytes']('fixture')
        self.assertEqual((first, second), (23, 27))
        self.assertEqual(export_trace, ['fixture/a', 'fixture/b']*2)
        self.assertIsNot(seen[0], seen[1])

    def test_frozen_e212_raw_identity_custody_and_original_runtime_fields(self):
        protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
        baseline = json.loads((OUT / 'preservation_baseline_v1.json').read_bytes())
        old_protocol = json.loads((PREVIOUS / 'protocol_v1.json').read_bytes())
        old_baseline = json.loads((PREVIOUS / 'preservation_baseline_v1.json').read_bytes())
        final = json.loads((PREVIOUS / 'final_receipt_v1.json').read_bytes())
        self.assertIs(final['archive_complete'], True)
        self.assertEqual(final['actual_status'], 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT')
        self.assertIsNone(final['forward_calls'])
        self.assertEqual(protocol['measurement_source_rows'], old_protocol['sources'])
        self.assertEqual(len(protocol['measurement_source_rows']), 61)
        self.assertEqual(protocol['runtime_snapshot'], old_protocol['runtime_snapshot'])
        self.assertEqual(protocol['prior_final_binding'], raw_snapshot('logs/e212_hash_guard_model_init_20261012/final_receipt_v1.json')['binding'])
        artifacts = final['artifact_bindings'] + [protocol['prior_final_binding']]
        self.assertEqual(len(artifacts), 26)
        self.assertEqual(protocol['immutable_export_bindings'], artifacts)
        self.assertEqual(protocol['export_directory'], 'logs/e212_hash_guard_model_init_20261012')
        self.assertEqual({path.name for path in PREVIOUS.iterdir()}, {Path(row['path']).name for row in artifacts})
        self.assertTrue(all(path.is_file() for path in PREVIOUS.iterdir()))
        expected = {row['binding']['path']: row for row in old_baseline['protected_snapshots']}
        for row in old_protocol['sources']:
            expected[row['binding']['path']] = row
        for row in artifacts:
            snapshot = raw_snapshot(row['path'])
            self.assertEqual(snapshot['binding'], row)
            expected[row['path']] = snapshot
        for name in (ORIGINAL_RECORD, 'assets/probe_development_sampling_guard_fastpath_v1.py'):
            expected[name] = raw_snapshot(name)
        self.assertEqual(baseline['protected_snapshots'], [expected[key] for key in sorted(expected)])
        self.assertEqual(baseline['formal_thesis_body'], old_baseline['formal_thesis_body'])
        self.assertEqual(baseline['mutable_workbench_before'], [row for row in final['documentation_bindings']
            if row['path'] != ORIGINAL_RECORD])
        for row in baseline['protected_snapshots']:
            self.assertEqual(raw_snapshot(row['binding']['path']), row)
        current = {row['binding']['path']: row for row in old_protocol['sources']}
        for name in (DRIVER, PHASE, THIS_CONTROL, 'assets/probe_development_sampling_guard_fastpath_v1.py'):
            current[name] = raw_snapshot(name)
        self.assertEqual(protocol['frozen_probe_sources'], [current[key] for key in sorted(current)])
        self.assertEqual(len(protocol['frozen_probe_sources']), 65)
        self.assertEqual(protocol['source_count_limit'], 128)
        self.assertEqual(protocol['source_input_bytes_limit'], 16 << 20)
        self.assertLessEqual(len(protocol['frozen_probe_sources']), protocol['source_count_limit'])
        self.assertLessEqual(sum(row['binding']['bytes'] for row in protocol['frozen_probe_sources']),
                             protocol['source_input_bytes_limit'])
        self.assertEqual(protocol['query_ledger_reference'], current['assets/probe_development_sampling_guard_fastpath_v1.py'])
        self.assertEqual(protocol['source_snapshot_policy'],
                         'E212_FROZEN61_PLUS_THREE_CURRENT_CPU_SOURCES_AND_ONE_RAW_REFERENCE')
        fields = {'device', 'inode', 'size', 'mtime_ns'}
        runtime_rows = protocol['runtime_snapshot']['files']
        self.assertEqual(len(runtime_rows), 8)
        for row in runtime_rows:
            self.assertEqual(set(row), fields | {'binding', 'path'})
            path = Path(row['path'])
            if not path.is_absolute():
                path = ROOT / path
            raw, info = path.read_bytes(), path.stat()
            self.assertEqual(row['binding']['path'], row['path'])
            self.assertEqual(row['binding']['bytes'], len(raw))
            self.assertEqual(row['binding']['sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual({key: row[key] for key in fields},
                dict(device=info.st_dev, inode=info.st_ino, size=info.st_size, mtime_ns=info.st_mtime_ns))
            self.assertNotIn('ctime_ns', row)

    def test_readonly_markers_import_scope_and_no_automatic_native_authority(self):
        tree = source_tree(DRIVER)
        protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
        self.assertEqual(protocol['schema'], 'e213_hash_resource_cpu_protocol_v1')
        self.assertEqual(protocol['fixed_iterations_per_scope'], 64)
        self.assertEqual(protocol['fixed_cpu_wall_seconds'], 60)
        self.assertEqual(protocol['observed_self_rss_limit'], 512 << 20)
        self.assertEqual(protocol['scopes'], ['clock_triplet', 'identity', 'process_pair', 'export_pair', 'combined'])
        self.assertEqual(protocol['iteration_order'], 'ROUND_ROBIN_CLOCK_IDENTITY_PROCESS_PAIR_EXPORT_PAIR_COMBINED')
        self.assertEqual(protocol['cpu_timer'], 'PERF_COUNTER_NS_DIAGNOSTICS_ONLY')
        self.assertEqual(protocol['query_access'], 0x1000)
        self.assertEqual(protocol['query_pid_scope'], 'CURRENT_SELF_TWICE_NOT_ORIGINAL_OWNER_WORKER')
        for key in ('cpu_limits_cooperative_not_os_watchdog', 'export_is_immutable_archived_directory_not_live_worker_export',
                    'raw_custody_before_after', 'standalone_clock_is_current_local_domain_not_original_owned_TTL',
                    'combined_scope_is_component_proxy_not_original_full_gate_or_original_order'):
            self.assertIs(protocol[key], True)
        self.assertEqual(protocol['minimum_original_gate_static_counts'],
                         dict(clock_samples=3, process_observations=2, export_passes=2, STOP_checks=2))
        for key in ('phase_plan_connected_to_native', 'actual_authority', 'production_wired',
                    'original_native_guard_or_Job_or_STOP_or_entry_measured', 'concurrent_publication_or_stop_measured',
                    'original_native_attempt_repeated', 'current_os_cache_controlled', 'blocking_calls_interruptible',
                    'arrays_decoded', 'budget_extension', 'default_execution_chain_changed'):
            self.assertIs(protocol[key], False)
        for key in ('native_worker_launches', 'gpu_queries', 'model_calls', 'field_calls', 'optimizer_updates', 'automatic_retries'):
            self.assertEqual(protocol[key], 0)
        self.assertEqual((protocol['measurement_attempts_allowed'], protocol['control_attempts_allowed']), (1, 1))
        self.assertEqual((protocol['quality'], protocol['formal_margin'], protocol['training_admission'],
                          protocol['full_gradient_scientific_completions']), ('NOT_EVALUATED', 'NOT_SET', 'NO_GO', '0/2'))
        self.assertFalse((OUT / 'measurement_consumed_v1.json').exists())
        self.assertFalse((OUT / 'native_parent_attempt_consumed_v1.json').exists())
        self.assertFalse((OUT / 'worker_attempt_consumed_v1.json').exists())
        marker = json.loads((OUT / 'controls_consumed_v1.json').read_bytes())
        self.assertEqual(marker, dict(attempt=1, automatic_retries=0,
                                     protocol_binding=raw_snapshot('logs/e213_hash_resource_cpu_20261012/protocol_v1.json')['binding']))
        cls = source_class(source_tree(THIS_CONTROL), 'HashResourceCostChecks')
        methods = sorted(node.name for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'))
        self.assertEqual(len(methods), 6)
        self.assertEqual(protocol['control_cases'],
            [name+' (tests.regression.development_sampling_hash_resource_cost_v1_checks.HashResourceCostChecks)' for name in methods])
        self.assertNotIn('retained_control_evidence', protocol)
        self.assertFalse(any(name and any(name.startswith(prefix) for prefix in
            ('torch', 'numpy', 'scipy', 'pynvml', 'subprocess', 'models', 'datasets')) for name in imported_modules(tree)))
        forbidden = {'Popen', 'create_job', 'CreateJobObjectW', 'CreateProcessW', 'ShellExecuteW',
                     'tensor_hash_check', 'nested_tensor_hash', 'require_model_init_capability',
                     'native_entry', 'initialize_encoder_state', 'state_hash', 'forward', 'backward', 'step',
                     'Optimizer', 'nvmlInit', 'empty_cache', 'synchronize'}
        self.assertFalse(any(isinstance(node, ast.Call) and
            ((isinstance(node.func, ast.Name) and node.func.id in forbidden) or
             (isinstance(node.func, ast.Attribute) and node.func.attr in forbidden)) for node in ast.walk(tree)))
        main = top_function(tree, 'main')
        action = next(node for node in main.body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'actions')
        self.assertEqual([literal(key) for key in action.value.keys], ['--prepare', '--controls', '--measure', '--archive'])
        default = next(node for node in main.body if isinstance(node, ast.If))
        self.assertTrue(any(isinstance(node, ast.Return) and literal(node.value) == 0 for node in default.body))
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                             and node.func.id in ('prepare', 'controls', 'measure', 'archive', 'previous')
                             for node in ast.walk(default)))
        for name, marker_name in [('controls', 'controls_consumed_v1.json'), ('measure', 'measurement_consumed_v1.json')]:
            function = top_function(tree, name)
            calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'publish'
                     and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == marker_name]
            self.assertEqual(len(calls), 1)
        self.assertEqual(literal(assignments(tree)['NEW']), [PHASE, DRIVER, THIS_CONTROL])
        # The CPU scope keeps this as an unwired plan. No new canonical actor is
        # created or accepted by preparation and no old actor is edited.
        self.assertTrue(all(row['binding']['path'] in {old['binding']['path'] for old in
                            json.loads((PREVIOUS / 'protocol_v1.json').read_bytes())['sources']}
                            or row['binding']['path'] in {PHASE, DRIVER, THIS_CONTROL,
                                'assets/probe_development_sampling_guard_fastpath_v1.py'}
                            for row in protocol['frozen_probe_sources']))


if __name__ == '__main__':
    unittest.main(verbosity=2)

