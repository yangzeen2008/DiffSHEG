"""Twelve fresh CPU controls for the E208 bounded debug initialization chain.

Only new modules' pure definitions and mocked methods execute. Saved E206 rows are immutable
metadata templates; original controls, framework imports and native actors
are never run. Canonical launch and cleanup are inspected as source AST.
"""
import ast
import copy
import hashlib
import json
import ntpath
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from assets import development_sampling_native_process_roles_v2 as roles
from assets import development_sampling_worker_singleton_barrier_v1 as barrier


ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / 'logs/e206_torch_import_cpu_v2_20261012'
TEMPLATE_BINDINGS = {
    'debug_events_v1.ndjson': (157871, '36088b9abc25cbc5d5ce88e58b5169719524533976fdd805294cc95cee6325ce'),
    'actual_outcome_v1.json': (343850, '9626890d2d019d1ff4e4248fda2cd361a939582dc4aae3533e233a4d44e5ee9e'),
}
MIGRATIONS = {
    'development_sampling_native_model_init_bootstrap_v4': 'development_sampling_native_model_init_bootstrap_v5',
    'development_sampling_native_model_init_parent_v4': 'development_sampling_native_model_init_parent_v5',
    'development_sampling_native_model_init_worker_v4': 'development_sampling_native_model_init_worker_v5',
    'probe_development_sampling_native_model_init_v4': 'probe_development_sampling_native_model_init_v5',
    'development_sampling_model_init_admission_v4': 'development_sampling_model_init_admission_v5',
    'development_sampling_actual_model_monitor_v4': 'development_sampling_actual_model_monitor_v5',
    'development_sampling_native_gpu_target_v4': 'development_sampling_native_gpu_target_v5',
    'development_sampling_source_bound_model_init_backend_v4': 'development_sampling_source_bound_model_init_backend_v5',
    'development_sampling_inference_source_loader_v5': 'development_sampling_inference_source_loader_v6',
}


def source_tree(relative):
    return ast.parse((ROOT / relative).read_text(encoding='utf-8'), filename=relative)


def function_node(tree, name):
    matches = [node for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    if len(matches) != 1:
        raise AssertionError('Exactly one named source function required: ' + name)
    return matches[0]


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return call_name(node.value) + '.' + node.attr
    return ''


def calls_in(node):
    return sorted([(part.lineno, call_name(part.func), part) for part in ast.walk(node)
                   if isinstance(part, ast.Call)], key=lambda row: row[0])


def closed_literal(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left, right = closed_literal(node.left), closed_literal(node.right)
        if type(left) is not int or type(right) is not int or not 0 <= right <= 63:
            raise AssertionError('Bounded integer policy shift required')
        return left << right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        if node.args or any(item.arg is None for item in node.keywords):
            raise AssertionError('Closed keyword-only policy required')
        return {item.arg: closed_literal(item.value) for item in node.keywords}
    return ast.literal_eval(node)


def pure_pump_namespace():
    # The native constructor is deliberately never called. Module defaults
    # contain only stdlib imports, constants and function/class definitions.
    path = ROOT / 'assets/development_sampling_model_init_debug_pump_v1.py'
    tree = source_tree(path.relative_to(ROOT).as_posix())
    top_imports = {alias.name.split('.')[0] for node in tree.body if isinstance(node, ast.Import)
                   for alias in node.names}
    if top_imports != {'copy', 'math', 'os', 'time'}:
        raise AssertionError('Unexpected default pump import')
    namespace = {'__name__': 'e208_mocked_pump_control', '__file__': str(path)}
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


def set_sequence(row, value):
    row['sequence'] = value
    for name in ('identity', 'exit_observation'):
        if name in row:
            row[name]['sequence'] = value


def saved_templates():
    values = {}
    for name, (size, digest) in TEMPLATE_BINDINGS.items():
        raw = (TEMPLATES / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise AssertionError('Immutable saved metadata changed: ' + name)
        values[name] = raw
    before = [json.loads(line) for line in values['debug_events_v1.ndjson'].splitlines()]
    saved = json.loads(values['actual_outcome_v1.json'])
    after = saved['debug_runtime_receipt']['events']
    if len(before) != 209 or len(after) != 209:
        raise AssertionError('Original native event metadata count changed')
    root = before[0]['identity']
    cmd = next(row['identity'] for row in before
               if row['type'] == 'CREATE_PROCESS' and row['pid'] != root['pid'])
    profile = dict(root_pid=root['pid'], root_birth=root['native_create_time_100ns'],
        root_executable=root['executable'], root_parent_pid=root['parent_pid'],
        root_commandline=root['commandline'], system_directory=ntpath.dirname(cmd['executable']),
        job_handle=saved['debug_runtime_receipt']['job_handle'])
    return profile, before, after


def optional_pairs(role_count):
    """Synthetic optional topologies copied from saved metadata, not live proof."""
    profile, before, after = saved_templates()
    created = [row['pid'] for row in before if row['type'] == 'CREATE_PROCESS']
    selected = set(created[:role_count])
    pre_rows, final_rows = [], []
    for pre, final in zip(before, after):
        if pre['pid'] in selected:
            first, last = copy.deepcopy(pre), copy.deepcopy(final)
            sequence = len(pre_rows) + 1
            set_sequence(first, sequence)
            set_sequence(last, sequence)
            pre_rows.append(first)
            final_rows.append(last)
    return copy.deepcopy(profile), pre_rows, final_rows


def replay(profile, before, after, stop=None):
    ledger = roles.NativeRoleLedger(copy.deepcopy(profile))
    for pre, final in zip(before, after):
        if stop is not None and pre['sequence'] > stop:
            break
        ledger.observe_before_continue(copy.deepcopy(pre))
        ledger.observe_after_continue(copy.deepcopy(final))
    return ledger


class DebugModelInitChainChecks(unittest.TestCase):
    def assert_metadata_only(self, receipt):
        for key in ('actual_authority', 'execution_authorized', 'model_authority',
                    'reference_authority', 'scientific_completion'):
            self.assertIs(receipt[key], False)

    def test_barrier_waits_for_fresh_singleton(self):
        order = []
        observations = iter(([19, 23], [19, 23, 29], [19]))

        def members():
            order.append('read')
            return next(observations)

        result = barrier.wait_singleton(19, members, lambda: order.append('budget'),
            lambda seconds: order.append(('sleep', seconds)))
        self.assertEqual(result['attempts'], 3)
        self.assertEqual(result['waits'], 2)
        self.assertEqual(result['current_members'], [19])
        self.assertEqual(order, ['budget', 'read', 'budget', ('sleep', .001),
            'budget', 'read', 'budget', ('sleep', .001), 'budget', 'read'])
        self.assert_metadata_only(result)
        changed = mock.Mock(return_value=[19, 23])
        first_error = RuntimeError('OWNED_STOP_AFTER_PRIOR_SINGLETON')
        with self.assertRaises(RuntimeError) as failed:
            barrier.wait_singleton(19, changed, mock.Mock(side_effect=first_error), mock.Mock())
        self.assertIs(failed.exception, first_error)
        changed.assert_not_called()

    def test_barrier_stop_and_deadline_preserve_first_exception(self):
        for cause in ('OWNED_STOP', 'ORIGINAL_QPC_DEADLINE', 'ORIGINAL_JOB_RSS', 'EXPORT_LIMIT'):
            with self.subTest(cause=cause):
                original = RuntimeError(cause)
                budget = mock.Mock(side_effect=[None, original])
                members = mock.Mock(return_value=[19, 23])
                sleeping = mock.Mock()
                with self.assertRaises(RuntimeError) as failed:
                    barrier.wait_singleton(19, members, budget, sleeping)
                self.assertIs(failed.exception, original)
                self.assertEqual(budget.call_count, 2)
                self.assertEqual(members.call_count, 1)
                sleeping.assert_not_called()
        native_error = RuntimeError('COMPLETE_NATIVE_QUERY_FAILED')
        reader = mock.Mock(side_effect=native_error)
        with self.assertRaises(RuntimeError) as failed:
            barrier.wait_singleton(19, reader, mock.Mock(), mock.Mock())
        self.assertIs(failed.exception, native_error)
        reader.assert_called_once_with()

    def test_barrier_rejects_malformed_members_and_never_admits_unknown(self):
        malformed = (None, (), [], [True], [19.0], [19, True], [19, 19],
                     [23, 19], [23], [19, 23, 29, 31], [0, 19], [19, 0x100000000])
        for value in malformed:
            with self.subTest(value=value):
                sleeping = mock.Mock()
                with self.assertRaises(barrier.SingletonBarrierError):
                    barrier.wait_singleton(19, lambda: value, mock.Mock(), sleeping)
                sleeping.assert_not_called()
        deadline = RuntimeError('ORIGINAL_DEADLINE_UNKNOWN_HELPER')
        budget = mock.Mock(side_effect=[None, None, deadline])
        sleeping = mock.Mock()
        with self.assertRaises(RuntimeError) as failed:
            barrier.wait_singleton(19, lambda: [19, 4000000], budget, sleeping)
        self.assertIs(failed.exception, deadline)
        sleeping.assert_called_once_with(.001)
        namespace = {'__name__': 'e208_bounded_barrier_control'}
        source = (ROOT / 'assets/development_sampling_worker_singleton_barrier_v1.py').read_text(encoding='utf-8')
        exec(compile(source, '<pure callback barrier copy>', 'exec'), namespace)
        self.assertEqual(namespace['MAX_BARRIER_ITERATIONS'], 240001)
        namespace['MAX_BARRIER_ITERATIONS'] = 3
        sleeping = mock.Mock()
        with self.assertRaises(namespace['SingletonBarrierError']):
            namespace['wait_singleton'](19, lambda: [19, 23], mock.Mock(), sleeping)
        self.assertEqual(sleeping.call_args_list, [mock.call(.001), mock.call(.001)])

    def test_barrier_is_pure_and_never_issues_authority(self):
        tree = source_tree('assets/development_sampling_worker_singleton_barrier_v1.py')
        self.assertFalse(any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.Call) and call_name(node.func) in
            ('time.monotonic', 'time.time', 'open', 'Path', 'subprocess.Popen') for node in ast.walk(tree)))
        described = barrier.describe()
        self.assert_metadata_only(described)
        self.assertIs(described['lifetime_renewed'], False)
        self.assertIs(described['cached_singleton_admission'], False)
        callbacks = [mock.Mock() for unused in range(3)]
        for root in (True, 0, -1, 19.0, 0x100000000):
            with self.subTest(root=root):
                with self.assertRaises(barrier.SingletonBarrierError):
                    barrier.wait_singleton(root, *callbacks)
        for callback in callbacks:
            callback.assert_not_called()
        self.assertFalse(any(hasattr(barrier, name) for name in
            ('issue_capability', 'open_model_init_entry', 'launch', 'create_job', 'set_deadline')))

    def test_optional_root_only_role_pairs_remain_metadata(self):
        profile, before, after = optional_pairs(1)
        ledger = replay(profile, before, after)
        result = ledger.require_complete()
        self.assertEqual([row['role'] for row in result['process_roles']], ['ROOT'])
        self.assertEqual(result['process_roles'][0]['exit_code'], 2)
        self.assertEqual(result['continued_event_count'], len(before))
        self.assert_metadata_only(result)
        self.assertIs(result['root_exit_two_does_not_mean_import_pass'], True)

    def test_optional_root_cmd_role_pairs_remain_metadata(self):
        profile, before, after = optional_pairs(2)
        ledger = replay(profile, before, after)
        result = ledger.require_complete()
        self.assertEqual([row['role'] for row in result['process_roles']], ['ROOT', 'CMD_VERSION_QUERY'])
        self.assertEqual([row['exit_code'] for row in result['process_roles']], [2, 0])
        self.assertTrue(all(row['create_continue_verified'] and row['exit_continue_verified']
                            for row in result['process_roles']))
        self.assert_metadata_only(result)

    def test_optional_three_roles_preserve_known_conhost_tail(self):
        profile, before, after = optional_pairs(3)
        cmd_exit = next(row['sequence'] for row in before
                       if row['type'] == 'EXIT_PROCESS' and row['pid'] == before[87]['pid'])
        ledger = replay(profile, before, after, stop=cmd_exit)
        conhost_pid = next(row['pid'] for row in before if row['type'] == 'CREATE_PROCESS'
                           and row['identity']['executable'].lower().endswith('\\conhost.exe'))
        joined = ledger.require_members(sorted([profile['root_pid'], conhost_pid]))
        self.assertIs(joined['actual_authority'], False)
        for pre, final in zip(before[cmd_exit:], after[cmd_exit:]):
            ledger.observe_before_continue(copy.deepcopy(pre))
            ledger.observe_after_continue(copy.deepcopy(final))
        result = ledger.require_complete()
        self.assertEqual([row['role'] for row in result['process_roles']], ['ROOT', 'CMD_VERSION_QUERY', 'CONHOST'])
        self.assertEqual(result['event_count'], 209)
        self.assert_metadata_only(result)

    def test_role_lifecycle_rejection_is_sticky(self):
        profile, before, after = optional_pairs(1)
        for case in ('missing_create', 'partial_create', 'continue_failed', 'missing_exit'):
            with self.subTest(case=case):
                ledger = roles.NativeRoleLedger(copy.deepcopy(profile))
                with self.assertRaises(roles.RoleValidationError) as rejected:
                    if case == 'missing_create':
                        orphan = copy.deepcopy(before[1]); set_sequence(orphan, 1)
                        ledger.observe_before_continue(orphan)
                    elif case == 'partial_create':
                        partial = copy.deepcopy(before[0]); partial['capture_status'] = 'PARTIAL'
                        ledger.observe_before_continue(partial)
                    elif case == 'continue_failed':
                        ledger.observe_before_continue(copy.deepcopy(before[0]))
                        failed = copy.deepcopy(after[0]); failed['continue_calls'][0]['return_value'] = 0
                        ledger.observe_after_continue(failed)
                    else:
                        ledger = replay(profile, before, after, stop=len(before)-1)
                        ledger.require_members([])
                        ledger.require_complete()
                with self.assertRaises(roles.RoleValidationError) as repeated:
                    ledger.require_complete()
                self.assertIs(repeated.exception, rejected.exception)
        ledger = replay(profile, before, after, stop=1)
        with self.assertRaises(roles.RoleValidationError) as rejected:
            ledger.require_members([profile['root_pid'], 4000000])
        with self.assertRaises(roles.RoleValidationError) as repeated:
            ledger.observe_before_continue(copy.deepcopy(before[1]))
        self.assertIs(repeated.exception, rejected.exception)
        profile, all_before, all_after = saved_templates()
        ledger = replay(profile, all_before, all_after, stop=1)
        unknown_create = copy.deepcopy(next(row for row in all_before
            if row['type'] == 'CREATE_PROCESS' and row['pid'] != profile['root_pid']))
        set_sequence(unknown_create, 2)
        unknown_create['identity']['executable'] = 'C:\\Windows\\System32\\powershell.exe'
        with self.assertRaises(roles.RoleValidationError) as rejected:
            ledger.observe_before_continue(unknown_create)
        with self.assertRaises(roles.RoleValidationError) as repeated:
            ledger.require_complete()
        self.assertIs(repeated.exception, rejected.exception)
        empty = roles.NativeRoleLedger(copy.deepcopy(profile))
        empty.require_members([])
        with self.assertRaises(roles.RoleValidationError):
            empty.require_complete()

    def test_debug_flags_are_separate_from_original_runtime_profile(self):
        runtime = source_tree('assets/development_sampling_cpu_runtime_v1.py')
        validator = function_node(runtime, 'validate_profile')
        profile_gate = ast.parse("profile['worker_creation_flags'] == 12", mode='eval').body
        self.assertTrue(any(ast.dump(node, include_attributes=False) == ast.dump(profile_gate, include_attributes=False)
                            for node in ast.walk(validator)))
        boot = source_tree('assets/development_sampling_native_model_init_bootstrap_v5.py')
        policy_rows = [node.value for node in boot.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == 'DEBUG_LAUNCH_POLICY' for target in node.targets)]
        self.assertEqual(len(policy_rows), 1)
        policy = closed_literal(policy_rows[0])
        self.assertEqual(policy['worker_creation_flags'], 13)
        self.assertEqual(type(policy['worker_creation_flags']), int)
        parent = source_tree('assets/development_sampling_native_model_init_parent_v5.py')
        self.assertFalse(any(isinstance(node, ast.Call) and call_name(node.func) == 'subprocess.Popen'
                             for node in ast.walk(parent)))
        pump = source_tree('assets/development_sampling_model_init_debug_pump_v1.py')
        launches = [node for node in ast.walk(pump) if isinstance(node, ast.Call)
                    and call_name(node.func) == 'subprocess.Popen']
        self.assertEqual(len(launches), 1)
        flags = next(value.value for value in launches[0].keywords if value.arg == 'creationflags')
        self.assertEqual(call_name(flags), 'DEBUG_CREATION_FLAGS')
        pure = pure_pump_namespace()
        self.assertEqual(type(pure['DEBUG_CREATION_FLAGS']), int)
        self.assertEqual(pure['DEBUG_CREATION_FLAGS'], policy['worker_creation_flags'])
        self.assertIs(pure['describe']()['original_runtime_flags_changed'], False)
        self.assertGreaterEqual(pure['MAX_MEMBER_QUERIES'], 2 * 240 / .01)
        self.assertEqual(pure['MAX_MEMBER_SAVED_SAMPLES'], 64)
        self.assertEqual(pure['MAX_NORMAL_EVENTS'] + pure['MAX_CLEANUP_EVENTS'], pure['MAX_EVENTS'])
        for field, constant in (('maximum_events', 'MAX_EVENTS'), ('maximum_roles', 'MAX_ROLES'),
                ('maximum_normal_events', 'MAX_NORMAL_EVENTS'), ('maximum_cleanup_events', 'MAX_CLEANUP_EVENTS'),
                ('maximum_member_queries', 'MAX_MEMBER_QUERIES'),
                ('maximum_cleanup_member_queries', 'MAX_CLEANUP_MEMBER_QUERIES'),
                ('maximum_saved_member_samples', 'MAX_MEMBER_SAVED_SAMPLES'),
                ('observed_tree_rss_bytes', 'HOST_RSS_BYTES')):
            self.assertEqual(policy[field], pure[constant], field)

    def test_canonical_chain_and_initializer_invariants(self):
        for old, new in MIGRATIONS.items():
            path = 'assets/' + new + '.py'
            tree = source_tree(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, {'assets.' + name for name in MIGRATIONS})
                    if node.module == 'assets':
                        self.assertTrue(all(alias.name not in MIGRATIONS for alias in node.names), path)
                if isinstance(node, ast.Import):
                    self.assertTrue(all(alias.name not in {'assets.' + name for name in MIGRATIONS}
                                        for alias in node.names), path)
        five = tuple(MIGRATIONS.items())[4:]
        for old, new in five:
            original = (ROOT / ('assets/' + old + '.py')).read_text(encoding='utf-8')
            expected = original
            for before, after in MIGRATIONS.items():
                expected = expected.replace(before, after)
            actual = (ROOT / ('assets/' + new + '.py')).read_text(encoding='utf-8')
            self.assertEqual(ast.dump(ast.parse(actual), include_attributes=False),
                             ast.dump(ast.parse(expected), include_attributes=False), new)
        backend = source_tree('assets/development_sampling_source_bound_model_init_backend_v5.py')
        initializer = function_node(backend, 'initialize')
        forbidden = ('backward', 'step', 'sample', 'forward', 'train')
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden for node in ast.walk(initializer)))
        monitor = source_tree('assets/development_sampling_actual_model_monitor_v5.py')
        hook = function_node(monitor, 'before_forward')
        self.assertTrue(any(isinstance(node, ast.Raise) for node in ast.walk(hook)))
        for name in ('begin_cleanup', 'detach_removed_hook', 'finish_cleanup'):
            function = function_node(monitor, name)
            self.assertFalse(any(call in ('self.check', 'admission.require_model_init_capability')
                                 for unused, call, node in calls_in(function)))

    def test_root_create_pause_publication_precedes_continue(self):
        parent = source_tree('assets/development_sampling_native_model_init_parent_v5.py')
        run = function_node(parent, 'run')
        named = calls_in(run)
        publication = [line for line, name, node in named if name == 'boot.publish_atomic'
                       and node.args and isinstance(node.args[0], ast.Constant)
                       and node.args[0].value == 'request_v1.json']
        self.assertEqual(len(publication), 1)
        held = [line for line, name, node in named if name == 'debug_pump.hold_root_create']
        continued = [line for line, name, node in named if name == 'debug_pump.continue_root_create']
        self.assertEqual(len(held), 1)
        self.assertEqual(len(continued), 1)
        self.assertLess(held[0], publication[0])
        self.assertLess(publication[0], continued[0])
        pure = pure_pump_namespace()
        cls = pure['BorrowedModelInitDebugPump']
        observed = object.__new__(cls)
        observed._normal = mock.Mock()
        observed.process = types.SimpleNamespace(pid=19)
        observed.root_held = observed.root_continued = False
        observed.event_count = 0
        observed.pending = observed.pending_record = None
        event = dict(code=3, pid=19)

        def capture():
            observed.pending = object()
            observed.pending_record = dict(event)
            return dict(event)

        observed._capture_native = capture
        observed.ledger = mock.Mock()
        observed._continue = mock.Mock(return_value=dict(event, continued=True))
        observed._remember = mock.Mock()
        observed.receipt = mock.Mock(return_value={'actual_authority': False})
        self.assertEqual(observed.hold_root_create(), event)
        observed.ledger.observe_before_continue.assert_called_once_with(event)
        observed._continue.assert_not_called()
        self.assertIs(observed.root_held, True)
        observed.continue_root_create()
        observed._continue.assert_called_once_with(cleanup=False)
        self.assertIs(observed.root_continued, True)
        rejected = object.__new__(cls)
        rejected.__dict__.update(observed.__dict__)
        rejected.root_held = rejected.root_continued = False
        rejected.event_count = 0
        original = RuntimeError('RAW_CREATE_ROLE_DENIED')
        rejected.ledger = mock.Mock()
        rejected.ledger.observe_before_continue.side_effect = original
        rejected._capture_native = mock.Mock(return_value=event)
        rejected._continue = mock.Mock()
        with self.assertRaises(RuntimeError) as failed:
            rejected.hold_root_create()
        self.assertIs(failed.exception, original)
        rejected._continue.assert_not_called()
        terminal = object.__new__(cls)
        terminal._normal = mock.Mock()
        terminal.root_continued = True
        terminal.binding = {'pid': 19, 'native_create_time_100ns': 12345}
        terminal.events = [dict(code=5, pid=19, continued=True,
            exit_observation={'native_create_time_100ns': 12345})]
        terminal.ledger = types.SimpleNamespace(processes=[{'role': 'ROOT'}], live={}, pending=None)
        terminal.live = {}
        terminal.debug_open_process_ids = set()
        terminal.pending = None
        terminal._capture_native = mock.Mock(side_effect=AssertionError('Terminal debugger waited again'))
        terminal._continue = mock.Mock()
        terminal._remember = mock.Mock()
        terminal.receipt = mock.Mock(return_value={'actual_authority': False})
        self.assertIsNone(terminal.poll())
        terminal._normal.assert_called_once_with()
        terminal._capture_native.assert_not_called()
        terminal._continue.assert_not_called()

    def test_cleanup_drains_debug_events_before_wait_and_close(self):
        parent = source_tree('assets/development_sampling_native_model_init_parent_v5.py')
        cleanup = function_node(parent, '_cleanup_original')
        named = calls_in(cleanup)
        drains = [node.lineno for node in ast.walk(cleanup) if isinstance(node, ast.Attribute)
                  and call_name(node) == 'debug_pump.drain_cleanup']
        waits = [line for line, name, node in named if name == 'process.wait']
        closes = [line for line, name, node in named if name in
                  ('closer.close_original_popen_handle', 'job.close')]
        self.assertTrue(drains)
        self.assertTrue(waits)
        self.assertTrue(closes)
        self.assertLess(min(drains), min(waits))
        self.assertLess(min(drains), min(closes))
        deadline = [node for node in ast.walk(cleanup) if isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Add) and isinstance(node.right, ast.Constant)
                    and node.right.value == 2]
        self.assertEqual(len(deadline), 1)
        self.assertFalse(any(name in ('boot.require_current_worker', 'admission.require_model_init_capability')
                             for unused, name, node in named))
        pure = pure_pump_namespace()
        observed = object.__new__(pure['BorrowedModelInitDebugPump'])
        observed._thread = observed._borrow = mock.Mock()
        observed._normal = mock.Mock(side_effect=AssertionError('Normal authority used during cleanup'))
        observed.cleanup_started = True
        observed.cleanup_drained = False
        observed.job_stop = {'returned': True}
        observed.pending = None
        observed.live = {}
        observed.primary = RuntimeError('PRIOR_STOP_OR_DEADLINE')
        observed._sample = mock.Mock(return_value={'tick': 123})
        observed._capture_native = mock.Mock(return_value=None)
        observed._members = mock.Mock(return_value=[])
        observed.process = types.SimpleNamespace(pid=19)
        observed.launch_held_identity = {'pid': 19}
        observed.events = [{'code': 5, 'pid': 19, 'continued': True}]
        observed.debug_open_process_ids = set()
        observed.original_exit_observation = {'exit_code': 2}
        observed.observe_original_exit = mock.Mock()
        observed._remember = mock.Mock()
        observed.receipt = mock.Mock(return_value={'actual_authority': False})
        result = observed.drain_cleanup()
        self.assertEqual(result['status'], 'ORIGINAL_DEBUG_CLEANUP_DRAINED')
        self.assertIs(result['first_failure_preserved'], True)
        self.assertIs(result['original_job_closed'], False)
        self.assertIs(result['original_popen_closed'], False)
        self.assertIs(result['actual_authority'], False)
        observed._normal.assert_not_called()
        observed.observe_original_exit.assert_called_once_with(cleanup=True)
        self.assertTrue(all(call == mock.call(normal=False) for call in observed._sample.call_args_list))

        # A query-close after EXIT can physically close then fail its trailing
        # observation. Failed-drain disposal must not close that numeric handle
        # again, even if another process has since reused its value.
        closing = object.__new__(pure['BorrowedModelInitDebugPump'])
        closing._thread = mock.Mock()
        closing._sample = mock.Mock()
        closing._checked = mock.Mock()
        closing.k = types.SimpleNamespace(ContinueDebugEvent=mock.Mock())
        closing.cleanup_started = True
        closing.job_stop = {'returned': True}
        closing.pending = object()
        closing.pending_record = dict(code=5, pid=19, tid=20, continue_attempts=0,
                                      continued=False, continue_status=65538)
        closing.live = {19: {'handle': 624}}
        closing.debug_open_process_ids = {19}
        closing.duplicate_close_receipts = []
        closing.abandoned_query_closes = []
        original_close = RuntimeError('AFTER_PHYSICAL_CLOSE_OBSERVATION_FAILED')
        original_close.debug_handle_close_receipt = {'original_handle': 624, 'closed': True}
        closing._close_handle = mock.Mock(side_effect=original_close)
        closing._remember = mock.Mock()
        with self.assertRaises(RuntimeError) as failed:
            closing._continue(cleanup=True)
        self.assertIs(failed.exception, original_close)
        self.assertIs(closing.live[19]['duplicate_close_attempted'], True)
        closing.close_owned_queries_after_failed_drain()
        closing._close_handle.assert_called_once_with(624, 'OWNED_QUERY_AFTER_EXIT_CONTINUE')

        # Popen creation may succeed before duplicate/registry setup fails.
        # The exact created object and its held birth remain available for
        # physical cleanup; no foreign PID lookup or normal capability runs.
        partial = object.__new__(pure['BorrowedModelInitDebugPump'])
        partial._normal = partial._thread = mock.Mock()
        partial.launch_attempted = False
        partial.process = partial.binding = None
        partial.owner_pid, partial.owner_thread, partial.job = 17, 18, 476
        partial.root_executable = str(ROOT / '.venv/Scripts/python.exe')
        partial.root_commandline = 'synthetic bound original argv'
        partial.native_job = mock.Mock()
        duplicate_error = RuntimeError('ORIGINAL_QUERY_DUPLICATE_FAILED')
        partial.native_job.duplicate_to.side_effect = duplicate_error
        partial.native = mock.Mock()
        partial._birth_exit = mock.Mock(return_value=(12345, 259))
        partial._remember = mock.Mock()
        partial.receipt = mock.Mock(return_value={'actual_authority': False})
        actual_popen = types.SimpleNamespace(pid=19, _handle=624)
        subprocess_fixture = types.ModuleType('subprocess')
        subprocess_fixture.DEVNULL = -3
        subprocess_fixture.list2cmdline = mock.Mock(return_value=partial.root_commandline)
        subprocess_fixture.Popen = mock.Mock(return_value=actual_popen)
        with mock.patch.dict(sys.modules, {'subprocess': subprocess_fixture}):
            with self.assertRaises(RuntimeError) as failed:
                partial.launch_original([partial.root_executable], str(ROOT),
                    {'CUDA_VISIBLE_DEVICES': ''}, object(), object())
        self.assertIs(failed.exception, duplicate_error)
        self.assertIs(partial.original_process, actual_popen)
        self.assertEqual(partial.launch_held_identity['pid'], 19)
        self.assertEqual(partial.launch_held_identity['handle_value'], 624)
        self.assertEqual(partial.launch_held_binding['native_create_time_100ns'], 12345)
        partial.native_job.duplicate_to.assert_called_once_with(actual_popen)
        partial.native_job.attach_and_resume.assert_not_called()
        partial.native.original_worker_close_binding.assert_not_called()
        partial._normal = mock.Mock(side_effect=AssertionError('Normal capability used for partial cleanup'))
        partial._borrow = mock.Mock(return_value={'attached': False})
        partial.qpc = mock.Mock()
        partial.descriptor = {'owner_pid': 17}
        partial.cleanup_started = False
        partial.cleanup_descriptor = None
        partial.original_process_fallback_stop = None
        partial._sample = mock.Mock(return_value={'tick': 123})
        partial._checked = mock.Mock()
        partial.k = types.SimpleNamespace(TerminateProcess=mock.Mock())
        partial.c = types.SimpleNamespace(c_void_p=lambda value: value)
        pure['time'] = types.SimpleNamespace(monotonic=lambda: 10.0)
        partial.begin_cleanup({'descriptor': partial.descriptor}, wait_deadline=12.0)
        partial._normal.assert_not_called()
        self.assertIs(partial.job_stop['returned'], True)
        stop = partial.original_process_fallback_stop
        self.assertEqual(stop['original_held_identity']['pid'], 19)
        self.assertEqual(stop['original_held_identity']['handle_value'], 624)
        self.assertIs(stop['no_foreign_pid_target'], True)
        partial._checked.assert_called_once()
        self.assertEqual(partial._checked.call_args[0][1], [624, 2])


if __name__ == '__main__':
    unittest.main()
