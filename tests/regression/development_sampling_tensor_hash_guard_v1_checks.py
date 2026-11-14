"""Six source-bound CPU controls for the frozen E212 hash guard refinement.

Selected production AST runs with FakeTensor, fake native owner and fake model
objects. None has native, framework, GPU, model or publication authority. The
old and new callback counts are fixture observations only: fewer independent
observations cannot prove identical instantaneous observations or continuous
resource enforcement. Saved E211 controls are custody, never rerun here.
"""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'logs/e212_hash_guard_model_init_20261012'
PREVIOUS = ROOT / 'logs/e211_comspec_model_init_20261012'
FROZEN = 'assets/probe_development_sampling_source_cost_v7.py'
DRIVER = 'assets/probe_development_sampling_native_model_init_v9.py'
THIS_CONTROL = 'tests/regression/development_sampling_tensor_hash_guard_v1_checks.py'
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v9.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v9.py'
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v9.py'
PUMP = 'assets/development_sampling_model_init_debug_pump_v2.py'
PUMP_SHA256 = '9b719fc55703509ca4648a5ecd4b7b3dc4066664b142f2d4918beefee87dd628'
ROLES = 'assets/development_sampling_native_process_roles_v2.py'
ROLES_SHA256 = '4c21205509f604990b163ba4e7bf125258643b99eacd4b6d5be03354b60739d3'
ACTORS = (
    ('development_sampling_native_model_init_bootstrap_v8', 'development_sampling_native_model_init_bootstrap_v9'),
    ('development_sampling_native_model_init_parent_v8', 'development_sampling_native_model_init_parent_v9'),
    ('development_sampling_native_model_init_worker_v8', 'development_sampling_native_model_init_worker_v9'),
    ('development_sampling_model_init_admission_v8', 'development_sampling_model_init_admission_v9'),
    ('development_sampling_actual_model_monitor_v8', 'development_sampling_actual_model_monitor_v9'),
    ('development_sampling_native_gpu_target_v8', 'development_sampling_native_gpu_target_v9'),
    ('development_sampling_inference_source_loader_v9', 'development_sampling_inference_source_loader_v10'),
    ('development_sampling_source_bound_model_init_backend_v8', 'development_sampling_source_bound_model_init_backend_v9'),
)
MIGRATIONS = dict(ACTORS)
MIGRATIONS.update({
    'probe_development_sampling_native_model_init_v8': 'probe_development_sampling_native_model_init_v9',
    'logs/e211_comspec_model_init_20261012': 'logs/e212_hash_guard_model_init_20261012',
    'e211_native_model_init_protocol_v1': 'e212_native_model_init_protocol_v1',
})
STAGES = ['detach', 'cpu', 'contiguous', 'numpy', 'bytes', 'sha256_update']
PAYLOAD = b'\x00\x01fixture-tensor-payload\xff'


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def dump(node):
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def top_function(tree, name):
    values = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(values) != 1:
        raise AssertionError('Exactly one source function: ' + name)
    return values[0]


def source_class(tree, name):
    values = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(values) != 1:
        raise AssertionError('Exactly one source class: ' + name)
    return values[0]


def method(node, name):
    return top_function(node, name)


def assignments(tree):
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}


def literal(node, names=None):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [literal(value, names) for value in node.elts]
        return set(values) if isinstance(node, ast.Set) else tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict) and all(key is not None for key in node.keys):
        return {literal(key, names): literal(value, names) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.Name) and names is not None and node.id in names:
        return literal(names[node.id], names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        return literal(node.left, names) << literal(node.right, names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return literal(node.left, names) * literal(node.right, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == 'dict' and not node.args and all(keyword.arg is not None for keyword in node.keywords):
            return {keyword.arg: literal(keyword.value, names) for keyword in node.keywords}
        if node.func.id == 'frozenset' and len(node.args) == 1 and not node.keywords:
            return frozenset(literal(node.args[0], names))
        if node.func.id == 'len' and len(node.args) == 1 and not node.keywords:
            return len(literal(node.args[0], names))
    raise AssertionError('Closed source literal required: ' + dump(node))


def migrated(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is str:
            for old, new in MIGRATIONS.items():
                node.value = node.value.replace(old, new)
        elif isinstance(node, ast.alias):
            node.name = MIGRATIONS.get(node.name, node.name)
        elif isinstance(node, ast.ImportFrom) and node.module in MIGRATIONS:
            node.module = MIGRATIONS[node.module]
    return tree


def compile_nodes(nodes, namespace, filename):
    module = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(module, filename, 'exec'), namespace)
    return namespace


def hash_function(hashlib_module=hashlib):
    return compile_nodes([top_function(source_tree(FROZEN), 'nested_tensor_hash')],
                         {'hashlib': hashlib_module}, '<frozen-hash-fake-tensor-only>')['nested_tensor_hash']


class FakeTensor:
    dtype = 'torch.float32'
    shape = (2, 3)

    def __init__(self, trace=None, failure_stage=None, failure=None):
        self.trace = [] if trace is None else trace
        self.failure_stage, self.failure = failure_stage, failure

    def _operation(self, stage, result):
        self.trace.append(stage)
        if self.failure_stage == stage:
            raise self.failure
        return result

    def detach(self):
        return self._operation('detach', self)

    def cpu(self):
        return self._operation('cpu', self)

    def contiguous(self):
        return self._operation('contiguous', self)

    def numpy(self):
        return self._operation('numpy', self)

    def tobytes(self):
        return self._operation('bytes', PAYLOAD)


def tracing_hashlib(trace, failure=None):
    class Digest:
        def __init__(self):
            self.digest = hashlib.sha256()

        def update(self, raw):
            if raw == PAYLOAD:
                trace.append('sha256_update')
                if failure is not None:
                    raise failure
            self.digest.update(raw)

        def hexdigest(self):
            return self.digest.hexdigest()
    return types.SimpleNamespace(sha256=Digest)


def expected_bytes(item):
    """Independent historical byte convention, with no tensor operations."""
    if isinstance(item, FakeTensor):
        return str((str(item.dtype), tuple(item.shape))).encode() + PAYLOAD
    if isinstance(item, dict):
        return b'dict' + b''.join(expected_bytes(key) + expected_bytes(item[key])
                                for key in sorted(item, key=lambda value: (type(value).__name__, str(value))))
    if isinstance(item, (tuple, list)):
        return type(item).__name__.encode() + b''.join(expected_bytes(child) for child in item)
    return repr((type(item).__name__, item)).encode()


def require_fixture(condition, message):
    if not condition:
        raise ValueError(message)


def monitor_fixture(native):
    tree = source_tree(MONITOR)
    original = source_class(tree, 'ActualModelMonitor')
    selected = ast.ClassDef(name='ActualModelMonitor', bases=[], keywords=[], decorator_list=[],
                            body=[copy.deepcopy(method(original, name)) for name in
                                  ('failure_facts', 'tensor_hash_check')])
    namespace = compile_nodes([top_function(tree, 'require'), top_function(tree, '_fact'),
                               top_function(tree, '_pure_record'), selected],
                              {'_MONITORS': {}}, '<source-bound-monitor-fake-native-only>')
    monitor = namespace['ActualModelMonitor']()
    monitor._capability = object()
    namespace['_MONITORS'][monitor] = monitor._capability
    monitor._native = native
    monitor._cleanup_started = monitor._cleanup_finished = False
    monitor._primary_failure = None
    monitor._secondary_failures = []
    return monitor, namespace


class FakeNative:
    """A pure call counter; its category names are injected failure fixtures."""
    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure
        self.descriptor = dict(schema='development_sampling_owned_qpc_clock_v1', backend='WINDOWS_QPC_RAW_V1',
            host_id='a' * 64, boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000,
            owner_nonce='b' * 32, owner_pid=1, owner_create_time=1., owner_start_tick=1000,
            owner_deadline_tick=901000, wall_seconds=900)

    def check(self, label):
        self.calls.append(label)
        if self.failure is not None:
            raise self.failure
        return 239.0

    def sample(self):
        self.check('fixed_qpc_reader')
        return {key: self.descriptor[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz')} | {
            'tick': 1000 + len(self.calls)}


def old_guard_fixture(native):
    tree = source_tree('assets/development_sampling_owned_clock_v1.py')
    constants = [node for node in tree.body if isinstance(node, ast.Assign)]
    names = ('require', 'integer', '_keys', 'validate_sample', 'validate_descriptor', 'require_domain')
    namespace = compile_nodes(constants + [source_class(tree, 'OwnedClockError')]
                              + [top_function(tree, name) for name in names] + [source_class(tree, 'Guard')],
                              dict(math=math, re=re), '<source-bound-clock-fake-readers-only>')
    init_guard = source_class(source_tree('assets/development_sampling_actual_model_monitor_v8.py'), '_InitGuard')
    selected = ast.ClassDef(name='_InitGuard', bases=[], keywords=[], decorator_list=[],
                            body=[copy.deepcopy(method(init_guard, 'check'))])
    guard_namespace = compile_nodes([selected], {}, '<source-bound-old-init-guard-fake-entry-only>')
    guard = guard_namespace['_InitGuard']()
    guard.entry = native
    guard.original = namespace['Guard'](native.descriptor, sample_reader=native.sample, owned_stop_reader=lambda: False)
    return guard


def adapted_encoder_method(name):
    node = copy.deepcopy(method(source_class(source_tree(FROZEN), 'TorchColdBackend'), name))
    class Adapt(ast.NodeTransformer):
        def visit_Name(self, value):
            if value.id in ('nested_tensor_hash', 'ENCODER'):
                return ast.copy_location(ast.Attribute(value=ast.Name(id='frozen', ctx=ast.Load()),
                                                       attr=value.id, ctx=value.ctx), value)
            return value

        def visit_Attribute(self, value):
            value = self.generic_visit(value)
            if value.attr == 'check' and isinstance(value.value, ast.Attribute) and value.value.attr == 'guard':
                value.value, value.attr = value.value.value, 'tensor_hash_check'
            return value
    return Adapt().visit(node)


def recursive_source_names(seed):
    names, pending = set(seed), list(seed)
    while pending:
        relative = pending.pop()
        for node in ast.walk(source_tree(relative)):
            dependencies = []
            if isinstance(node, ast.ImportFrom):
                if node.module == 'assets':
                    dependencies = ['assets/' + value.name + '.py' for value in node.names]
                elif (node.module or '').startswith(('assets.', 'utils.', 'models.', 'datasets.')):
                    dependencies = [node.module.replace('.', '/') + '.py']
            elif isinstance(node, ast.Import):
                dependencies = [value.name.replace('.', '/') + '.py' for value in node.names
                                if value.name.startswith(('assets.', 'utils.', 'models.', 'datasets.'))]
            for dependency in dependencies:
                if (ROOT / dependency).is_file() and dependency not in names:
                    names.add(dependency)
                    pending.append(dependency)
    return sorted(names)


class TensorHashGuardChecks(unittest.TestCase):
    def test_frozen_hash_bytes_nested_order_and_every_operation_boundary(self):
        trace, callbacks = [], []
        tensor = FakeTensor(trace)
        torch = types.SimpleNamespace(Tensor=FakeTensor)
        hasher = hash_function(tracing_hashlib(trace))
        value = {'z': [tensor, (None, True)], 4: ('body',), 'a': 2.5}
        expected = hashlib.sha256(expected_bytes(value)).hexdigest()
        actual = hasher(value, torch, check=lambda: callbacks.append(tuple(trace)))
        self.assertEqual(actual, expected)
        self.assertEqual(hasher(dict(reversed(list(value.items()))), torch), expected)
        self.assertEqual(hasher([1, 2], torch), hashlib.sha256(expected_bytes([1, 2])).hexdigest())
        self.assertNotEqual(hasher([1, 2], torch), hasher((1, 2), torch))
        self.assertEqual(trace[:6], STAGES)
        # Twelve traversal nodes each retain entry/exit checks; one tensor adds
        # its six operation before/after checks. No real tensor is constructed.
        self.assertEqual(len(callbacks), 36)
        single_trace, single_checks = [], []
        self.assertEqual(hash_function(tracing_hashlib(single_trace))(
            FakeTensor(single_trace), torch, check=lambda: single_checks.append(tuple(single_trace))),
            hashlib.sha256(expected_bytes(tensor)).hexdigest())
        self.assertEqual(len(single_checks), 14)
        self.assertEqual(single_checks, [tuple(STAGES[:count]) for count in
                                        (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6)])

    def test_each_logical_callback_failure_keeps_partial_receipt_and_first_cause(self):
        torch = types.SimpleNamespace(Tensor=FakeTensor)
        for failed_call in range(1, 15):
            with self.subTest(failed_callback=failed_call):
                cause = RuntimeError('CPU callback fixture ' + str(failed_call))
                counter, trace = [0], []
                def check():
                    counter[0] += 1
                    if counter[0] == failed_call:
                        raise cause
                with self.assertRaises(RuntimeError) as caught:
                    hash_function(tracing_hashlib(trace))(FakeTensor(trace), torch, check=check)
                self.assertIs(caught.exception, cause)
                receipt = cause.tensor_hash_receipt
                self.assertEqual(receipt['schema'], 'development_sampling_tensor_hash_operations_v1')
                self.assertEqual(receipt['stages'], STAGES)
                self.assertEqual(receipt['state_codes'],
                                 {'0': 'NOT_ENTERED', '1': 'ENTERED', '2': 'RETURNED', '3': 'POSTCHECK_RETURNED'})
                self.assertEqual(receipt['visited_nodes'], int(failed_call > 1))
                states = [] if failed_call == 1 else [[1] + [
                    0 if failed_call <= 2 + 2 * index else 2 if failed_call == 3 + 2 * index else 3
                    for index in range(6)]]
                self.assertEqual(receipt['tensor_states'], states)
                self.assertEqual(trace, STAGES[:max(0, (failed_call - 1) // 2)])
                self.assertEqual(counter[0], failed_call)
        # Callback refusal through the production monitor remains the exact
        # first cause on a later invocation, without a second fake native call.
        cause = RuntimeError('first callback refusal')
        native = FakeNative(cause)
        monitor, _ = monitor_fixture(native)
        for _ in range(2):
            with self.assertRaises(RuntimeError) as caught:
                hash_function()(FakeTensor(), torch,
                                check=lambda: monitor.tensor_hash_check('checkpoint_tensor_hash_entry'))
            self.assertIs(caught.exception, cause)
            self.assertEqual(cause.tensor_hash_receipt['visited_nodes'], 0)
        self.assertEqual(native.calls, ['checkpoint_tensor_hash_entry'])
        self.assertIs(monitor._primary_failure, cause)

    def test_six_operation_exceptions_keep_entered_and_returned_stage_facts(self):
        torch = types.SimpleNamespace(Tensor=FakeTensor)
        for index, stage in enumerate(STAGES):
            with self.subTest(failed_operation=stage):
                cause = LookupError('CPU operation fixture ' + stage)
                trace, checks = [], []
                tensor = FakeTensor(trace, stage, cause)
                module = tracing_hashlib(trace, cause if stage == 'sha256_update' else None)
                with self.assertRaises(LookupError) as caught:
                    hash_function(module)(tensor, torch, check=lambda: checks.append(True))
                self.assertIs(caught.exception, cause)
                self.assertEqual(trace, STAGES[:index + 1])
                self.assertEqual(len(checks), 2 + 2 * index)
                self.assertEqual(cause.tensor_hash_receipt['visited_nodes'], 1)
                self.assertEqual(cause.tensor_hash_receipt['tensor_states'],
                                 [[1] + [3] * index + [1] + [0] * (5 - index)])

    def test_one_original_native_gate_registration_lifecycle_and_sticky_refusals(self):
        old_native = FakeNative()
        old_guard_fixture(old_native).check('checkpoint_tensor_hash_entry')
        self.assertEqual(old_native.calls, ['checkpoint_tensor_hash_entry', 'fixed_qpc_reader', 'fixed_qpc_reader'])
        native = FakeNative()
        monitor, namespace = monitor_fixture(native)
        self.assertEqual(monitor.tensor_hash_check('checkpoint_tensor_hash_entry'), 239.0)
        self.assertEqual(monitor.tensor_hash_check('model_tensor_hash_entry'), 239.0)
        self.assertEqual(native.calls, ['checkpoint_tensor_hash_entry', 'model_tensor_hash_entry'])
        for label in ('other', '', None, 1):
            with self.subTest(label=label):
                rejected = FakeNative()
                current, _ = monitor_fixture(rejected)
                with self.assertRaises(ValueError) as first:
                    current.tensor_hash_check(label)
                with self.assertRaises(ValueError) as sticky:
                    current.tensor_hash_check('model_tensor_hash_entry')
                self.assertIs(sticky.exception, first.exception)
                self.assertEqual(rejected.calls, [])
        for field in ('_cleanup_started', '_cleanup_finished'):
            current, _ = monitor_fixture(FakeNative())
            setattr(current, field, True)
            with self.assertRaises(ValueError):
                current.tensor_hash_check('checkpoint_tensor_hash_entry')
            self.assertEqual(current._native.calls, [])
        del namespace['_MONITORS'][monitor]
        with self.assertRaises(ValueError):
            monitor.tensor_hash_check('checkpoint_tensor_hash_entry')
        self.assertEqual(len(native.calls), 2)
        for category in ('qpc_domain', 'qpc_regression', 'inclusive_240_deadline', 'owned_stop',
                         'source_runtime_identity', 'native_birth_image_argv', 'job_membership', 'rss_cap', 'export_cap'):
            with self.subTest(injected_native_failure=category):
                cause = RuntimeError('Injected native fixture: ' + category)
                rejected = FakeNative(cause)
                current, _ = monitor_fixture(rejected)
                for _ in range(2):
                    with self.assertRaises(RuntimeError) as caught:
                        current.tensor_hash_check('checkpoint_tensor_hash_entry')
                    self.assertIs(caught.exception, cause)
                self.assertEqual(rejected.calls, ['checkpoint_tensor_hash_entry'])
        old, new = source_tree('assets/development_sampling_native_model_init_bootstrap_v8.py'), source_tree(BOOTSTRAP)
        for name in ('_record', '_identity_checks', '_process_observation', '_sample', '_stop', '_check'):
            self.assertEqual(dump(top_function(new, name)), dump(top_function(migrated(old), name)), name)
        self.assertEqual(dump(source_class(new, 'NativeWorkerObservation')),
                         dump(source_class(migrated(source_tree('assets/development_sampling_native_model_init_bootstrap_v8.py')),
                                           'NativeWorkerObservation')))

    def test_encoder_loading_hash_readonly_cuda_and_split_phase_contract(self):
        tree = source_tree(BACKEND)
        backend = source_class(tree, 'SourceBoundModelInitBackend')
        for name in ('initialize_encoder_state', 'state_hash'):
            self.assertEqual(dump(method(backend, name)), dump(adapted_encoder_method(name)), name)
        state = {'weights': FakeTensor()}
        encoder = hashlib.sha256(expected_bytes(state)).hexdigest()
        selected = ast.ClassDef(name='Core', bases=[], keywords=[], decorator_list=[],
                               body=[copy.deepcopy(method(backend, name)) for name in ('initialize_encoder_state', 'state_hash')])
        namespace = compile_nodes([selected], dict(require=require_fixture,
            frozen=types.SimpleNamespace(nested_tensor_hash=hash_function(), ENCODER=encoder)), '<source-bound-encoder-fake-model-only>')
        events, callbacks = [], []
        class Monitor:
            def action(self, label, operation):
                events.append(('action', label))
                return operation()

            def check(self, label):
                events.append(('check', label))

            def tensor_hash_check(self, label):
                callbacks.append(label)
        class Model:
            def load_state_dict(self, value, *, strict):
                events.append(('load_state_dict', strict))
                require_fixture(value is state and strict is True, 'Same checkpoint dictionary and strict loading')

            def requires_grad_(self, value):
                events.append(('requires_grad', value))

            def eval(self):
                events.append(('eval',))

            def to(self, value):
                events.append(('to', value))

            def state_dict(self):
                events.append(('state_dict',))
                return state
        core = namespace['Core']()
        core.monitor, core.model = Monitor(), Model()
        core.torch, core.device = types.SimpleNamespace(Tensor=FakeTensor), object()
        core.initialize_encoder_state({'encoder': state})
        self.assertEqual([value[1] for value in events if value[0] == 'action'],
            ['checkpoint_encoder_hash', 'model_load_state_dict', 'model_requires_grad_disabled', 'model_eval',
             'model_cuda_transfer', 'model_state_dict_snapshot', 'model_state_tensor_hash'])
        self.assertEqual([value for value in events if value[0] not in ('action', 'check')],
                         [('load_state_dict', True), ('requires_grad', False), ('eval',), ('to', core.device), ('state_dict',)])
        self.assertEqual(callbacks, ['checkpoint_tensor_hash_entry'] * 18 + ['model_tensor_hash_entry'] * 18)
        self.assertEqual(core.state_hash(), encoder)
        self.assertEqual(callbacks[-18:], ['model_tensor_hash_entry'] * 18)
        phases = literal(assignments(source_tree(MONITOR))['_ACTION_PHASES'])
        self.assertEqual(phases['checkpoint_encoder_hash'], ('checkpoint_encoder_hash', True, True))
        self.assertEqual(phases['model_cuda_transfer'], ('model_cuda_transfer', True, True))
        self.assertEqual(phases['model_load_state_dict'], ('model_state_load', True, True))
        self.assertNotIn('model_state_tensor_hash', phases)
        declared = assignments(source_tree(BOOTSTRAP))
        names = literal(declared['PHASE_NAMES'], declared)
        self.assertEqual(len(names), 22)
        self.assertEqual(literal(declared['PHASE_EVENT_CAP'], declared), 44)
        self.assertEqual(literal(declared['PHASE_LINE_CAP_BYTES'], declared), 2048)
        self.assertTrue({'checkpoint_encoder_hash', 'model_cuda_transfer', 'model_state_load'} <= names)
        self.assertTrue({'model_checkpoint_load', 'encoder_state_load'}.isdisjoint(names))

    def test_exact_canonical_migration_comspec_caps_and_frozen_source_custody(self):
        added = method(source_class(source_tree(MONITOR), 'ActualModelMonitor'), 'tensor_hash_check')
        expected_added = ast.parse('''def tensor_hash_check(self, label):
    """One complete original native gate at each unchanged hash boundary."""
    _pure_record(self)
    if self._primary_failure is not None:
        raise self._primary_failure
    try:
        require(type(label) is str and label in ('checkpoint_tensor_hash_entry', 'model_tensor_hash_entry'),
                'Exact bounded tensor hash observation label')
        require(not self._cleanup_started and not self._cleanup_finished,
                'Normal initialization actions end before cleanup')
        return self._native.check(label)
    except BaseException as error:
        self.failure_facts(error)
        raise self._primary_failure
''').body[0]
        self.assertEqual(dump(added), dump(expected_added))
        for old, new in ACTORS:
            expected, current = migrated(source_tree('assets/' + old + '.py')), source_tree('assets/' + new + '.py')
            if new == ACTORS[0][1]:
                for node in ast.walk(expected):
                    if isinstance(node, ast.Constant) and node.value in ('model_checkpoint_load', 'encoder_state_load'):
                        node.value = {'model_checkpoint_load': 'model_cuda_transfer', 'encoder_state_load': 'checkpoint_encoder_hash'}[node.value]
                for node in ast.walk(top_function(expected, 'load')):
                    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
                        changes = {dump(ast.parse("protocol['control_tests']", mode='eval').body): 42,
                                   dump(ast.parse("protocol['fresh_control_tests']", mode='eval').body): 6,
                                   dump(ast.parse("protocol['retained_control_tests']", mode='eval').body): 36}
                        if dump(node.left) in changes:
                            node.comparators[0] = ast.Constant(changes[dump(node.left)])
            elif new == ACTORS[4][1]:
                phase_map = assignments(expected)['_ACTION_PHASES']
                for key, value in zip(phase_map.keys, phase_map.values):
                    if isinstance(key, ast.Constant) and key.value in ('checkpoint_encoder_hash', 'model_cuda_transfer'):
                        value.elts = [ast.Constant(key.value), ast.Constant(True), ast.Constant(True)]
                expected_class = source_class(expected, 'ActualModelMonitor')
                index = expected_class.body.index(method(expected_class, 'check')) + 1
                expected_class.body.insert(index, copy.deepcopy(expected_added))
            elif new == ACTORS[7][1]:
                expected_class = source_class(expected, 'SourceBoundModelInitBackend')
                index = expected_class.body.index(method(expected_class, 'prepare'))
                expected_class.body[index:index] = [adapted_encoder_method(name) for name in ('initialize_encoder_state', 'state_hash')]
                for node in ast.walk(top_function(expected, 'describe')):
                    if isinstance(node, ast.keyword) and node.arg == 'inherited_encoder_initialization':
                        node.value = ast.Constant(False)
            self.assertEqual(dump(current), dump(expected), new)
        for path, sha in ((PUMP, PUMP_SHA256), (ROLES, ROLES_SHA256)):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), sha)
        protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
        previous = json.loads((PREVIOUS / 'protocol_v1.json').read_bytes())
        declared = assignments(source_tree(BOOTSTRAP))
        self.assertEqual(literal(declared['DIAGNOSTIC_CAPS']), dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0))
        self.assertEqual(literal(declared['OUTER_WATCHDOG']),
                         dict(wall_seconds=270, host_rss_bytes=4 << 30, poll_seconds=.01, cleanup_seconds=2))
        for key in ('caps', 'diagnostic_caps', 'outer_watchdog', 'model_init', 'debug_launch_policy', 'runtime_profile',
                    'runtime_snapshot', 'closed_shell_environment', 'source_closure_policy', 'source_count_cap',
                    'source_input_byte_cap', 'stdlib_shell_source_snapshot', 'stdlib_shell_source_is_framework_abi_closure'):
            self.assertEqual(protocol[key], previous[key], key)
        self.assertEqual(protocol['closed_shell_environment'], {'COMSPEC': r'C:\Windows\System32\cmd.exe'})
        self.assertEqual((protocol['control_tests'], protocol['fresh_control_tests'], protocol['retained_control_tests']), (42, 6, 36))
        self.assertEqual(protocol['retained_control_evidence']['case_count'], 36)
        self.assertEqual(protocol['tensor_hash_callback_policy'], dict(full_native_checks_per_callback=1,
            previous_full_native_checks_per_callback=3, original_hash_bytes_and_operations_unchanged=True,
            before_after_operation_callbacks_preserved=True, outer_action_guard_unchanged=True,
            sampled_observations_are_not_identical=True, inner_guard_rows_replaced_by_native_trace=True))
        self.assertEqual(protocol['preserved_previous_source_count'], len(previous['sources']))
        self.assertEqual(protocol['execution_scope'], 'MODEL_INIT_ZERO_FORWARD')
        self.assertIs(protocol['native_execution_authorized'], True)
        self.assertIs(protocol['default_execution_changed'], False)
        self.assertEqual(protocol['training_admission'], 'NO_GO')
        self.assertEqual(protocol['full_gradient_scientific_completions'], '0/2')
        self.assertFalse((OUT / 'native_parent_attempt_consumed_v1.json').exists())
        driver_names = assignments(source_tree(DRIVER))
        self.assertEqual(literal(driver_names['CONTROL_TESTS']), 42)
        new_sources = literal(driver_names['NEW'])
        self.assertIn(THIS_CONTROL, new_sources)
        self.assertNotIn('tests/regression/development_sampling_comspec_chain_v1_checks.py', new_sources)
        actual = recursive_source_names(set(new_sources) | literal(declared['MINIMUM_SOURCES'], declared))
        self.assertEqual([row['binding']['path'] for row in protocol['sources']], actual)
        self.assertLessEqual(len(actual), 128)
        self.assertLessEqual(sum((ROOT / relative).stat().st_size for relative in actual), 16 << 20)
        for row in protocol['sources']:
            raw, stat = (ROOT / row['binding']['path']).read_bytes(), (ROOT / row['binding']['path']).stat()
            self.assertEqual(row['binding']['bytes'], len(raw))
            self.assertEqual(row['binding']['sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(row['identity'], dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
                                                   mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns))
        baseline = json.loads((OUT / 'preservation_baseline_v1.json').read_bytes())
        custody = {row['binding']['path']: row for row in baseline['protected_snapshots']}
        for row in previous['sources']:
            self.assertEqual(custody[row['binding']['path']], row)
        self.assertIn(FROZEN, custody)
        self.assertEqual(custody[FROZEN]['binding']['sha256'], hashlib.sha256((ROOT / FROZEN).read_bytes()).hexdigest())
        run = top_function(source_tree(DRIVER), 'run')
        apply_env = ast.parse("env.update(protocol['closed_shell_environment'])", mode='eval').body
        self.assertEqual(sum(dump(node) == dump(apply_env) for node in ast.walk(run)), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
