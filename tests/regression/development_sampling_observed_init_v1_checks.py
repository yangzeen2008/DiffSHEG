"""Eight fresh, source-bound CPU controls for the E215 canonical migration.

Only Python source is read. Selected production definitions run with explicit
fake phase clocks, filesystem metadata, model-shaped objects and capability
registries. They cannot register an actual native entry, load a framework,
decode scientific bytes, issue a process/GPU operation, or reuse an old PASS.
These controls are not an actual initialization, timing or gradient result.
"""
import ast
import builtins
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import types
import unittest
from unittest import mock
import weakref


ROOT = Path(__file__).absolute().parents[2]
NAMESPACE = 'logs/e215_observed_model_init_20261012'
BOOT = 'assets/development_sampling_native_model_init_bootstrap_v10.py'
PARENT = 'assets/development_sampling_native_model_init_parent_v10.py'
WORKER = 'assets/development_sampling_native_model_init_worker_v10.py'
ADMISSION = 'assets/development_sampling_model_init_admission_v10.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v10.py'
TARGET = 'assets/development_sampling_native_gpu_target_v10.py'
LOADER = 'assets/development_sampling_inference_source_loader_v11.py'
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v10.py'
DRIVER = 'assets/probe_development_sampling_native_model_init_v10.py'
PHASE_PLAN = 'assets/development_sampling_model_init_phase_plan_v1.py'
EXPORT_OLD = 'assets/development_sampling_export_size_v1.py'
EXPORT_NEW = 'assets/development_sampling_export_size_v2.py'
FROZEN_HASH = 'assets/probe_development_sampling_source_cost_v7.py'
THIS_CONTROL = 'tests/regression/development_sampling_observed_init_v1_checks.py'
ACTORS = (
    ('assets/development_sampling_native_model_init_bootstrap_v9.py', BOOT),
    ('assets/development_sampling_native_model_init_parent_v9.py', PARENT),
    ('assets/development_sampling_native_model_init_worker_v9.py', WORKER),
    ('assets/development_sampling_model_init_admission_v9.py', ADMISSION),
    ('assets/development_sampling_actual_model_monitor_v9.py', MONITOR),
    ('assets/development_sampling_native_gpu_target_v9.py', TARGET),
    ('assets/development_sampling_inference_source_loader_v10.py', LOADER),
    ('assets/development_sampling_source_bound_model_init_backend_v9.py', BACKEND),
    ('assets/probe_development_sampling_native_model_init_v9.py', DRIVER),
)
RENAMES = {Path(old).stem: Path(new).stem for old, new in ACTORS}
RENAMES.update({'logs/e212_hash_guard_model_init_20261012': NAMESPACE,
                'e212_native_model_init_protocol_v1': 'e215_native_model_init_protocol_v1'})


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def dump(node):
    return ast.dump(node, include_attributes=False)


def function(tree, name):
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(found) != 1:
        raise AssertionError('One exact source function required: ' + name)
    return found[0]


def klass(tree, name):
    found = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(found) != 1:
        raise AssertionError('One exact source class required: ' + name)
    return found[0]


def assignments(tree):
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)}


def literal(node, names=None):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = [literal(item, names) for item in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else set(items) if isinstance(node, ast.Set) else items
    if isinstance(node, ast.Dict) and all(key is not None for key in node.keys):
        return {literal(key, names): literal(value, names) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.Name) and names is not None and node.id in names:
        return literal(names[node.id], names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        return literal(node.left, names) << literal(node.right, names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return literal(node.left, names) * literal(node.right, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == 'dict' and not node.args and all(item.arg is not None for item in node.keywords):
            return {item.arg: literal(item.value, names) for item in node.keywords}
        if node.func.id == 'frozenset' and len(node.args) == 1 and not node.keywords:
            return frozenset(literal(node.args[0], names))
        if node.func.id == 'len' and len(node.args) == 1 and not node.keywords:
            return len(literal(node.args[0], names))
    raise AssertionError('Closed source literal required: ' + dump(node))


def migrated(tree):
    tree = copy.deepcopy(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is str:
            for old, new in RENAMES.items():
                node.value = node.value.replace(old, new)
        elif isinstance(node, ast.alias):
            node.name = RENAMES.get(node.name, node.name)
        elif isinstance(node, ast.ImportFrom):
            node.module = RENAMES.get(node.module, node.module)
    return tree


def execute(nodes, namespace=None):
    namespace = dict(namespace or {})
    namespace.setdefault('__name__', '<E215-source-bound-fake-only>')
    module = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(module, '<E215-source-bound-fake-only>', 'exec'), namespace)
    return namespace


def selected_class(tree, name, methods, *, renamed=None):
    original = klass(tree, name)
    return ast.ClassDef(name=renamed or name, bases=[], keywords=[], decorator_list=[],
        body=[copy.deepcopy(function(original, method)) for method in methods])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expression(text):
    return ast.parse(text, mode='eval').body


def contains(tree, text):
    expected = dump(expression(text))
    return sum(dump(node) == expected for node in ast.walk(tree))


def imported_assets(tree):
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'assets':
            result.update('assets/' + item.name + '.py' for item in node.names)
        elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('assets.'):
            result.add(node.module.replace('.', '/') + '.py')
        elif isinstance(node, ast.Import):
            result.update(item.name.replace('.', '/') + '.py' for item in node.names
                          if item.name.startswith('assets.'))
    return result


def recursive_sources(seed):
    seen, pending = set(seed), list(seed)
    while pending:
        relative = pending.pop()
        tree = source_tree(relative)
        dependencies = imported_assets(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith(('models.', 'utils.', 'datasets.')):
                dependencies.add(node.module.replace('.', '/') + '.py')
            elif isinstance(node, ast.Import):
                dependencies.update(item.name.replace('.', '/') + '.py' for item in node.names
                                    if item.name.startswith(('models.', 'utils.', 'datasets.')))
        for dependency in dependencies:
            if (ROOT / dependency).is_file() and dependency not in seen:
                seen.add(dependency)
                pending.append(dependency)
    return sorted(seen)


def monitor_fixture(*, gate_failure=None, phase_failure=None):
    tree = source_tree(MONITOR)
    mapping = literal(assignments(tree)['_ACTION_PHASES'])
    trace = []
    admission = types.SimpleNamespace(require_model_init_capability=lambda token, **kwargs:
        trace.append(('admission', kwargs.get('stage'))))
    assets = types.SimpleNamespace(development_sampling_model_init_admission_v10=admission)

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        require(name == 'assets' and fromlist == ('development_sampling_model_init_admission_v10',)
                and level == 0, 'Only source-declared fake admission import')
        return assets

    fake_builtins = dict(vars(builtins))
    fake_builtins['__import__'] = fake_import
    namespace = execute([function(tree, 'require'), function(tree, '_fact'),
        selected_class(tree, 'ActualModelMonitor', ('action', 'failure_facts', 'tensor_hash_check'))],
        dict(__builtins__=fake_builtins, _ACTION_PHASES=mapping, _pure_record=lambda monitor: monitor))
    monitor = namespace['ActualModelMonitor']()
    monitor._primary_failure = None
    monitor._secondary_failures = []
    monitor._capability = object()
    monitor._cleanup_started = monitor._cleanup_finished = False
    monitor.actions_started = monitor.actions_returned = 0
    monitor.last_action = None

    def check(label):
        trace.append(('gate', label))
        if monitor._primary_failure is not None:
            raise monitor._primary_failure
        if gate_failure is not None and label.endswith(':after'):
            raise gate_failure
        return 1

    def phase(name, *, stage):
        trace.append(('phase', name, stage))
        if phase_failure is not None:
            raise phase_failure
        return dict(name=name, stage=stage)

    monitor.check, monitor.phase = check, phase
    monitor._native = types.SimpleNamespace(check=lambda label: trace.append(('full_native', label)))
    return monitor, trace


PAYLOAD = b'fake-E215-tensor-payload'
HASH_STAGES = ('detach', 'cpu', 'contiguous', 'numpy', 'bytes')


class FakeTensor:
    dtype = 'torch.float32'
    shape = (2, 3)

    def __init__(self, trace):
        self.trace = trace

    def _stage(self, name, result):
        self.trace.append(('tensor', name))
        return result

    def detach(self):
        return self._stage('detach', self)

    def cpu(self):
        return self._stage('cpu', self)

    def contiguous(self):
        return self._stage('contiguous', self)

    def numpy(self):
        return self._stage('numpy', self)

    def tobytes(self):
        return self._stage('bytes', PAYLOAD)


def metadata(mode, *, size=7, inode=20, attributes=0):
    return types.SimpleNamespace(st_mode=mode, st_size=size, st_ino=inode, st_dev=1,
        st_mtime_ns=30, st_ctime_ns=40, st_file_attributes=attributes)


class FakeFS:
    """Same explicit syscall seam for ordinary Path and direct os metadata."""
    def __init__(self, infos, walks, mutations=None):
        self.infos, self.walks = copy.deepcopy(infos), list(walks)
        self.mutations = dict(mutations or {})
        self.trace, self.counts = [], {}

    def read(self, kind, path, follow):
        key = str(Path(path))
        self.trace.append((kind, key, follow))
        ordinal = self.counts.get((kind, key, follow), 0) + 1
        self.counts[(kind, key, follow)] = ordinal
        value = self.mutations.get((kind, key, follow, ordinal), self.infos.get(key))
        if isinstance(value, BaseException):
            raise value
        if value is None:
            raise FileNotFoundError(key)
        return copy.deepcopy(value)

    def lstat(self, path):
        return self.read('lstat', path, False)

    def stat(self, path, *, follow_symlinks=True):
        return self.read('stat', path, follow_symlinks)

    def walk(self, directory, *, followlinks):
        require(followlinks is False, 'No symlink walk')
        self.trace.append(('walk', str(Path(directory)), False))
        yield from copy.deepcopy(self.walks)

    def run(self, operation):
        with mock.patch.object(Path, 'lstat', lambda path: self.lstat(path)), \
             mock.patch.object(Path, 'stat', lambda path: self.stat(path)), \
             mock.patch.object(os, 'lstat', self.lstat), \
             mock.patch.object(os, 'stat', self.stat), \
             mock.patch.object(os, 'walk', self.walk):
            return operation()


def export_definitions():
    baseline_tree = source_tree(EXPORT_OLD)
    baseline = execute([node for node in baseline_tree.body if isinstance(node,
        (ast.Assign, ast.FunctionDef, ast.ClassDef))], dict(os=os, stat=stat, Path=Path))
    candidate_tree = source_tree(EXPORT_NEW)
    candidate = execute([node for node in candidate_tree.body if isinstance(node,
        (ast.Assign, ast.FunctionDef, ast.ClassDef))], dict(os=os, stat=stat, Path=Path,
        original=types.SimpleNamespace(**baseline)))
    return baseline, candidate


class ObservedInitChecks(unittest.TestCase):
    def test_phase_request_duplicate_failures_and_nonblocking_cleanup(self):
        tree = source_tree(BOOT)
        declared = assignments(tree)
        names = literal(declared['PHASE_NAMES'], declared)
        plan_declared = assignments(source_tree(PHASE_PLAN))
        self.assertEqual(names, frozenset(literal(plan_declared['PHASE_NAMES'])))
        self.assertEqual((len(names), literal(declared['PHASE_EVENT_CAP'], declared),
                          literal(declared['PHASE_LINE_CAP_BYTES'])), (22, 44, 2048))
        replaced = literal(plan_declared['PHASE_REPLACEMENTS'])
        old_names = literal(assignments(source_tree(ACTORS[0][0]))['PHASE_NAMES'],
                            assignments(source_tree(ACTORS[0][0])))
        self.assertEqual(old_names - names, {old for old, new in replaced})
        self.assertEqual(names - old_names, {new for old, new in replaced})
        # The emitter remains the complete original bounded observation method.
        self.assertEqual(dump(function(klass(tree, 'NativeWorkerObservation'), 'phase')),
            dump(function(klass(migrated(source_tree(ACTORS[0][0])), 'NativeWorkerObservation'), 'phase')))
        record = dict(phase_index={}, phase_events=[], phase_failures=[], closed=True,
            failure=dict(stage='original STOP', message='sticky'),
            context=dict(worker=dict(pid=77, native_create_time_100ns=456),
                descriptor=dict(owner_nonce='f' * 32), job_name='original fake Job'),
            protocol=dict(sources=[{}]), source_manifest_sha256='a' * 64,
            support=types.SimpleNamespace(SEAL_RESERVE=1 << 20))
        trace = []
        clock_failure, write_failure = ValueError('fake phase clock failure'), OSError('fake write failure')

        def sample(label):
            trace.append(('sample', label))
            raise clock_failure

        def write(fd, raw):
            trace.append(('write', fd, len(raw)))
            raise write_failure

        namespace = execute([function(tree, 'validate_phase_request'), function(tree, 'phase_contract'),
            selected_class(tree, 'NativeWorkerObservation', ('phase',))], dict(require=require,
            PHASE_NAMES=names, PHASE_STAGES=('BEFORE', 'AFTER'), PHASE_EVENT_CAP=44,
            PHASE_LINE_CAP_BYTES=2048, CAPS=literal(declared['CAPS']), copy=copy, json=json,
            hashlib=hashlib, os=types.SimpleNamespace(getpid=lambda: 77, write=write),
            _record=lambda entry: record, _BOOT=dict(protocol_binding={'path': 'fake current protocol'}),
            export_bytes=lambda: 0))
        entry = namespace['NativeWorkerObservation']()
        entry.cleanup_sample = sample
        for name, stage in ((True, 'BEFORE'), ('model_forward', 'BEFORE'), ('model_cuda_postcheck', True),
                            ('framework_enable', 'BEFORE'), ('model_state_tensor_hash', 'after')):
            with self.assertRaises(ValueError):
                namespace['validate_phase_request'](name, stage)
        self.assertEqual(trace, [])
        first = entry.phase('backend_cleanup', stage='BEFORE')
        self.assertEqual(first['status'], 'FAILED_PHASE_WRITE')
        self.assertFalse(first['event']['clock_observed'])
        self.assertTrue(first['event']['entry_closed'])
        self.assertTrue(first['event']['entry_failure_present'])
        self.assertEqual(len(record['phase_failures']), 2)
        original_failure = copy.deepcopy(record['failure'])
        calls = list(trace)
        duplicate = entry.phase('backend_cleanup', stage='BEFORE')
        self.assertEqual(duplicate, first)
        self.assertIsNot(duplicate, first)
        self.assertEqual(trace, calls)
        entry.phase('query_close', stage='AFTER')
        self.assertEqual(record['failure'], original_failure)
        self.assertEqual(len(record['phase_events']), 2)
        self.assertEqual([item[0] for item in trace], ['sample', 'write', 'sample', 'write'])
        record['phase_events'] = [{}] * 44
        with self.assertRaises(ValueError):
            entry.phase('backend_cleanup', stage='AFTER')
        self.assertEqual(len(trace), 4)
        contract = namespace['phase_contract']()
        self.assertFalse(contract['actual_authority'])
        self.assertTrue(contract['observation_only'])
        self.assertEqual(contract['errors_behavior'], 'SAVE_FAILURE_WITHOUT_BLOCKING_CLEANUP')

    def test_monitor_cuda_loaded_terminal_order_partial_and_first_cause(self):
        monitor, trace = monitor_fixture()
        marker = object()
        self.assertIs(monitor.action('model_cuda_transfer',
            lambda: trace.append(('operation',)) or marker), marker)
        self.assertEqual(trace, [('gate', 'model_cuda_transfer:before'), ('admission', 'MODEL_INIT_ONLY'),
            ('phase', 'model_cuda_transfer', 'BEFORE'), ('operation',),
            ('phase', 'model_cuda_transfer', 'AFTER'), ('phase', 'model_cuda_postcheck', 'BEFORE'),
            ('gate', 'model_cuda_transfer:after'), ('phase', 'model_cuda_postcheck', 'AFTER')])
        self.assertEqual((monitor.actions_started, monitor.actions_returned), (1, 1))
        for label in ('model_state_dict_snapshot', 'model_state_tensor_hash'):
            for scope in ('loaded_model', 'terminal_model'):
                candidate, events = monitor_fixture()
                result = candidate.action(label, lambda: events.append(('operation',)) or marker,
                                          phase_scope=scope)
                self.assertIs(result, marker)
                expected = [('gate', label + ':before')]
                if scope == 'loaded_model':
                    expected.append(('phase', label, 'BEFORE'))
                expected.append(('operation',))
                if scope == 'loaded_model':
                    expected.append(('phase', label, 'AFTER'))
                expected.append(('gate', label + ':after'))
                self.assertEqual(events, expected)
                self.assertEqual(candidate.actions_returned, 1)
            for invalid in (None, True, 'loaded', {}, 'terminal_model '):
                candidate, events = monitor_fixture()
                with self.assertRaises(ValueError):
                    candidate.action(label, lambda: events.append(('operation',)), phase_scope=invalid)
                self.assertEqual(events, [])
        candidate, events = monitor_fixture()
        with self.assertRaises(ValueError):
            candidate.action('numpy_import', lambda: events.append(('operation',)), phase_scope='loaded_model')
        self.assertEqual(events, [])
        operation_failure = OSError('original action operation failure')
        candidate, events = monitor_fixture()
        def failing_operation():
            events.append(('operation failed',))
            raise operation_failure
        with self.assertRaises(OSError) as caught:
            candidate.action('model_state_tensor_hash', failing_operation, phase_scope='loaded_model')
        self.assertIs(caught.exception, operation_failure)
        self.assertEqual(candidate.actions_returned, 0)
        self.assertEqual(events, [('gate', 'model_state_tensor_hash:before'),
            ('phase', 'model_state_tensor_hash', 'BEFORE'), ('operation failed',)])
        self.assertIs(candidate._primary_failure, operation_failure)
        failure = ValueError('original postcheck failure')
        for label, kwargs, phases in (
                ('model_cuda_transfer', {}, [('model_cuda_transfer', 'BEFORE'),
                    ('model_cuda_transfer', 'AFTER'), ('model_cuda_postcheck', 'BEFORE')]),
                ('model_state_dict_snapshot', {'phase_scope': 'loaded_model'},
                    [('model_state_dict_snapshot', 'BEFORE'), ('model_state_dict_snapshot', 'AFTER')]),
                ('model_state_tensor_hash', {'phase_scope': 'terminal_model'}, [])):
            candidate, events = monitor_fixture(gate_failure=failure)
            with self.assertRaises(ValueError) as caught:
                candidate.action(label, lambda: events.append(('operation returned',)) or marker, **kwargs)
            self.assertIs(caught.exception, failure)
            self.assertEqual(candidate.actions_returned, 1)
            self.assertEqual([event[1:] for event in events if event[0] == 'phase'], phases)
            self.assertIs(candidate._primary_failure, failure)
            secondary = OSError('cleanup recording secondary')
            candidate.failure_facts(secondary)
            candidate.failure_facts(secondary)
            self.assertIs(candidate._primary_failure, failure)
            self.assertEqual(candidate._secondary_failures, [secondary])
            before = list(events)
            with self.assertRaises(ValueError) as sticky:
                candidate.action('numpy_import', lambda: events.append(('forbidden operation',)))
            self.assertIs(sticky.exception, failure)
            self.assertEqual(events, before + [('gate', 'numpy_import:before')])
        # Callback policy remains exactly one complete native gate, unchanged.
        old = klass(migrated(source_tree(ACTORS[4][0])), 'ActualModelMonitor')
        current = klass(source_tree(MONITOR), 'ActualModelMonitor')
        self.assertEqual(dump(function(current, 'tensor_hash_check')), dump(function(old, 'tensor_hash_check')))
        self.assertEqual(contains(function(current, 'tensor_hash_check'), 'self._native.check(label)'), 1)

    def test_backend_explicit_scopes_two_hashes_original_operations_and_partial(self):
        tree, old_tree = source_tree(BACKEND), migrated(source_tree(ACTORS[7][0]))
        current, old = klass(tree, 'SourceBoundModelInitBackend'), klass(old_tree, 'SourceBoundModelInitBackend')
        encoder = function(current, 'initialize_encoder_state')
        expected = copy.deepcopy(function(old, 'initialize_encoder_state'))
        calls = [node for node in ast.walk(expected) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'state_hash']
        self.assertEqual(len(calls), 1)
        calls[0].keywords = [ast.keyword(arg='observation_scope', value=ast.Constant('loaded_model'))]
        self.assertEqual(dump(encoder), dump(expected))
        state_hash = function(current, 'state_hash')
        self.assertEqual([arg.arg for arg in state_hash.args.kwonlyargs], ['observation_scope'])
        self.assertEqual(state_hash.args.kw_defaults, [None])
        self.assertEqual(contains(state_hash, "self.monitor.check('state_hash_before')"), 1)
        self.assertEqual(contains(state_hash, "self.monitor.check('state_hash_after')"), 1)
        self.assertEqual(contains(state_hash, "self.monitor.tensor_hash_check('model_tensor_hash_entry')"), 1)
        # Reconstruct the complete previous method with only the declared
        # observation argument validation and two observation keywords.
        expected_hash = copy.deepcopy(function(old, 'state_hash'))
        expected_hash.args.kwonlyargs = [ast.arg(arg='observation_scope')]
        expected_hash.args.kw_defaults = [None]
        expected_hash.body[:0] = ast.parse("""
require(type(observation_scope) is str and observation_scope in ('loaded_model', 'terminal_model'),
        'Explicit exact model hash observation scope')
""").body
        for call in ast.walk(expected_hash):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'action':
                call.keywords = [ast.keyword(arg='phase_scope', value=ast.Name(id='observation_scope', ctx=ast.Load()))]
        self.assertEqual(dump(state_hash), dump(expected_hash))
        hash_action = [node for node in ast.walk(state_hash) if isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Attribute) and node.func.attr == 'action']
        self.assertEqual([node.args[0].value for node in hash_action],
                         ['model_state_dict_snapshot', 'model_state_tensor_hash'])
        for call in hash_action:
            self.assertEqual([(item.arg, dump(item.value)) for item in call.keywords],
                             [('phase_scope', dump(ast.Name(id='observation_scope', ctx=ast.Load())))])
        self.assertEqual(contains(function(tree, '_initialization_facts'),
                                  "core.state_hash(observation_scope='terminal_model')"), 1)
        expected_terminal = copy.deepcopy(function(old_tree, '_initialization_facts'))
        self.assertIsInstance(expected_terminal.body[0], ast.Assign)
        expected_terminal.body[0].value.keywords = [ast.keyword(arg='observation_scope',
                                                              value=ast.Constant('terminal_model'))]
        expected_terminal.body.insert(1, ast.parse("monitor.phase('model_terminal_state_hash', stage='AFTER')").body[0])
        expected_terminal.body.insert(0, ast.parse("monitor.phase('model_terminal_state_hash', stage='BEFORE')").body[0])
        self.assertEqual(dump(function(tree, '_initialization_facts')), dump(expected_terminal))
        self.assertEqual(dump(function(current, 'initialize')), dump(function(old, 'initialize')))
        hash_fn = execute([function(source_tree(FROZEN_HASH), 'nested_tensor_hash')],
                          dict(hashlib=hashlib))['nested_tensor_hash']
        operations = []
        state = {'weights': FakeTensor(operations)}
        digest = hashlib.sha256(b'dict' + repr(('str', 'weights')).encode()
                    + str(('torch.float32', (2, 3))).encode() + PAYLOAD).hexdigest()
        ns = execute([selected_class(tree, 'SourceBoundModelInitBackend',
            ('initialize_encoder_state', 'state_hash'), renamed='FakeCore'), function(tree, '_initialization_facts')],
            dict(require=require, frozen=types.SimpleNamespace(nested_tensor_hash=hash_fn, ENCODER=digest)))
        monitor, trace = monitor_fixture()
        class Model:
            training = False
            def load_state_dict(self, value, *, strict):
                require(value is state and strict is True, 'Original state and strict load')
                operations.append(('load_state_dict', strict))
            def requires_grad_(self, value):
                operations.append(('requires_grad', value))
            def eval(self):
                operations.append(('eval',))
            def to(self, value):
                operations.append(('to', value))
            def state_dict(self):
                operations.append(('state_dict',))
                return state
            def parameters(self):
                return [types.SimpleNamespace(requires_grad=False, grad=None, numel=lambda: 6,
                    dtype='torch.float32', device='cuda:0')]
            def modules(self):
                return [self]
        core = ns['FakeCore']()
        core.model, core.monitor = Model(), monitor
        core.torch, core.device = types.SimpleNamespace(Tensor=FakeTensor, is_grad_enabled=lambda: False), object()
        core.initialize_encoder_state({'encoder': state})
        self.assertEqual([item for item in operations if item[0] != 'tensor'],
            [('load_state_dict', True), ('requires_grad', False), ('eval',), ('to', core.device), ('state_dict',)])
        self.assertEqual([item[1] for item in operations if item[0] == 'tensor'], list(HASH_STAGES) * 2)
        self.assertEqual([item[1:] for item in trace if item[0] == 'phase'],
            [('checkpoint_encoder_hash', 'BEFORE'), ('checkpoint_encoder_hash', 'AFTER'),
             ('model_state_load', 'BEFORE'), ('model_state_load', 'AFTER'),
             ('model_cuda_transfer', 'BEFORE'), ('model_cuda_transfer', 'AFTER'),
             ('model_cuda_postcheck', 'BEFORE'), ('model_cuda_postcheck', 'AFTER'),
             ('model_state_dict_snapshot', 'BEFORE'), ('model_state_dict_snapshot', 'AFTER'),
             ('model_state_tensor_hash', 'BEFORE'), ('model_state_tensor_hash', 'AFTER')])
        callback_counts = [item for item in trace if item[0] == 'full_native']
        self.assertEqual(callback_counts, [('full_native', 'checkpoint_tensor_hash_entry')] * 18
                         + [('full_native', 'model_tensor_hash_entry')] * 18)
        for key in ('mel', 'hubert', 'speaker'):
            setattr(core, key, types.SimpleNamespace(shape=(4, 34), dtype='torch.float32', device='cuda:0'))
        core.diffusion = types.SimpleNamespace(solver='rk4', sample_steps=50, transition_blend=0,
            rotation_speed_limit_deg=0, rotation_smoothing_strength=0)
        core.assert_readonly = lambda: None
        core.hook = object()
        monitor.hook_model, monitor.hook_handle = core.model, core.hook
        before = len(trace)
        facts = ns['_initialization_facts'](core, monitor)
        terminal = trace[before:]
        self.assertEqual([item[1:] for item in terminal if item[0] == 'phase'],
                         [('model_terminal_state_hash', 'BEFORE'), ('model_terminal_state_hash', 'AFTER')])
        self.assertEqual([item for item in terminal if item[0] == 'full_native'],
                         [('full_native', 'model_tensor_hash_entry')] * 18)
        self.assertEqual(facts['encoder_state_hash_observed'], digest)
        self.assertEqual(operations.count(('state_dict',)), 2)
        # BEFORE remains when a second full hash fails; no first-pair re-emission.
        failure = ValueError('second hash fake original gate')
        def failing(*, observation_scope):
            require(observation_scope == 'terminal_model', 'Explicit terminal scope')
            raise failure
        core.state_hash = failing
        before = len(trace)
        with self.assertRaises(ValueError) as caught:
            ns['_initialization_facts'](core, monitor)
        self.assertIs(caught.exception, failure)
        self.assertEqual(trace[before:], [('phase', 'model_terminal_state_hash', 'BEFORE')])
        for scope in (None, True, {}, 'loaded', 'terminal_model '):
            fake_core = ns['FakeCore']()
            fake_core.monitor = monitor
            before = len(trace)
            with self.assertRaises(ValueError):
                fake_core.state_hash(observation_scope=scope)
            self.assertEqual(len(trace), before)

    def test_nine_canonical_registry_and_prior_authority_refusals(self):
        self.assertEqual(len(ACTORS), 9)
        new_actor_names = {new for old, new in ACTORS}
        old_actor_names = {old for old, new in ACTORS}
        for old, new in ACTORS:
            dependencies = imported_assets(source_tree(new))
            self.assertTrue(dependencies.isdisjoint(old_actor_names), new)
        for old, new in (ACTORS[3], ACTORS[5], ACTORS[6]):
            self.assertEqual(dump(source_tree(new)), dump(migrated(source_tree(old))), new)
        tree = source_tree(ADMISSION)
        namespace = execute([function(tree, 'require'), klass(tree, 'ModelInitCapability'),
            function(tree, '_record'), function(tree, 'require_model_init_capability')],
            dict(_KEY=object(), _CAPABILITIES=weakref.WeakKeyDictionary(),
                 SCHEMA=literal(assignments(tree)['SCHEMA'])))
        current_type = namespace['ModelInitCapability']
        old_tree = source_tree(ACTORS[3][0])
        old_ns = execute([function(old_tree, 'require'), klass(old_tree, 'ModelInitCapability')],
            dict(_KEY=object(), SCHEMA=literal(assignments(old_tree)['SCHEMA'])))
        old_type = old_ns['ModelInitCapability']
        class Subtype(current_type):
            pass
        candidates = (None, True, {}, object(), object.__new__(old_type),
                      object.__new__(current_type), object.__new__(Subtype))
        for token in candidates:
            with self.assertRaises(ValueError):
                namespace['require_model_init_capability'](token, stage='MODEL_INIT_ONLY')
        self.assertEqual(len(namespace['_CAPABILITIES']), 0)
        with self.assertRaises(ValueError):
            current_type()
        monitor_tree = source_tree(MONITOR)
        monitor_ns = execute([function(monitor_tree, 'require'), function(monitor_tree, '_pure_record'),
            selected_class(monitor_tree, 'ActualModelMonitor', ('phase',))], dict(_MONITORS={}))
        forged = monitor_ns['ActualModelMonitor']()
        forged._native = types.SimpleNamespace(phase=lambda *args, **kwargs:
            self.fail('Unregistered fake monitor reached phase'))
        with self.assertRaises(ValueError):
            forged.phase('backend_cleanup', stage='AFTER')
        self.assertEqual(monitor_ns['_MONITORS'], {})
        self.assertEqual(literal(assignments(source_tree(BOOT))['SOURCE']), BOOT)
        self.assertEqual(literal(assignments(source_tree(BOOT))['PARENT']), PARENT)
        self.assertEqual(literal(assignments(source_tree(BOOT))['WORKER']), WORKER)
        mandatory = literal(assignments(source_tree(BOOT))['MINIMUM_SOURCES'], assignments(source_tree(BOOT)))
        self.assertTrue(new_actor_names <= mandatory)
        self.assertTrue(old_actor_names.isdisjoint(mandatory))
        self.assertIn(EXPORT_OLD, mandatory)
        self.assertIn(EXPORT_NEW, mandatory)
        self.assertIn('assets/development_sampling_identity_plan_v1.py', mandatory)
        self.assertNotIn('assets/development_sampling_identity_plan_v2.py', mandatory)

    def test_export_v2_actor_wiring_fresh_reads_failure_and_pending_rule(self):
        for relative in (BOOT, DRIVER):
            dependencies = imported_assets(source_tree(relative))
            self.assertIn(EXPORT_NEW, dependencies, relative)
            self.assertNotIn(EXPORT_OLD, dependencies, relative)
        self.assertEqual(contains(function(source_tree(PARENT), 'run'), 'boot.export_bytes()'), 1)
        self.assertIn('export_observation_policy', {node.arg for node in ast.walk(function(source_tree(PARENT), 'run'))
                                                  if isinstance(node, ast.keyword)})
        self.assertIn(EXPORT_NEW, literal(assignments(source_tree(BOOT))['MINIMUM_SOURCES'],
                                         assignments(source_tree(BOOT))))
        boot_declared = assignments(source_tree(BOOT))
        policy = literal(boot_declared['EXPORT_OBSERVATION_POLICY'], boot_declared)
        self.assertEqual(policy['helper'], EXPORT_NEW)
        self.assertEqual(policy['directory_cache_scope'], 'ONE_CALL_FIRST_USE_ONLY')
        self.assertFalse(policy['persistent_cache'])
        self.assertEqual(policy['file_observations'], ['lstat', 'stat_follow_symlinks_false', 'final_stat'])
        self.assertFalse(policy['atomic_snapshot'])
        self.assertFalse(policy['repeated_directory_observation_equivalent'])
        self.assertEqual(contains(function(source_tree(DRIVER), 'check_sources'),
            "protocol['export_observation_policy']==boot.EXPORT_OBSERVATION_POLICY"), 1)
        baseline, candidate = export_definitions()
        root = Path('C:/E215-fake-export').absolute()
        one, two = root / 'one.json', root / 'two.json'
        infos = {str(item): metadata(stat.S_IFDIR | 0o700) for item in (root, *root.parents)}
        infos[str(one)], infos[str(two)] = metadata(stat.S_IFREG | 0o600, size=7), metadata(stat.S_IFREG | 0o600, size=11)
        walks = [(str(root), [], ['one.json', 'two.json'])]
        original_fs, current_fs = FakeFS(infos, walks), FakeFS(infos, walks)
        self.assertEqual(original_fs.run(lambda: baseline['export_bytes'](root)), 18)
        self.assertEqual(current_fs.run(lambda: candidate['export_bytes'](root)), 18)
        self.assertEqual(current_fs.trace, original_fs.trace)
        for path in (one, two):
            self.assertEqual([item for item in current_fs.trace if item[1] == str(path)],
                [('lstat', str(path), False), ('stat', str(path), False), ('stat', str(path), True)])
        first_trace = list(current_fs.trace)
        self.assertEqual(current_fs.run(lambda: candidate['export_bytes'](root)), 18)
        self.assertEqual(current_fs.trace, first_trace + first_trace)
        self.assertEqual(sum(item[:2] == ('lstat', str(root)) for item in first_trace), 1)
        # Fresh final metadata controls size; no cache may hide later changes.
        current_fs.infos[str(one)].st_size = 101
        self.assertEqual(current_fs.run(lambda: candidate['export_bytes'](root)), 112)
        failure = PermissionError('original metadata failure')
        for helper in (baseline['export_bytes'], candidate['export_bytes']):
            fs = FakeFS(infos, walks, {('stat', str(one), False, 1): failure})
            with self.assertRaises(PermissionError) as caught:
                fs.run(lambda: helper(root))
            self.assertIs(caught.exception, failure)
            self.assertNotIn(('stat', str(one), True), fs.trace)
        pending = root / 'write.pending.json'
        pending_infos = dict(infos)
        pending_infos[str(pending)] = metadata(stat.S_IFREG | 0o600, size=40)
        for helper in (baseline['export_bytes'], candidate['export_bytes']):
            fs = FakeFS(pending_infos, [(str(root), [], [pending.name, two.name])],
                        {('stat', str(pending), True, 1): FileNotFoundError('pending final disappears')})
            self.assertEqual(fs.run(lambda: helper(root)), 11)
            missing = FakeFS(infos, walks, {('stat', str(one), True, 1): FileNotFoundError('ordinary name disappears')})
            with self.assertRaises(Exception):
                missing.run(lambda: helper(root))
        desc = candidate['describe']()
        self.assertFalse(desc['persistent_cache'])
        self.assertFalse(desc['actual_authority'])
        self.assertEqual(desc['model_calls'], 0)

    def test_original_stop_job_caps_deadlines_and_cleanup_remain_exact(self):
        old_boot, current_boot = migrated(source_tree(ACTORS[0][0])), source_tree(BOOT)
        for name in ('CAPS', 'DIAGNOSTIC_CAPS', 'OUTER_WATCHDOG', 'MODEL_INIT', 'DEBUG_LAUNCH_POLICY',
                     'CONTEXT_SCHEMA', 'READY_SCHEMA', 'STOP_SCHEMA', 'PROCESS_PARENT_QUERY_RECEIPT_CAP'):
            self.assertEqual(dump(assignments(current_boot)[name]), dump(assignments(old_boot)[name]), name)
        self.assertEqual(literal(assignments(current_boot)['DIAGNOSTIC_CAPS']),
                         dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0))
        self.assertEqual(literal(assignments(current_boot)['OUTER_WATCHDOG']),
            dict(wall_seconds=270, host_rss_bytes=4 << 30, poll_seconds=.01, cleanup_seconds=2))
        for name in ('_record', '_identity_checks', '_process_observation', '_sample', '_stop', '_check',
                     'observe_active', 'validate_context', 'read_source', 'close_current_worker',
                     'require_current_worker', 'phase_current_worker'):
            self.assertEqual(dump(function(current_boot, name)), dump(function(old_boot, name)), name)
        old_native, current_native = klass(old_boot, 'NativeWorkerObservation'), klass(current_boot, 'NativeWorkerObservation')
        for name in ('check', 'cleanup_sample', 'sample', 'host_rss', 'stop_requested', 'recheck_inputs', 'receipt'):
            self.assertEqual(dump(function(current_native, name)), dump(function(old_native, name)), name)
        old_parent, current_parent = migrated(source_tree(ACTORS[1][0])), source_tree(PARENT)
        for name in ('_cleanup_original', '_validate_debug_completion'):
            self.assertEqual(dump(function(current_parent, name)), dump(function(old_parent, name)), name)
        old_monitor, current_monitor = klass(migrated(source_tree(ACTORS[4][0])), 'ActualModelMonitor'), klass(source_tree(MONITOR), 'ActualModelMonitor')
        for name in ('check', 'remaining_seconds', 'before_forward', 'bind_registered_model_hook',
                     'begin_cleanup', 'detach_removed_hook', 'finish_cleanup'):
            self.assertEqual(dump(function(current_monitor, name)), dump(function(old_monitor, name)), name)
        old_backend, current_backend = migrated(source_tree(ACTORS[7][0])), source_tree(BACKEND)
        self.assertEqual(dump(klass(current_backend, 'ModelInitHandle')), dump(klass(old_backend, 'ModelInitHandle')))
        self.assertEqual(dump(function(current_backend, 'build_model_init_backend')),
                         dump(function(old_backend, 'build_model_init_backend')))
        worker_old, worker_new = function(migrated(source_tree(ACTORS[2][0])), 'run'), function(source_tree(WORKER), 'run')
        # Removal is restricted to the four used old timing emissions. Their
        # work, model authority, raw recheck, original cleanup and finally stay.
        removed = {'framework_enable', 'terminal_raw_recheck'}
        class RemoveOldObservations(ast.NodeTransformer):
            def visit_Expr(self, node):
                call = node.value
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) \
                        and call.func.attr == 'phase' and call.args and isinstance(call.args[0], ast.Constant) \
                        and call.args[0].value in removed:
                    return None
                return self.generic_visit(node)
        expected = RemoveOldObservations().visit(worker_old)
        self.assertEqual(dump(worker_new), dump(expected))
        self.assertEqual(contains(worker_new, 'boot.enable_frameworks(entry)'), 1)
        self.assertEqual(contains(worker_new, 'entry.recheck_inputs()'), 1)

    def test_default_import_describe_and_false_authority_have_no_automatic_native(self):
        driver = source_tree(DRIVER)
        # No actor or framework is imported at module scope. Control definitions
        # are metadata; only explicit --run can enter the separate native path.
        for node in driver.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.assertTrue(imported_assets(ast.Module(body=[node], type_ignores=[])).isdisjoint(
                    {new for old, new in ACTORS}))
                names = [item.name for item in node.names]
                self.assertTrue(set(names).isdisjoint({'torch', 'numpy', 'psutil', 'ctypes'}))
        for relative in (BOOT, PARENT, WORKER, ADMISSION, MONITOR, TARGET, LOADER, BACKEND, DRIVER):
            tree = source_tree(relative)
            desc = function(tree, 'describe') if any(isinstance(node, ast.FunctionDef) and node.name == 'describe'
                                                    for node in tree.body) else None
            if desc is None:
                continue
            dangerous = {'run', 'load', 'bootstrap', 'check_sources', 'check_history', 'prepare', 'controls',
                         'capture_snapshot', 'register_current_worker', 'build_model_init_backend', 'select_device',
                         'open', 'lstat', 'stat', 'Popen', 'native', 'current_worker_receipt', 'export_bytes'}
            self.assertFalse(any(isinstance(node, ast.Call) and
                ((isinstance(node.func, ast.Name) and node.func.id in dangerous) or
                 (isinstance(node.func, ast.Attribute) and node.func.attr in dangerous))
                for node in ast.walk(desc)), relative)
        main = function(driver, 'main')
        self.assertIn('--describe', {node.value for node in ast.walk(main) if isinstance(node, ast.Constant)
                                    and type(node.value) is str})
        self.assertEqual(contains(main, 'run()'), 0)
        describe_if = [node for node in ast.walk(main) if isinstance(node, ast.If)
                       and any(isinstance(child, ast.Constant) and child.value == '--describe'
                               for child in ast.walk(node.test))]
        self.assertEqual(len(describe_if), 1)
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                             and node.func.id == 'run' for node in ast.walk(describe_if[0])))
        captured, attempts = [], []
        def forbidden():
            attempts.append(True)
            raise AssertionError('Default metadata path entered an explicit action')
        fake_sys = types.SimpleNamespace(argv=['fake-driver'])
        namespace = execute([main], dict(sys=fake_sys, json=json, print=captured.append,
            prepare=forbidden, controls=forbidden, run=forbidden, archive=forbidden))
        for argv in ([], ['--describe']):
            fake_sys.argv = ['fake-driver'] + argv
            self.assertEqual(namespace['main'](), 0)
        for message in captured:
            value = json.loads(message)
            self.assertEqual(value['actual_gpu_launches'], 0)
            self.assertEqual(value['model_calls'], 0)
            self.assertEqual(value['process_launches'], 0)
            self.assertFalse(value['execution_ready'])
        self.assertEqual(attempts, [])

    def test_driver_fresh_protocol_current_closure_single_attempt_and_only_eight_controls(self):
        # This is source-only. Original E212 42 saved controls and native output
        # remain provenance; these eight names are the sole fresh execution set.
        tree, declared = source_tree(DRIVER), assignments(source_tree(DRIVER))
        self.assertEqual(literal(declared['CONTROL_TESTS']), 50)
        self.assertEqual(literal(declared['TEST_MODULES']),
                         ['tests.regression.development_sampling_observed_init_v1_checks'])
        new = literal(declared['NEW'])
        self.assertIn(THIS_CONTROL, new)
        self.assertNotIn('tests/regression/development_sampling_tensor_hash_guard_v1_checks.py', new)
        mandatory_declared = assignments(source_tree(BOOT))
        mandatory = literal(mandatory_declared['MINIMUM_SOURCES'], mandatory_declared)
        closure = recursive_sources(set(new) | mandatory)
        self.assertLessEqual(len(closure), 128)
        self.assertTrue({current for old, current in ACTORS} <= set(closure))
        self.assertTrue({old for old, current in ACTORS}.isdisjoint(closure))
        self.assertIn(EXPORT_NEW, closure)
        self.assertIn(EXPORT_OLD, closure)  # transitive v2 validators remain raw-bound
        self.assertIn(PHASE_PLAN, closure)  # pure plan validation is an explicit preparation dependency
        self.assertNotIn('assets/development_sampling_identity_plan_v2.py', closure)
        fresh = function(tree, 'fresh_case_names')
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {'import_module', 'run', 'loadTestsFromName'} for node in ast.walk(fresh)))
        controls = function(tree, 'controls')
        # The saved evidence verifier may read its provenance chain. It has no
        # loader/run/native call; the sole new subprocess suite uses TEST_MODULES.
        self.assertEqual(contains(controls, "check_retained_controls(protocol['retained_control_evidence'])"), 1)
        retained = function(tree, 'check_retained_controls')
        self.assertFalse(any(isinstance(node, ast.Call) and
            ((isinstance(node.func, ast.Name) and node.func.id in {'run', 'controls', 'prepare'}) or
             (isinstance(node.func, ast.Attribute) and node.func.attr in {'loadTestsFromNames', 'Popen', 'run', 'import_module'}))
            for node in ast.walk(retained)))
        run = function(tree, 'run')
        self.assertEqual(contains(run, "env.update(protocol['closed_shell_environment'])"), 1)
        constants = {node.value for node in ast.walk(run) if isinstance(node, ast.Constant)
                     and type(node.value) is str}
        self.assertIn('native_parent_attempt_consumed_v1.json', constants)
        self.assertIn('controls_consumed_v1.json', {node.value for node in ast.walk(controls)
            if isinstance(node, ast.Constant) and type(node.value) is str})
        launches = [node for node in ast.walk(run) if isinstance(node, ast.Call)
                    and dump(node.func) == dump(expression('subprocess.Popen'))]
        self.assertEqual(len(launches), 1)
        self.assertEqual(dump(launches[0].args[0]), dump(ast.Name(id='command', ctx=ast.Load())))
        launch_parents = [node for node in ast.walk(run) if isinstance(node, (ast.For, ast.While))
                          and any(child is launches[0] for child in ast.walk(node))]
        self.assertEqual(launch_parents, [])
        fake_boot = types.SimpleNamespace(MINIMUM_SOURCES=mandatory)
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            require(name == 'assets' and fromlist == ('development_sampling_native_model_init_bootstrap_v10',)
                    and level == 0, 'Only declared fake source-registry import')
            return types.SimpleNamespace(development_sampling_native_model_init_bootstrap_v10=fake_boot)
        fake_builtins = dict(vars(builtins)); fake_builtins['__import__'] = fake_import
        source_ns = execute([function(tree, 'source_names')], dict(ROOT=ROOT, NEW=new, ast=ast,
            __builtins__=fake_builtins, helpers=lambda: (None, types.SimpleNamespace(require=require))))
        self.assertEqual(source_ns['source_names'](), closure)
        source_validator = execute([function(source_tree(BOOT), 'validate_source_rows')],
            dict(require=require, Path=Path, MINIMUM_SOURCES=mandatory))['validate_source_rows']
        rows = []
        for index, relative in enumerate(closure):
            raw = (ROOT / relative).read_bytes()
            rows.append(dict(binding=dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                identity=dict(device=1, inode=index + 1, size=len(raw), mtime_ns=1, ctime_ns=1)))
        self.assertIs(source_validator(rows), rows)
        with self.assertRaises(ValueError):
            source_validator(rows[::-1])
        self.assertEqual(sum(row['binding']['bytes'] for row in rows) <= 16 << 20, True)
        load = function(source_tree(BOOT), 'load')
        for key, count in (('control_tests', 50), ('fresh_control_tests', 8), ('retained_control_tests', 42)):
            self.assertEqual(contains(load, "protocol[%r] == %d" % (key, count)), 1)
        # Exercise the actual run prefix with a fake current protocol. All
        # refusals stop before an attempt publication, and a passing prefix
        # reaches exactly one original exclusive marker, then our fake stop.
        current_binding = dict(path=NAMESPACE + '/protocol_v1.json', bytes=101, sha256='a' * 64)
        def fake_binding(path):
            if Path(path).name == 'protocol_v1.json':
                return current_binding
            return dict(path=NAMESPACE + '/' + Path(path).name, bytes=1, sha256='b' * 64)
        protocol = dict(native_execution_authorized=True, execution_scope='MODEL_INIT_ZERO_FORWARD',
                        sources=[{'fake current source': True}], closed_shell_environment={},
                        retained_control_evidence={'saved case_count': 42})
        peer = dict(status='PASS', blocking_findings=[], sources=protocol['sources'], protocol_binding=current_binding)
        marker = dict(attempt=1, automatic_retries=0, protocol_binding=current_binding)
        control = dict(status='PASS', tests=50, fresh_tests=8, retained_tests=42,
            failures=0, errors=0, skipped=0, original_suite_status='FAIL',
            retained_control_evidence=protocol['retained_control_evidence'], protocol_binding=current_binding,
            sources=protocol['sources'], control_marker_binding=fake_binding('controls_consumed_v1.json'),
            fresh_stdout_binding=fake_binding('controls_stdout_v1.txt'),
            fresh_stderr_binding=fake_binding('controls_stderr_v1.txt'))
        calls = []
        stop = RuntimeError('fake stops after exclusive current attempt marker')
        def prefix_import(name, globals=None, locals=None, fromlist=(), level=0):
            calls.append(('import', name, tuple(fromlist)))
            require(name == 'assets' and fromlist == ('development_sampling_export_size_v2',)
                    and level == 0, 'Fake prefix cannot import a native actor or runtime')
            return types.SimpleNamespace(development_sampling_export_size_v2=object())
        def prefix_publish(name, value):
            calls.append(('publish', name, copy.deepcopy(value)))
            raise stop
        prefix_builtins = dict(vars(builtins)); prefix_builtins['__import__'] = prefix_import
        prefix_ns = execute([run], dict(helpers=lambda: (None, types.SimpleNamespace(require=require)),
            check_sources=lambda: protocol, check_history=lambda: calls.append(('history',)) or {},
            binding=fake_binding, OUT=ROOT / NAMESPACE, CONTROL_TESTS=50,
            load=lambda name: {'source_peer_review_v1.json': peer, 'control_receipt_v1.json': control,
                               'controls_consumed_v1.json': marker}[name],
            publish=prefix_publish, __builtins__=prefix_builtins))
        for field, replacement in (('native_execution_authorized', False), ('execution_scope', 'CPU_ONLY')):
            original = protocol[field]; protocol[field] = replacement
            calls.clear()
            with self.assertRaises(ValueError):
                prefix_ns['run']()
            self.assertEqual(calls, [])
            protocol[field] = original
        for container, field, replacement in ((peer, 'status', 'FAIL'),
                (peer, 'protocol_binding', {'old E212 binding': True}), (marker, 'attempt', 2),
                (control, 'fresh_tests', 6), (control, 'retained_tests', 36), (control, 'tests', 42)):
            original = container[field]; container[field] = replacement
            calls.clear()
            with self.assertRaises(ValueError):
                prefix_ns['run']()
            self.assertEqual(calls, [('import', 'assets', ('development_sampling_export_size_v2',))])
            container[field] = original
        calls.clear()
        with self.assertRaises(RuntimeError) as caught:
            prefix_ns['run']()
        self.assertIs(caught.exception, stop)
        self.assertEqual(calls, [('import', 'assets', ('development_sampling_export_size_v2',)),
            ('history',), ('publish', 'native_parent_attempt_consumed_v1.json', dict(attempt=1, automatic_retries=0))])
        schema = literal(assignments(source_tree(BOOT))['SCHEMA'])
        self.assertEqual(schema, 'e215_native_model_init_protocol_v1')
        self.assertNotEqual(schema, literal(assignments(source_tree(ACTORS[0][0]))['SCHEMA']))
        current_cases = [node.name for node in klass(source_tree(THIS_CONTROL), 'ObservedInitChecks').body
                         if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
        self.assertEqual(len(current_cases), 8)
        self.assertEqual(len(set(current_cases)), 8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
