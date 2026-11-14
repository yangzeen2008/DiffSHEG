"""Three E204 CPU controls for canonical chain migration, without authority.

Source checks read Python only. The type check uses unregistered old/new tokens
and cannot issue, consume or register an actual native/model capability. No
framework, model, checkpoint, scientific array, native entry or GPU is executed.
The retained E200/E201 controls and failed attempts are not rerun here.
"""
import ast
import builtins
import contextlib
import hashlib
import importlib
import os
from pathlib import Path
import time
import unittest
from unittest import mock


ROOT = Path(__file__).absolute().parents[2]
RENAMES = (
    ('development_sampling_native_model_init_bootstrap_v3', 'development_sampling_native_model_init_bootstrap_v4'),
    ('development_sampling_model_init_admission_v3', 'development_sampling_model_init_admission_v4'),
    ('development_sampling_actual_model_monitor_v3', 'development_sampling_actual_model_monitor_v4'),
    ('development_sampling_native_gpu_target_v3', 'development_sampling_native_gpu_target_v4'),
    ('development_sampling_inference_source_loader_v4', 'development_sampling_inference_source_loader_v5'),
    ('development_sampling_source_bound_model_init_backend_v3', 'development_sampling_source_bound_model_init_backend_v4'),
)
PAIRS = (
    (RENAMES[1], 'd9eb6f4554b3ca8cdfc6efc7fb26ad0329f507b03bfd64e657127fd869001d03'),
    (RENAMES[2], 'adb1e0ec2e3515b029898eff2c7b274187fb3dfb963990e4f5fbb951c6a72393'),
    (RENAMES[3], '3b43528951f41f2ace9d39cb85d1a1fc24d6e126c75d549e9b5160824b591017'),
    (RENAMES[4], '80e6778c56092cbb9dd05c993d42891306ee4c5d4e42815d58267c244ea39c81'),
    (RENAMES[5], 'b91400f5f87f328f84e88299354a1117289d9b73522534ddba55f9621baa8eb4'),
)
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v4.py'
ADMISSION = 'assets/development_sampling_model_init_admission_v4.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v4.py'
LOADER = 'assets/development_sampling_inference_source_loader_v5.py'
COLD = 'assets/probe_development_sampling_source_cost_v7.py'
OWNED = 'assets/development_sampling_full_backend_v2.py'
MODEL_SOURCES = (
    'models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py',
)


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def klass(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def statement(source):
    nodes = ast.parse(source).body
    if len(nodes) != 1:
        raise ValueError('One exact statement required')
    return nodes[0]


def assignment(tree, name):
    return next(node.value for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))


class ChainChecks(unittest.TestCase):
    def assert_exact_statement(self, tree, source):
        expected = dump(statement(source))
        self.assertTrue(any(dump(node) == expected for node in ast.walk(tree)), source)

    def test_five_modules_are_exact_declared_canonical_renames(self):
        for (old, new), original_sha in PAIRS:
            with self.subTest(module=new):
                before = (ROOT / 'assets' / (old + '.py')).read_bytes()
                after = (ROOT / 'assets' / (new + '.py')).read_bytes()
                self.assertEqual(hashlib.sha256(before).hexdigest(), original_sha)
                expected = before
                for origin, current in RENAMES:
                    expected = expected.replace(origin.encode('ascii'), current.encode('ascii'))
                # Only these six literal canonical names may change. Semantic
                # schema strings, scientific operations and cleanup stay exact.
                self.assertEqual(after, expected)
                self.assertEqual(dump(ast.parse(after)), dump(ast.parse(expected)))
                original_tree, current_tree = ast.parse(before), ast.parse(after)
                self.assertEqual(dump(assignment(original_tree, 'SCHEMA')),
                                 dump(assignment(current_tree, 'SCHEMA')))

    def test_same_capability_gates_keep_e9_readonly_binding_and_zero_forward(self):
        # Default admissions are stdlib metadata modules. Warm them before the
        # canary scope so the check measures the explicit invalid-token gate.
        old = importlib.import_module('assets.development_sampling_model_init_admission_v3')
        current = importlib.import_module('assets.development_sampling_model_init_admission_v4')
        self.assertIsNot(old.ModelInitCapability, current.ModelInitCapability)
        class Subtype(current.ModelInitCapability):
            pass
        tokens = (False, {}, object(), object.__new__(old.ModelInitCapability),
                  object.__new__(current.ModelInitCapability), object.__new__(Subtype))
        touched = []
        def forbidden(*args, **kwargs):
            touched.append(True)
            raise AssertionError('Invalid capability reached an import, clock or file action')
        with contextlib.ExitStack() as stack:
            for owner, name in ((Path, 'lstat'), (Path, 'stat'), (Path, 'open'),
                                (builtins, 'open'), (time, 'monotonic'),
                                (time, 'perf_counter'), (os, 'write'),
                                (builtins, '__import__')):
                stack.enter_context(mock.patch.object(owner, name, side_effect=forbidden))
            for token in tokens:
                with self.subTest(token_type=type(token).__name__):
                    with self.assertRaises(ValueError):
                        current.require_model_init_capability(token, stage='MODEL_INIT_ONLY')
            with self.assertRaises(ValueError):
                current.ModelInitCapability()
        self.assertEqual(touched, [])

        admission = parsed(ADMISSION)
        live_gate = function(admission, 'require_model_init_capability')
        self.assertEqual(dump(live_gate.body[0]), dump(statement('row = _record(token)')))
        self.assertEqual(dump(live_gate.body[-1]), dump(statement("return row['permission']")))
        verify = function(admission, 'verify_current_target')
        self.assert_exact_statement(verify, "row['stage'] = 'MODEL_INIT_ONLY'")
        self.assertEqual(dump(verify.body[-1]), dump(statement(
            "return require_model_init_capability(token, stage='MODEL_INIT_ONLY')")))
        backend = parsed(BACKEND)
        core = klass(backend, 'SourceBoundModelInitBackend')
        self.assertEqual([dump(base) for base in core.bases],
                         [dump(ast.parse('frozen.TorchColdBackend').body[0].value)])
        names = {node.name for node in core.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({'initialize_encoder_state', 'assert_readonly', 'state_hash'}.isdisjoint(names))
        cold = parsed(COLD)
        self.assertEqual(ast.literal_eval(assignment(cold, 'ENCODER')),
                         '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5')
        encoder = function(klass(cold, 'TorchColdBackend'), 'initialize_encoder_state')
        expected_encoder = statement("""
def initialize_encoder_state(self, state):
    monitor=self.monitor; torch=self.torch
    require(type(state) is dict and 'encoder' in state,'Current checkpoint encoder dictionary')
    hashed=monitor.action('checkpoint_encoder_hash',lambda:nested_tensor_hash(state['encoder'],torch,
        check=lambda:monitor.guard.check('checkpoint_tensor_hash_entry')))
    require(hashed==ENCODER,'Current checkpoint complete encoder hash differs')
    monitor.action('model_load_state_dict',lambda:self.model.load_state_dict(state['encoder'],strict=True))
    monitor.action('model_requires_grad_disabled',lambda:self.model.requires_grad_(False))
    monitor.action('model_eval',self.model.eval)
    monitor.action('model_cuda_transfer',lambda:self.model.to(self.device))
    require(self.state_hash()==ENCODER,'Current loaded complete model hash differs')
""")
        self.assertEqual(len(encoder.body), 10)
        self.assertEqual(dump(encoder), dump(expected_encoder))
        self.assertIsInstance(encoder.body[7].value.args[1], ast.Attribute)
        readonly = function(klass(cold, 'TorchColdBackend'), 'assert_readonly')
        self.assertEqual(dump(readonly), dump(statement("""
def assert_readonly(self):
    require(not self.model.training and not any(module.training for module in self.model.modules())
        and not any(p.requires_grad or p.grad is not None for p in self.model.parameters())
        and not self.torch.is_grad_enabled()
        and not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
        'Eval/all-module/gradient/trainer zero-update contract')
""")))
        initialize = function(core, 'initialize')
        for source in (
            "require(verified_permission is permission and admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission, 'Target verification must retain the original registered permission object')",
            "monitor.action('torch_grad_disabled', lambda: torch.set_grad_enabled(False))",
            "state = monitor.action('checkpoint_material_read', lambda: torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=True))",
            "self.hook = monitor.action('register_forward_pre_hook', lambda: self.model.register_forward_pre_hook(monitor.before_forward))",
        ):
            self.assert_exact_statement(initialize, source)
        monitor = klass(parsed(MONITOR), 'ActualModelMonitor')
        forward = function(monitor, 'before_forward')
        self.assertEqual(dump(forward.body[0]), dump(statement('_pure_record(self)')))
        self.assertIsInstance(forward.body[-1], ast.Raise)
        self.assert_exact_statement(forward,
            "error = ValueError('Model initialization capability authorizes zero forward calls')")
        handle = klass(backend, 'ModelInitHandle')
        for name in ('prepare', 'seed', 'sample', 'to_numpy'):
            self.assertEqual([dump(node) for node in function(handle, name).body],
                             [dump(statement('return _deny_sampling()'))])
        fields = {item.arg: item.value for item in function(handle, 'receipt').body[-1].value.keywords}
        for field in ('sampling_authorized', 'full_job_authority', 'reference_authority',
                      'scientific_journal_authority', 'scientific_completion', 'training_authorized'):
            self.assertIs(ast.literal_eval(fields[field]), False)
        self.assertEqual(ast.literal_eval(fields['optimizer_updates']), 0)

    def test_owned_cleanup_and_exact_source_import_gates_are_retained(self):
        loader = parsed(LOADER)
        self.assertEqual(ast.literal_eval(assignment(loader, 'MODEL_SOURCE_NAMES')), MODEL_SOURCES)
        self.assertEqual(ast.literal_eval(assignment(parsed(COLD), 'MODEL_SOURCE_NAMES')), MODEL_SOURCES)
        self.assertEqual(sum(name.endswith('/__init__.py') for name in MODEL_SOURCES), 3)
        self.assertEqual(sum(not name.endswith('/__init__.py') for name in MODEL_SOURCES), 6)
        admitted = function(klass(loader, 'Session'), 'import_admitted')
        self.assertEqual(dump(admitted.body[0]), dump(statement(
            'from assets import development_sampling_model_init_admission_v4 as admission')))
        self.assertIsInstance(admitted.body[1], ast.Try)
        self.assertEqual(dump(admitted.body[1].body[0]), dump(statement(
            "permission = admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY')")))
        self.assert_exact_statement(admitted,
            "require(not record['import_attempted'], 'One original import attempt; no retry or restart')")
        self.assert_exact_statement(function(loader, '_import'),
            "require(record['failure'] is None, 'A sticky importer denial cannot become an admitted/fixture import terminal')")
        self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name == 'close'
                             for node in klass(loader, 'Session').body))
        backend = parsed(BACKEND)
        self.assert_exact_statement(backend,
            'from assets import development_sampling_full_backend_v2 as owned')
        initialize = function(klass(backend, 'SourceBoundModelInitBackend'), 'initialize')
        self.assert_exact_statement(initialize,
            "require(type(monitor) is owned._InitializationMonitor and monitor.core is self, 'Initializer requires the original owned resource-detaching monitor proxy')")
        self.assert_exact_statement(initialize,
            "UniDiffuser, FlowMatching = monitor.action('inference_source_import', lambda: self.source_session.import_admitted(self.capability))")
        factory = function(backend, 'build_model_init_backend')
        self.assert_exact_statement(factory,
            'backend.__init__(core, permission, bank, monitor, root=ROOT)')
        self.assert_exact_statement(factory,
            'owned._cleanup_failed_initialization(backend, core, monitor, bank, failure)')
        failure_branch = next(node for node in factory.body if isinstance(node, ast.Try)).handlers[0]
        self.assertIsInstance(failure_branch.body[-1], ast.Raise)
        self.assertIsNone(failure_branch.body[-1].exc)
        close = function(klass(backend, 'ModelInitHandle'), 'close')
        self.assertEqual(dump(close.body[0]), dump(statement('record = _handle_record(self)')))
        self.assert_exact_statement(close,
            "require(record['close_attempts'] == 0, 'One original owned model cleanup attempt; no retry')")
        self.assert_exact_statement(close, 'result = backend.close()')
        self.assert_exact_statement(close, "record['backend'] = None")
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and node.func.attr == 'require_model_init_capability' for node in ast.walk(close)))
        monitor = klass(parsed(MONITOR), 'ActualModelMonitor')
        for name in ('begin_cleanup', 'detach_removed_hook', 'finish_cleanup'):
            cleanup = function(monitor, name)
            self.assertEqual(dump(cleanup.body[0]), dump(statement('_pure_record(self)')))
            self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                 and node.func.attr in ('check', 'require_model_init_capability')
                                 for node in ast.walk(cleanup)))
        owned_close = function(klass(parsed(OWNED), '_FullTorchBackend'), 'close')
        self.assertEqual(dump(owned_close), dump(statement("""
def close(self):
    frozen.require(not self.closed, 'Full backend cleanup may be attempted only once')
    self.closed = True
    try:
        return self.cleanup_owner.close()
    finally:
        self.core = self.bank = self.torch = self._active_prepared = None
        self.wi = None
""")))


if __name__ == '__main__':
    unittest.main()
