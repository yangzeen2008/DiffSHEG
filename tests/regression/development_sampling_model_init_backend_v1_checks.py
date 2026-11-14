"""Eight CPU controls for the new initialization-only loader/backend boundary.

No positive capability, native entry, Monitor, model or scientific array is
created. Forged objects only exercise rejection. Frozen dependency imports
are warmed before canaries; AST checks compare exact permitted adaptations.
This suite does not repeat the older importer or cleanup fixture suites.
"""
import ast
import builtins
import contextlib
import copy
import importlib.abc
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import types
import unittest
import uuid
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
OLD_LOADER = 'assets/development_sampling_inference_source_loader_v1.py'
LOADER = 'assets/development_sampling_inference_source_loader_v2.py'
OLD_BACKEND = 'assets/development_sampling_source_bound_cold_backend_v1.py'
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v1.py'
ORIGINAL_IMPORT = builtins.__import__


@contextlib.contextmanager
def no_execution_io():
    calls = []
    def denied(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError('Initialization CPU refusal reached file/native/framework/callback work')
    def imports(name, *args, **kwargs):
        if name.split('.')[0] in {'torch', 'numpy', 'psutil', 'ctypes', '_winapi',
                                 'models', 'datasets', 'utils', 'trainers', 'cv2'}:
            raise AssertionError('Initialization CPU control imported execution dependency: ' + name)
        return ORIGINAL_IMPORT(name, *args, **kwargs)
    targets = ((builtins, 'open'), (Path, 'open'), (Path, 'lstat'), (Path, 'stat'),
               (Path, 'mkdir'), (os, 'open'), (os, 'stat'), (os, 'lstat'),
               (os, 'fstat'), (os, 'fsync'), (os, 'write'), (os, 'replace'),
               (subprocess, 'run'), (subprocess, 'Popen'))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(builtins, '__import__', side_effect=imports))
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, side_effect=denied))
        yield calls


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def function(tree, name, cls=None):
    if cls is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def body(text):
    return ast.parse(text).body


class CallbackCanary:
    def __getattribute__(self, name):
        raise AssertionError('Unadmitted entry accessed callback/bank: ' + name)


class ModelInitBackendChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only metadata modules. Their old stdlib bootstrap is outside the
        # measured new-source boundary, never a native/GPU admission fixture.
        from assets import probe_development_sampling_source_cost_v7
        from assets import development_sampling_full_backend_v2
        from assets import development_sampling_model_init_admission_v1 as admission
        from assets import development_sampling_actual_model_monitor_v1 as monitors
        from assets import development_sampling_inference_source_loader_v2 as loader
        from assets import development_sampling_source_bound_model_init_backend_v1 as backend
        cls.admission, cls.monitors, cls.loader, cls.backend = admission, monitors, loader, backend

    def test_invalid_backend_entries_reject_before_any_callback_or_execution_io(self):
        forged = object.__new__(self.admission.ModelInitCapability)
        bank, monitor = CallbackCanary(), CallbackCanary()
        with no_execution_io() as calls:
            for token in (None, True, {}, object(), forged):
                with self.subTest(token=type(token).__name__):
                    with self.assertRaises(ValueError):
                        self.backend.build_model_init_backend(token, bank, monitor)
                    with self.assertRaises(ValueError):
                        self.backend.SourceBoundModelInitBackend(token)
            self.assertEqual(calls, [])
        self.assertNotIn(forged, self.admission._CAPABILITIES)

    def test_core_subtype_and_forged_initializer_cannot_reach_live_actions(self):
        class Subtype(self.backend.SourceBoundModelInitBackend):
            pass
        with no_execution_io() as calls:
            with mock.patch.object(self.admission, 'require_model_init_capability',
                                   side_effect=AssertionError('Subtype reached admission')):
                with self.assertRaises(RuntimeError):
                    Subtype(None)
            forged_core = object.__new__(self.backend.SourceBoundModelInitBackend)
            with self.assertRaises(ValueError):
                forged_core.initialize({}, CallbackCanary(), CallbackCanary())
            self.assertEqual(calls, [])
        self.assertNotIn(forged_core, self.backend._CORES)

    def test_returning_dict_gate_cannot_forge_typed_capability_or_registered_monitor(self):
        typed_unregistered = object.__new__(self.admission.ModelInitCapability)
        forged_monitor = object.__new__(self.monitors.ActualModelMonitor)
        with no_execution_io() as calls:
            with mock.patch.object(self.admission, 'require_model_init_capability', return_value={}):
                for candidate in (True, {}):
                    with self.assertRaises(RuntimeError):
                        self.backend.build_model_init_backend(candidate, CallbackCanary(), CallbackCanary())
                with self.assertRaises(ValueError):
                    self.backend.build_model_init_backend(typed_unregistered, CallbackCanary(), forged_monitor)
            self.assertEqual(calls, [])
        self.assertNotIn(typed_unregistered, self.admission._CAPABILITIES)
        self.assertNotIn(forged_monitor, self.monitors._MONITORS)

    def test_loader_public_gate_requires_model_stage_before_source_or_callback_work(self):
        forged_session = object.__new__(self.loader.Session)
        requests = []
        def reject(token, *, stage=None):
            requests.append(stage)
            raise ValueError('Synthetic denied gate, no authority')
        with no_execution_io() as calls:
            with mock.patch.object(self.admission, 'require_model_init_capability', side_effect=reject), \
                 mock.patch.object(self.loader, '_read', side_effect=AssertionError('Source reread')), \
                 mock.patch.object(self.loader, '_import', side_effect=AssertionError('Leaf execution')):
                for token in (True, {}, object.__new__(self.admission.ModelInitCapability)):
                    with self.assertRaisesRegex(ValueError, 'Synthetic denied gate'):
                        forged_session.import_admitted(token)
            self.assertEqual(calls, [])
        self.assertEqual(requests, ['MODEL_INIT_ONLY'] * 3)
        self.assertNotIn(forged_session, self.loader._SESSIONS)

    def test_sampling_export_and_forged_handle_cleanup_are_pure_denials(self):
        core = object.__new__(self.backend.SourceBoundModelInitBackend)
        handle = object.__new__(self.backend.ModelInitHandle)
        with no_execution_io() as calls:
            for item, names in ((core, ('prepare', 'seed', 'sample')),
                                (handle, ('prepare', 'seed', 'sample', 'to_numpy'))):
                for name in names:
                    with self.subTest(entry=name, owner=type(item).__name__):
                        with self.assertRaisesRegex(ValueError, 'zero forward'):
                            getattr(item, name)(CallbackCanary())
            for name in ('receipt', 'close'):
                with self.assertRaises(RuntimeError):
                    getattr(handle, name)()
            with self.assertRaises(RuntimeError):
                self.backend.ModelInitHandle()
            self.assertEqual(calls, [])
        self.assertNotIn(handle, self.backend._HANDLES)

    def test_loader_ast_only_has_the_exact_model_init_admission_adaptation(self):
        expected = copy.deepcopy(parsed(OLD_LOADER))
        changes = []
        for node in ast.walk(expected):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == 'development_sampling_job_admission_v3':
                        alias.name = 'development_sampling_model_init_admission_v1'; changes.append('module')
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == 'admission' \
                    and node.func.attr == 'require_job_capability':
                node.func.attr = 'require_model_init_capability'
                node.keywords.append(ast.keyword(arg='stage', value=ast.Constant(value='MODEL_INIT_ONLY')))
                changes.append('stage')
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id == 'admission' and node.attr == 'JobAdmissionCapability':
                node.attr = 'ModelInitCapability'; changes.append('type')
            elif isinstance(node, ast.Constant) and type(node.value) is str:
                if node.value == 'development_sampling_inference_source_loader_v1':
                    node.value = 'development_sampling_inference_source_loader_v2'; changes.append('schema')
                elif node.value == 'Canonical registered live Job capability and permission required':
                    node.value = 'Canonical registered model-init-only capability and original permission required'
                    changes.append('message')
                elif node.value.startswith('Captured inference source importer; actual admission is still unavailable.'):
                    node.value = node.value.replace('Captured inference source importer; actual admission is still unavailable.',
                        'Captured inference source importer for a canonical model-init-only entry.')
                    changes.append('docstring')
        self.assertCountEqual(changes, ['module', 'stage', 'type', 'schema', 'message', 'docstring'])
        self.assertEqual(dump(expected), dump(parsed(LOADER)))

    def test_initializer_ast_preserves_every_other_e9_loading_and_bank_operation(self):
        original = function(parsed(OLD_BACKEND), 'initialize', 'SourceBoundColdBackend')
        expected = copy.deepcopy(original)
        prefix = body("""
from assets import development_sampling_model_init_admission_v1 as admission
capability = getattr(self, 'capability', None)
verified_permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
require(type(capability) is admission.ModelInitCapability and type(verified_permission) is dict,
        'Canonical registered target-query-only capability required before initialization')
require(type(self) is SourceBoundModelInitBackend and self in _CORES,
        'Original registered model-init core required')
record = _CORES[self]
require(record['capability'] is capability and verified_permission is record['permission']
        and verified_permission is getattr(self, 'permission', None) and permission is verified_permission,
        'Initializer must retain the original registered permission object')
require(not record['initialize_attempted'], 'One original initializer attempt; no retry')
record['initialize_attempted'] = True
require(Path(root).absolute() == ROOT, 'Actual initializer requires the canonical current workspace root')
require(type(monitor) is owned._InitializationMonitor and monitor.core is self,
        'Initializer requires the original owned resource-detaching monitor proxy')
actual_monitor = _registered_monitor(monitor, capability, core=self)
""")
        target = body("""
from assets import development_sampling_native_gpu_target_v1 as target
expected = permission['identity']
require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
monitor.check('physical_target_query_before')
chosen = monitor.action('physical_target_query', lambda: target.select_device(capability, actual_monitor))
monitor.check('physical_target_query_returned')
require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
    'Current NVIDIA physical UUID/name differs from reviewed target')
""")
        upgrade = body("""
require(host == expected['host_id'] and boot == expected['boot_id'],
    'Current original native host/boot differs from initialization entry')
verified_permission = monitor.action('verify_current_target',
    lambda: admission.verify_current_target(capability, torch, chosen, software, flags))
require(verified_permission is permission
    and admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission,
    'Target verification must retain the original registered permission object')
expected = permission['identity']
""")
        expected.body = ([original.body[0]] + prefix + original.body[7:9]
            + body('from assets import development_sampling_inference_source_loader_v2 as source_loader')
            + original.body[10:18] + target + original.body[30:57] + upgrade + original.body[57:])
        actual = function(parsed(BACKEND), 'initialize', 'SourceBoundModelInitBackend')
        self.assertEqual(len(original.body), 87)
        self.assertEqual(dump(expected), dump(actual))
        original_tree = parsed('assets/probe_development_sampling_source_cost_v7.py')
        current_class = next(n for n in parsed(BACKEND).body if isinstance(n, ast.ClassDef)
                             and n.name == 'SourceBoundModelInitBackend')
        self.assertEqual([dump(n) for n in current_class.bases], [dump(ast.parse('frozen.TorchColdBackend').body[0].value)])
        self.assertNotIn('initialize_encoder_state', [n.name for n in current_class.body if isinstance(n, ast.FunctionDef)])
        self.assertNotIn('assert_readonly', [n.name for n in current_class.body if isinstance(n, ast.FunctionDef)])
        encoder = function(original_tree, 'initialize_encoder_state', 'TorchColdBackend')
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                            and n.func.attr == 'eval' for n in ast.walk(encoder)))

    def test_default_metadata_and_owned_cleanup_wiring_have_no_execution_permission(self):
        sources = [(path, (ROOT / path).read_bytes()) for path in (LOADER, BACKEND)]
        with no_execution_io() as calls:
            for path, raw in sources:
                namespace = dict(__name__='e200_cpu_metadata_source', __file__=str(ROOT / path))
                exec(compile(raw, path, 'exec'), namespace)
                metadata = namespace['describe']()
                self.assertEqual(metadata['model_calls'], 0)
                self.assertEqual(namespace['main'](['--run']), 2)
                self.assertFalse(metadata.get('scientific_completion', False))
                self.assertFalse(metadata.get('full_job_authority', False))
            self.assertEqual(calls, [])
        tree = parsed(BACKEND)
        factory = function(tree, 'build_model_init_backend')
        close = function(tree, 'close', 'ModelInitHandle')
        self.assertEqual(dump(factory.body[1].value), dump(ast.parse(
            "admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')").body[0].value))
        close_calls = [n for n in ast.walk(close) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and isinstance(n.func.value, ast.Name) and n.func.value.id == 'backend' and n.func.attr == 'close']
        self.assertEqual(len(close_calls), 1)
        assignments = [(index, node) for index, node in enumerate(close.body) if isinstance(node, ast.Assign)]
        self.assertEqual(dump(assignments[1][1]), dump(ast.parse("record['close_attempts'] = 1").body[0]))
        self.assertLess(assignments[1][0], next(i for i,n in enumerate(close.body) if isinstance(n,ast.Try)))
        cleanup_calls = [n for n in ast.walk(factory) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and isinstance(n.func.value, ast.Name) and n.func.value.id == 'owned'
                         and n.func.attr == '_cleanup_failed_initialization']
        self.assertEqual(len(cleanup_calls), 1)
        self.assertTrue(any(isinstance(n, ast.Raise) and n.exc is None for n in ast.walk(factory)))
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr == 'require_job_capability'
                             for n in ast.walk(tree)))


if __name__ == '__main__':
    unittest.main()
