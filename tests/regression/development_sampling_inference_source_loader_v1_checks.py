"""CPU controls for captured synthetic source and fail-closed backend wiring.

Only disposable source text in the system temporary directory is executed.
No Torch, NumPy, checkpoint, native extension, array or GPU is loaded here.
The production gate is never replaced by a working authority issuer.
"""
import ast
import builtins
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import marshal
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

from assets import development_sampling_inference_source_loader_v1 as loader
from assets import development_sampling_job_admission_v3 as admission
from assets import development_sampling_source_bound_cold_backend_v1 as cold
from assets import development_sampling_full_backend_v3 as full

ROOT = Path(__file__).absolute().parents[2]
SOURCE_PATHS = (
    'models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py')
PACKAGES = ('models', 'datasets', 'utils')
LEAVES = tuple(path[:-3].replace('/', '.') for path in SOURCE_PATHS
               if not path.endswith('/__init__.py'))


def owned_name(name):
    return any(name == package or name.startswith(package + '.') for package in PACKAGES)


def dump(node):
    return ast.dump(node, include_attributes=False)


def parsed_function(path, name, *, class_name=None):
    tree = ast.parse((ROOT / path).read_bytes(), filename=path)
    body = tree.body
    if class_name is not None:
        body = next(node.body for node in body
                    if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)


def statements(source):
    return ast.parse(source).body


def reject_framework_import(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'numpy', 'models', 'datasets', 'utils',
                            'trainers', 'psutil', 'ctypes', 'subprocess'):
        raise AssertionError('Framework/source work must follow real authority: ' + name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


ORIGINAL_IMPORT = builtins.__import__


class SyntheticSources(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='e196_source_controls_')
        self.root = Path(self.temporary.name)
        self.saved_modules = {name: module for name, module in sys.modules.items() if owned_name(name)}
        for name in self.saved_modules:
            del sys.modules[name]
        self.saved_meta_path, self.saved_sys_path = list(sys.meta_path), list(sys.path)
        self.calls = []
        self.session = None
        for path in SOURCE_PATHS:
            if path.endswith('/__init__.py'):
                raw = b'raise AssertionError("package initializer must never execute")\n'
            elif path == 'models/transformer.py':
                raw = (b'from datasets.rotation_converter import TOKEN as ROTATION\n'
                       b'from utils.motion_metrics import TOKEN as METRICS\n'
                       b'from utils.rotation_repair import TOKEN as REPAIR\n'
                       b'from utils.prefix_conditioning import TOKEN as PREFIX\n'
                       b'TOKEN = "models.transformer"\n'
                       b'class UniDiffuser:\n    fixture_only = True\n')
            elif path == 'models/flow_matching.py':
                raw = (b'TOKEN = "models.flow_matching"\n'
                       b'class FlowMatching:\n    fixture_only = True\n')
            else:
                raw = ('TOKEN = ' + repr(path[:-3].replace('/', '.')) + '\n').encode('ascii')
            item = self.root / path
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(raw)
        self.hashes = self.hash_current_sources()

    def tearDown(self):
        # Test isolation only. Production retains its original finder and all
        # partial modules until owned worker exit; no close/retry API exists.
        self.restore_fixture_namespace()
        sys.modules.update(self.saved_modules)
        self.temporary.cleanup()

    def restore_fixture_namespace(self):
        for name in list(sys.modules):
            if owned_name(name):
                del sys.modules[name]
        sys.meta_path[:] = self.saved_meta_path
        sys.path[:] = self.saved_sys_path

    def hash_current_sources(self):
        return {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                for name in SOURCE_PATHS}

    def capture(self):
        self.session = loader.capture_sources(self.hashes, root=self.root,
                                              check=lambda: self.calls.append('checked'))
        return self.session

    def import_fixture(self):
        return loader._import_fixture(self.session)

    def assert_sticky_refusal(self):
        before = len(self.calls)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No retry read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No retry stat')):
            with self.assertRaises(loader.SourceLoaderError):
                self.import_fixture()
        self.assertEqual(len(self.calls), before)


class CaptureChecks(SyntheticSources):
    def test_capture_exact_nine_original_identities_and_pure_detached_receipt(self):
        self.capture()
        before = len(self.calls)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Metadata read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('Metadata stat')):
            receipt = self.session.receipt()
        self.assertEqual(len(self.calls), before)
        rows = receipt['source_rows']
        self.assertEqual({row['binding']['path'] for row in rows}, set(SOURCE_PATHS))
        self.assertEqual(len(rows), 9)
        for row in rows:
            binding = row['binding']
            observed = (self.root / binding['path']).stat()
            self.assertEqual(binding['sha256'], self.hashes[binding['path']])
            self.assertEqual(binding['bytes'], observed.st_size)
            self.assertEqual(row['identity']['inode'], observed.st_ino)
            self.assertEqual(row['identity']['device'], observed.st_dev)
            self.assertEqual(row['identity']['size'], observed.st_size)
            self.assertEqual(row['identity']['mtime_ns'], observed.st_mtime_ns)
            self.assertEqual(row['identity']['ctime_ns'], observed.st_ctime_ns)
            self.assertTrue(stat.S_ISREG(observed.st_mode))
        rows[0]['binding']['sha256'] = '0' * 64
        self.assertNotEqual(self.session.receipt()['source_rows'][0]['binding']['sha256'], '0' * 64)
        self.assertFalse(any(owned_name(name) for name in sys.modules))

    def test_closed_exact_path_map_rejects_before_file_or_budget_callback(self):
        invalid = []
        missing = dict(self.hashes); del missing[SOURCE_PATHS[-1]]; invalid.append(missing)
        extra = dict(self.hashes); extra['models/extra.py'] = '0' * 64; invalid.append(extra)
        wrong_sha = dict(self.hashes); wrong_sha[SOURCE_PATHS[1]] = True; invalid.append(wrong_sha)
        for value in invalid:
            with self.subTest(kind=tuple(value)), \
                 mock.patch.object(Path, 'open', side_effect=AssertionError('No rejected-map read')), \
                 mock.patch.object(Path, 'lstat', side_effect=AssertionError('No rejected-map stat')):
                with self.assertRaises(loader.SourceLoaderError):
                    loader.capture_sources(value, root=self.root,
                                           check=lambda: self.fail('No rejected-map callback'))

    def test_capture_rejects_raw_hash_drift(self):
        path = self.root / SOURCE_PATHS[1]
        path.write_bytes(path.read_bytes().replace(b'fixture_only = True', b'fixture_only = None'))
        with self.assertRaises(loader.SourceLoaderError):
            self.capture()
        self.assertFalse(any(owned_name(name) for name in sys.modules))

    def test_capture_rejects_oversize_regular_source_before_read(self):
        path = self.root / SOURCE_PATHS[1]
        with path.open('wb') as stream:
            stream.truncate(loader.MAX_FILE_BYTES + 1)
        self.hashes[SOURCE_PATHS[1]] = '0' * 64
        original = Path.open
        def checked(item, *args, **kwargs):
            if item == path:
                raise AssertionError('Oversize source must fail before read')
            return original(item, *args, **kwargs)
        with mock.patch.object(Path, 'open', new=checked):
            with self.assertRaises(loader.SourceLoaderError):
                self.capture()

    def test_reparse_leaf_and_reparse_ancestor_are_rejected(self):
        original = Path.lstat
        for selected in (self.root / SOURCE_PATHS[1], self.root / 'models'):
            def observed(item, *, selected=selected):
                result = original(item)
                if item != selected:
                    return result
                values = {key: getattr(result, key) for key in dir(result) if key.startswith('st_')}
                values['st_file_attributes'] = getattr(result, 'st_file_attributes', 0) | 0x400
                return types.SimpleNamespace(**values)
            with self.subTest(path=selected.name), mock.patch.object(Path, 'lstat', new=observed):
                with self.assertRaises(loader.SourceLoaderError):
                    self.capture()

    def test_nondirectory_source_ancestor_is_rejected(self):
        path = self.root / 'models'
        displaced = self.root / 'displaced_models'
        path.rename(displaced)
        path.write_bytes(b'not a directory')
        with self.assertRaises(loader.SourceLoaderError):
            self.capture()

    def test_budget_failure_is_not_swallowed_during_capture(self):
        failure = RuntimeError('synthetic budget stop')
        with self.assertRaises(RuntimeError) as caught:
            loader.capture_sources(self.hashes, root=self.root,
                                   check=lambda: (_ for _ in ()).throw(failure))
        self.assertIs(caught.exception, failure)
        self.assertFalse(any(owned_name(name) for name in sys.modules))


class ImportChecks(SyntheticSources):
    def test_six_captured_leaves_execute_without_three_initializers_or_path_exposure(self):
        self.capture()
        classes = self.import_fixture()
        self.assertEqual(len(classes), 2)
        self.assertEqual([value.__name__ for value in classes], ['UniDiffuser', 'FlowMatching'])
        for name in LEAVES:
            self.assertEqual(sys.modules[name].TOKEN, name)
        for name in PACKAGES:
            self.assertEqual(sys.modules[name].__path__, [])
        self.assertEqual(sys.path, self.saved_sys_path)
        receipt = self.session.receipt()
        self.assertTrue(receipt['fixture_only'])
        self.assertEqual(set(receipt['imported_modules']), set(LEAVES))
        self.assertFalse(receipt['actual_authority'])

    def test_bound_raw_source_ignores_valid_timestamp_pyc(self):
        path = self.root / 'models/transformer.py'
        state = path.stat()
        compiled = compile('raise AssertionError("stale pyc executed")\n', str(path), 'exec')
        cache = Path(importlib.util.cache_from_source(str(path)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(importlib.util.MAGIC_NUMBER + struct.pack('<III', 0,
            int(state.st_mtime), state.st_size) + marshal.dumps(compiled))
        self.capture()
        self.assertEqual(self.import_fixture()[0].__name__, 'UniDiffuser')
        self.assertEqual(sys.modules['models.transformer'].TOKEN, 'models.transformer')

    def test_declared_finder_is_retained_and_blocks_unbound_leaves_or_reload(self):
        self.capture()
        self.import_fixture()
        installed = [value for value in sys.meta_path if value not in self.saved_meta_path]
        self.assertEqual(len(installed), 1)
        for name in ('models.not_bound', 'utils.not_bound', 'datasets.not_bound', 'trainers'):
            with self.subTest(name=name), self.assertRaises(loader.SourceLoaderError):
                importlib.import_module(name)
            self.assertNotIn(name, sys.modules)
        self.assertIn(installed[0], sys.meta_path)
        before = len(self.calls)
        with self.assertRaises(loader.SourceLoaderError):
            importlib.reload(sys.modules['models.transformer'])
        self.assertEqual(len(self.calls), before)
        self.assertIn(installed[0], sys.meta_path)
        self.assert_sticky_refusal()

    def test_preexisting_canonical_names_are_not_mutated_on_refusal(self):
        for name in ('models', 'utils.preexisting'):
            with self.subTest(name=name):
                token = types.ModuleType(name)
                sys.modules[name] = token
                self.capture()
                before_modules = {key: value for key, value in sys.modules.items() if owned_name(key)}
                before_finders = list(sys.meta_path)
                before_path = list(sys.path)
                with self.assertRaises(loader.SourceLoaderError):
                    self.import_fixture()
                self.assertEqual({key: value for key, value in sys.modules.items() if owned_name(key)},
                                 before_modules)
                self.assertEqual(sys.meta_path, before_finders)
                self.assertEqual(sys.path, before_path)
                self.assertIs(sys.modules[name], token)
                del sys.modules[name]
                self.session = None

    def test_same_bytes_replacement_inode_fails_and_cannot_retry(self):
        self.capture()
        path = self.root / SOURCE_PATHS[1]
        before = path.stat()
        replacement = path.with_suffix('.replacement')
        replacement.write_bytes(path.read_bytes())
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertNotEqual(replacement.stat().st_ino, before.st_ino)
        os.replace(replacement, path)
        with self.assertRaises(loader.SourceLoaderError):
            self.import_fixture()
        self.assert_sticky_refusal()

    def test_metadata_drift_fails_and_cannot_retry(self):
        self.capture()
        path = self.root / SOURCE_PATHS[1]
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        self.assertNotEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
        with self.assertRaises(loader.SourceLoaderError):
            self.import_fixture()
        self.assert_sticky_refusal()

    def test_leaf_execution_failure_is_sticky_and_retains_failure_receipt(self):
        (self.root / SOURCE_PATHS[1]).write_bytes(b'raise RuntimeError("synthetic leaf failure")\n')
        self.hashes = self.hash_current_sources()
        self.capture()
        with self.assertRaises(RuntimeError) as caught:
            self.import_fixture()
        self.assertEqual(str(caught.exception), 'synthetic leaf failure')
        receipt = caught.exception.inference_source_loader_receipt
        self.assertTrue(receipt['import_attempted'])
        self.assertTrue(receipt['fixture_only'])
        self.assert_sticky_refusal()

    def test_failed_leaf_prevents_execution_of_another_declared_leaf(self):
        (self.root / SOURCE_PATHS[1]).write_bytes(b'raise RuntimeError("synthetic first leaf failure")\n')
        self.hashes = self.hash_current_sources()
        self.capture()
        with self.assertRaises(RuntimeError):
            self.import_fixture()
        installed = [value for value in sys.meta_path if value not in self.saved_meta_path]
        self.assertEqual(len(installed), 1)
        before = len(self.calls)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No post-failure read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No post-failure stat')):
            with self.assertRaises(loader.SourceLoaderError):
                importlib.import_module('models.flow_matching')
        self.assertNotIn('models.flow_matching', sys.modules)
        self.assertEqual(len(self.calls), before)
        self.assertIn(installed[0], sys.meta_path)
        self.assertEqual(self.session.receipt()['leaf_attempts'], ['models.transformer'])

    def test_caught_undeclared_import_cannot_clear_failure_or_complete_the_leaf(self):
        (self.root / SOURCE_PATHS[1]).write_bytes(
            b'try:\n    import utils.not_bound\n'
            b'except ValueError:\n    pass\n'
            b'class UniDiffuser:\n    fixture_only = True\n')
        self.hashes = self.hash_current_sources()
        self.capture()
        with self.assertRaises(loader.SourceLoaderError):
            self.import_fixture()
        receipt = self.session.receipt()
        self.assertEqual(receipt['failure']['type'], 'SourceLoaderError')
        self.assertEqual(receipt['failure']['message'],
                         'Undeclared project module is outside captured inference sources')
        self.assertEqual(receipt['imported_modules'], [])
        self.assertEqual(receipt['leaf_attempts'], ['models.transformer'])
        self.assertEqual(len(receipt['module_facts']), 1)
        self.assertFalse(receipt['module_facts'][0]['postcheck_passed'])
        self.assertNotEqual(receipt['module_facts'][0]['stage'], 'COMPLETE')
        self.assertNotIn('utils.not_bound', sys.modules)
        before = len(self.calls)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No caught-failure retry read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No caught-failure retry stat')):
            with self.assertRaises(loader.SourceLoaderError):
                importlib.import_module('models.flow_matching')
        self.assertNotIn('models.flow_matching', sys.modules)
        self.assertEqual(len(self.calls), before)
        self.assertEqual(self.session.receipt()['failure'], receipt['failure'])

    def test_fixture_heavy_and_trainer_imports_are_refused_before_execution(self):
        for name in ('torch', 'trainers'):
            with self.subTest(name=name):
                (self.root / SOURCE_PATHS[1]).write_bytes(('import ' + name + '\n').encode('ascii'))
                self.hashes = self.hash_current_sources()
                self.capture()
                with self.assertRaises(loader.SourceLoaderError):
                    self.import_fixture()
                self.assertNotIn(name, sys.modules)
                self.session = None
                self.restore_fixture_namespace()

    def test_fixture_entry_refuses_workspace_root_before_callbacks_or_imports(self):
        self.capture()
        self.calls.clear()
        # Simulate the workspace policy with only temporary files; no actual
        # workspace source is captured or executed in this control.
        with mock.patch.object(loader, 'ROOT', self.root), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('No forbidden-root read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No forbidden-root stat')):
            with self.assertRaises(loader.SourceLoaderError):
                self.import_fixture()
        self.assertEqual(self.calls, [])
        self.assertFalse(any(owned_name(name) for name in sys.modules))

    def test_unregistered_fixture_session_is_rejected_before_callbacks_or_imports(self):
        self.capture()
        self.calls.clear()
        forged = object.__new__(type(self.session))
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No forged-session read')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No forged-session stat')):
            with self.assertRaises(loader.SourceLoaderError):
                loader._import_fixture(forged)
        self.assertEqual(self.calls, [])
        self.assertFalse(any(owned_name(name) for name in sys.modules))


class RealEntryChecks(SyntheticSources):
    def test_public_import_rejects_candidates_before_file_clock_and_framework_work(self):
        candidates = ({}, True, object.__new__(admission.JobAdmissionCapability),
                      types.SimpleNamespace(fixture_only=True))
        for candidate in candidates:
            self.capture()
            self.calls.clear()
            with self.subTest(kind=type(candidate).__name__), \
                 mock.patch.object(builtins, '__import__', side_effect=reject_framework_import), \
                 mock.patch.object(Path, 'open', side_effect=AssertionError('No real-entry file read')), \
                 mock.patch.object(Path, 'lstat', side_effect=AssertionError('No real-entry stat')):
                with self.assertRaises(admission.AdmissionError):
                    self.session.import_admitted(candidate)
            self.assertEqual(self.calls, [])
            self.assertTrue(self.session.receipt()['import_attempted'])
            self.assert_sticky_refusal()
        self.assertFalse(any(owned_name(name) for name in sys.modules))

    def test_returning_boolean_or_dictionary_gate_does_not_make_typed_authority(self):
        for result in (True, {}):
            self.capture()
            self.calls.clear()
            with self.subTest(result=result), \
                 mock.patch.object(admission, 'require_job_capability', return_value=result), \
                 mock.patch.object(builtins, '__import__', side_effect=reject_framework_import), \
                 mock.patch.object(Path, 'open', side_effect=AssertionError('No substituted-gate read')), \
                 mock.patch.object(Path, 'lstat', side_effect=AssertionError('No substituted-gate stat')):
                with self.assertRaises(loader.SourceLoaderError):
                    self.session.import_admitted(object())
            self.assertEqual(self.calls, [])

    def test_cold_constructor_and_bypassed_initializer_gate_before_callbacks(self):
        callback = mock.Mock(side_effect=AssertionError('No callback before capability'))
        for candidate in ({}, True, object.__new__(admission.JobAdmissionCapability),
                          types.SimpleNamespace(fixture_only=True)):
            with self.subTest(kind=type(candidate).__name__), \
                 mock.patch.object(builtins, '__import__', side_effect=reject_framework_import):
                with self.assertRaises(admission.AdmissionError):
                    cold.SourceBoundColdBackend(candidate)
        core = object.__new__(cold.SourceBoundColdBackend)
        with mock.patch.object(builtins, '__import__', side_effect=reject_framework_import), \
             self.assertRaises(admission.AdmissionError):
            core.initialize({}, callback, callback, root=self.root)
        callback.assert_not_called()

    def test_full_factory_rejects_before_material_monitor_or_source_capture(self):
        callback = mock.Mock(side_effect=AssertionError('No full callback'))
        for candidate in ({}, True, object.__new__(admission.JobAdmissionCapability),
                          types.SimpleNamespace(fixture_only=True)):
            with self.subTest(kind=type(candidate).__name__), \
                 mock.patch.object(builtins, '__import__', side_effect=reject_framework_import):
                with self.assertRaises(admission.AdmissionError):
                    full.build_real_backend(candidate, callback, callback, root=self.root)
        callback.assert_not_called()


class WiringChecks(unittest.TestCase):
    def test_cold_initializer_exact_ast_with_only_explicit_gate_capture_and_import_edits(self):
        expected = copy.deepcopy(parsed_function('assets/probe_development_sampling_source_cost_v7.py',
                                                 'initialize', class_name='TorchColdBackend'))
        prefix = statements('''from assets import development_sampling_job_admission_v3 as admission
capability = getattr(self, 'capability', None)
verified_permission = admission.require_job_capability(capability)
require(type(capability) is admission.JobAdmissionCapability
        and type(verified_permission) is dict,
        'Concrete registered full Job capability required before initialization')
require(verified_permission is getattr(self, 'permission', None)
        and permission is verified_permission,
        'Initializer must retain the original registered permission object')
require(Path(root).absolute() == ROOT,
        'Actual initializer requires the canonical current workspace root')
''')
        capture = statements('''from assets import development_sampling_inference_source_loader_v1 as source_loader
self.source_session = source_loader.capture_sources(
    permission['material']['model_source_hashes'], root=root,
    check=lambda: monitor.check('inference_source_capture'))
''')
        expected.body[1:1] = prefix
        # The two original semicolon-separated monitor/root Assign nodes remain
        # AST equal, with capture inserted after both assignments.
        expected.body[3 + len(prefix):3 + len(prefix)] = capture
        original_import = statements("UniDiffuser, FlowMatching = monitor.action('inference_source_import', lambda: import_inference_modules(root))")[0]
        exact_new_import = statements("UniDiffuser, FlowMatching = monitor.action('inference_source_import', lambda: self.source_session.import_admitted(self.capability))")[0]
        positions = [index for index, node in enumerate(expected.body) if dump(node) == dump(original_import)]
        self.assertEqual(len(positions), 1)
        expected.body[positions[0]] = exact_new_import
        actual = parsed_function('assets/development_sampling_source_bound_cold_backend_v1.py',
                                 'initialize', class_name='SourceBoundColdBackend')
        self.assertEqual(dump(actual), dump(expected))

    def test_full_factory_exact_ast_preserves_v2_owned_backend_and_cleanup_routing(self):
        expected = copy.deepcopy(parsed_function('assets/development_sampling_full_backend_v2.py',
                                                 'build_real_backend'))
        gate = statements('''frozen.require(type(capability) is admission.JobAdmissionCapability
               and type(permission) is dict, 'Concrete registered full Job capability required')''')[0]
        at = next(index for index, node in enumerate(expected.body) if dump(node) == dump(gate))
        expected.body.insert(at + 1, statements('''frozen.require(Path(root).absolute() == ROOT,
    'Actual full backend requires the canonical current workspace root')''')[0])
        old_import = statements('from assets import probe_development_sampling_source_cost_v7 as cold')[0]
        at = next(index for index, node in enumerate(expected.body) if dump(node) == dump(old_import))
        expected.body.insert(at + 1, statements('from assets.development_sampling_source_bound_cold_backend_v1 import SourceBoundColdBackend')[0])
        replacements = (
            ('core = cold.TorchColdBackend()', '''core = SourceBoundColdBackend(capability)
frozen.require(core.permission is permission,
               'Factory and initializer must retain the original admitted permission')'''),
            ('backend = object.__new__(_FullTorchBackend)', 'backend = object.__new__(owned._FullTorchBackend)'))
        for original, replacement in replacements:
            target = statements(original)[0]
            positions = [index for index, node in enumerate(expected.body) if dump(node) == dump(target)]
            self.assertEqual(len(positions), 1)
            expected.body[positions[0]:positions[0] + 1] = statements(replacement)
        execution = next(node for node in expected.body if isinstance(node, ast.Try))
        self.assertEqual(dump(execution.body[-1]), dump(statements('return backend')[0]))
        execution.body.insert(len(execution.body) - 1,
                             statements('backend.inference_source_binding_candidate = core.source_session_receipt()')[0])
        self.assertEqual(len(execution.handlers), 1)
        self.assertEqual(dump(execution.handlers[0].body[0]),
                         dump(statements('_cleanup_failed_initialization(backend, core, monitor, bank, failure)')[0]))
        execution.handlers[0].body[0:1] = statements('''try:
    owned._cleanup_failed_initialization(backend, core, monitor, bank, failure)
except BaseException as secondary:
    BaseException.__getattribute__(failure, '__dict__')[
        'full_backend_cleanup_secondary_failure'] = secondary
''')
        actual = parsed_function('assets/development_sampling_full_backend_v3.py', 'build_real_backend')
        self.assertEqual(dump(actual), dump(expected))
        module = ast.parse((ROOT / 'assets/development_sampling_full_backend_v3.py').read_bytes())
        self.assertIn(dump(statements('from assets import development_sampling_full_backend_v2 as owned')[0]),
                      [dump(node) for node in module.body])
        self.assertFalse(any(isinstance(node, ast.ClassDef) for node in module.body))
        self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name in (
            '_construction_cleanup', '_cleanup_failed_initialization') for node in module.body))

    def test_default_loader_and_adapters_import_and_describe_without_io_or_frameworks(self):
        original = builtins.__import__
        def imported(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'models', 'datasets', 'utils',
                                    'trainers', 'psutil', 'ctypes', 'subprocess'):
                raise AssertionError('No default heavy import: ' + name)
            return original(name, *args, **kwargs)
        for file_name in ('development_sampling_inference_source_loader_v1.py',
                          'development_sampling_source_bound_cold_backend_v1.py',
                          'development_sampling_full_backend_v3.py'):
            source = (ROOT / 'assets' / file_name).read_bytes()
            namespace = {'__name__': 'e196_default_import_control',
                         '__file__': str(ROOT / 'assets' / file_name)}
            output = io.StringIO()
            with self.subTest(file_name=file_name), \
                 mock.patch.object(builtins, '__import__', side_effect=imported), \
                 mock.patch.object(Path, 'open', side_effect=AssertionError('No default file read')), \
                 mock.patch.object(Path, 'lstat', side_effect=AssertionError('No default stat')), \
                 contextlib.redirect_stdout(output):
                exec(compile(source, str(ROOT / 'assets' / file_name), 'exec'), namespace)
                self.assertEqual(namespace['main']([]), 0)
                self.assertEqual(namespace['main'](['--unknown']), 2)
            description = json.loads(output.getvalue())
            self.assertFalse(description['gpu_capability_issued'])
            self.assertEqual(description['model_calls'], 0)


if __name__ == '__main__':
    unittest.main()
