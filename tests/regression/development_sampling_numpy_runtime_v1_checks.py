"""Synthetic-file controls; no actual NumPy/native extension import or GPU."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest import mock

from assets import development_sampling_numpy_runtime_v1 as runtime


def binding(path, raw):
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def profile():
    return dict(schema=runtime.SCHEMA, fixture_only=True, execution_ready=False,
        numpy_version='1.26.4', candidate_protocol=copy.deepcopy(runtime.CANDIDATE),
        module_bindings=[binding(path, b'fixture = True\n') for path in runtime.MODULE_PATHS],
        library_bindings=[binding(runtime.LIB_PATHS[0], (runtime.DLL + '\n').encode('ascii')),
                          binding(runtime.LIB_PATHS[1], b'cpu-library-fixture')],
        optional_absent=[runtime.OPTIONAL_PATH])


class Files(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='e195_numpy_controls_')
        self.root = Path(self.temporary.name)
        self.profile = profile()
        for path in runtime.MODULE_PATHS:
            raw = (b'__version__ = "1.26.4"\n' if path.endswith('/numpy/__init__.py')
                   else b'fixture = True\n')
            item = self.root / path
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(raw)
            for row in self.profile['module_bindings']:
                if row['path'] == path:
                    row.update(binding(path, raw))
        for row, raw in zip(self.profile['library_bindings'],
                ((runtime.DLL + '\n').encode('ascii'), b'cpu-library-fixture')):
            path = self.root / row['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.candidate = mock.patch.object(runtime, '_candidate',
            side_effect=lambda root, check=None: copy.deepcopy(self.profile['module_bindings']))
        self.candidate.start()

    def tearDown(self):
        self.candidate.stop()
        self.temporary.cleanup()

    def captured(self):
        return runtime.capture(root=self.root)

    def source_spec(self, snapshot, name='numpy'):
        finder = runtime._make_finder(snapshot['profile'], snapshot, self.root)
        return finder, finder.find_spec(name)


class MetadataChecks(unittest.TestCase):
    def test_fixed_candidate_cardinality_and_unique_modules(self):
        self.assertEqual(len(runtime.MODULE_PATHS), 105)
        self.assertEqual(len(set(runtime.MODULE_PATHS)), 105)
        self.assertEqual(len({runtime._module_name(path) for path in runtime.MODULE_PATHS}), 105)

    def test_profile_validation_and_describe_do_no_io(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('unexpected I/O')):
            value = runtime.validate_profile(profile())
            description = runtime.describe()
        self.assertTrue(value['fixture_only'])
        self.assertFalse(description['execution_ready'])
        self.assertEqual(description['native_calls'], 0)

    def test_import_and_unknown_cli_do_no_io(self):
        raw = Path(runtime.__file__).read_bytes()
        namespace = {'__file__': runtime.__file__, '__name__': 'e195_import_control'}
        with mock.patch.object(Path, 'open', side_effect=AssertionError('unexpected I/O')), \
                mock.patch.object(Path, 'lstat', side_effect=AssertionError('unexpected stat')):
            exec(compile(raw, runtime.__file__, 'exec'), namespace)
            self.assertEqual(namespace['main'](['--run']), 2)

    def test_profile_rejects_extra_rights_and_bool_bytes(self):
        for mutate in (lambda p: p.update(execution_ready=True),
                       lambda p: p.update(gpu_capability_issued=True),
                       lambda p: p['module_bindings'][0].update(bytes=True)):
            value = profile(); mutate(value)
            with self.assertRaises(runtime.NumpyRuntimeError):
                runtime.validate_profile(value)

    def test_profile_rejects_missing_reordered_or_duplicate_modules(self):
        changes = (lambda p: p['module_bindings'].pop(),
                   lambda p: p['module_bindings'].reverse(),
                   lambda p: p['module_bindings'].__setitem__(1, p['module_bindings'][0]))
        for mutate in changes:
            value = profile(); mutate(value)
            with self.assertRaises(runtime.NumpyRuntimeError):
                runtime.validate_profile(value)

    def test_dll_has_separate_64mib_cap(self):
        value = profile(); value['library_bindings'][1]['bytes'] = 38168576
        runtime.validate_profile(value)
        value['library_bindings'][1]['bytes'] = (64 << 20) + 1
        with self.assertRaises(runtime.NumpyRuntimeError):
            runtime.validate_profile(value)

    def test_source_module_cap_is_16mib(self):
        value = profile(); value['module_bindings'][0]['bytes'] = (16 << 20) + 1
        with self.assertRaises(runtime.NumpyRuntimeError):
            runtime.validate_profile(value)


class CustodyChecks(Files):
    def test_capture_and_recheck_independent_physical_identities(self):
        snapshot = self.captured()
        self.assertEqual(len(snapshot['files']), 107)
        self.assertTrue(runtime.recheck(snapshot, root=self.root))
        row = snapshot['files'][0]
        self.assertGreater(row['identity']['inode'], 0)
        self.assertEqual(row['identity']['file_type'], stat.S_IFREG)

    def test_changed_source_rejected(self):
        snapshot = self.captured()
        (self.root / runtime.MODULE_PATHS[0]).write_bytes(b'changed fixture\n')
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_same_bytes_replaced_inode_rejected(self):
        snapshot = self.captured()
        path = self.root / runtime.MODULE_PATHS[0]
        replacement = path.with_suffix('.replacement')
        replacement.write_bytes(path.read_bytes())
        os.replace(replacement, path)
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_extra_library_directory_entry_rejected(self):
        snapshot = self.captured()
        (self.root / runtime.LIBS / 'unbound.dll').write_bytes(b'not loadable')
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_changed_library_bytes_rejected(self):
        snapshot = self.captured()
        (self.root / runtime.LIB_PATHS[1]).write_bytes(b'changed-library-fixture')
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_changed_optional_absence_rejected(self):
        snapshot = self.captured()
        (self.root / runtime.OPTIONAL_PATH).write_bytes(b'fixture = True\n')
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_malformed_snapshot_rejected(self):
        snapshot = self.captured()
        snapshot['files'][0]['identity']['inode'] = True
        self.assertFalse(runtime.recheck(snapshot, root=self.root))

    def test_wrong_load_order_rejected(self):
        (self.root / runtime.LIB_PATHS[0]).write_bytes(b'other.dll\n')
        with self.assertRaises(runtime.NumpyRuntimeError):
            self.captured()

    def test_streaming_read_checks_original_budget(self):
        path = self.root / 'bounded.bin'
        path.write_bytes(b'x' * (runtime.CHUNK_BYTES * 2 + 1))
        checks = []
        result, identity, raw = runtime._read(path, maximum=1 << 20,
            check=lambda: checks.append('checked'))
        self.assertEqual(result['bytes'], runtime.CHUNK_BYTES * 2 + 1)
        self.assertEqual(len(checks), 5)
        self.assertIsNone(raw)
        self.assertEqual(identity['size'], result['bytes'])

    def test_budget_failure_preserves_original_object_in_recheck(self):
        snapshot = self.captured()
        original = ValueError('original owner expired')
        def expired():
            raise original
        self.candidate.stop()
        try:
            with self.assertRaises(ValueError) as observed:
                runtime.recheck(snapshot, root=self.root, check=expired)
            self.assertIs(observed.exception, original)
        finally:
            self.candidate.start()

    def test_path_fstat_permission_projection_does_not_break_identity(self):
        info = (self.root / runtime.MODULE_PATHS[0]).stat()
        projected = types.SimpleNamespace(**{key: getattr(info, key) for key in
            ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')},
            st_mode=stat.S_IFREG | 0o222)
        self.assertEqual(runtime._identity(info), runtime._identity(projected))


class LoaderChecks(Files):
    def test_source_compiles_bound_bytes_and_ignores_pyc(self):
        snapshot = self.captured()
        path = self.root / runtime.PACKAGE / '__init__.pyc'
        path.write_bytes(b'invalid bytecode must never run')
        finder, spec = self.source_spec(snapshot)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.__version__, '1.26.4')
        self.assertIsNone(module.__cached__)
        self.assertIs(finder.modules['numpy'], module)

    def test_changed_source_rejected_before_compile(self):
        snapshot = self.captured()
        _, spec = self.source_spec(snapshot)
        (self.root / runtime.PACKAGE / '__init__.py').write_bytes(b'raise AssertionError("must not run")\n')
        module = importlib.util.module_from_spec(spec)
        with self.assertRaises(runtime.NumpyRuntimeError):
            spec.loader.exec_module(module)

    def test_unknown_numpy_and_framework_imports_rejected(self):
        finder, _ = self.source_spec(self.captured())
        for name in ('numpy.unbound', 'torch', 'requests', 'models.any'):
            with self.assertRaises(runtime.NumpyRuntimeError):
                finder.find_spec(name)
        self.assertIsNone(finder.find_spec('json'))

    def test_optional_absence_is_explicit_module_not_found(self):
        finder, _ = self.source_spec(self.captured())
        with self.assertRaises(ModuleNotFoundError) as observed:
            finder.find_spec(runtime.OPTIONAL)
        self.assertEqual(observed.exception.name, runtime.OPTIONAL)

    def test_optional_new_file_cannot_fallback(self):
        finder, _ = self.source_spec(self.captured())
        (self.root / runtime.OPTIONAL_PATH).write_bytes(b'fixture = True\n')
        with self.assertRaises(runtime.NumpyRuntimeError):
            finder.find_spec(runtime.OPTIONAL)

    def extension_spec(self, snapshot, delegate):
        finder = runtime._make_finder(snapshot['profile'], snapshot, self.root)
        with mock.patch('importlib.machinery.ExtensionFileLoader', return_value=delegate):
            spec = finder.find_spec('numpy.random._pcg64')
        return finder, spec

    def test_extension_exact_delegate_observed_without_native_import(self):
        snapshot = self.captured()
        delegate = mock.Mock()
        delegate.create_module.return_value = types.ModuleType('numpy.random._pcg64')
        _, spec = self.extension_spec(snapshot, delegate)
        module = spec.loader.create_module(spec)
        spec.loader.exec_module(module)
        delegate.create_module.assert_called_once_with(spec)
        delegate.exec_module.assert_called_once_with(module)

    def test_extension_changed_before_create_blocks_delegate(self):
        snapshot = self.captured()
        delegate = mock.Mock()
        _, spec = self.extension_spec(snapshot, delegate)
        path = self.root / runtime.PACKAGE / 'random/_pcg64.cp39-win_amd64.pyd'
        path.write_bytes(b'changed extension fixture')
        with self.assertRaises(runtime.NumpyRuntimeError):
            spec.loader.create_module(spec)
        delegate.create_module.assert_not_called()

    def test_extension_changed_during_create_rejected_after_delegate(self):
        snapshot = self.captured()
        delegate = mock.Mock()
        path = self.root / runtime.PACKAGE / 'random/_pcg64.cp39-win_amd64.pyd'
        def changed(spec):
            path.write_bytes(b'changed extension fixture')
            return types.ModuleType('numpy.random._pcg64')
        delegate.create_module.side_effect = changed
        _, spec = self.extension_spec(snapshot, delegate)
        with self.assertRaises(runtime.NumpyRuntimeError):
            spec.loader.create_module(spec)

    def test_extension_changed_during_exec_rejected(self):
        snapshot = self.captured()
        delegate = mock.Mock()
        delegate.create_module.return_value = types.ModuleType('numpy.random._pcg64')
        path = self.root / runtime.PACKAGE / 'random/_pcg64.cp39-win_amd64.pyd'
        delegate.exec_module.side_effect = lambda module: path.write_bytes(b'changed extension fixture')
        _, spec = self.extension_spec(snapshot, delegate)
        module = spec.loader.create_module(spec)
        with self.assertRaises(runtime.NumpyRuntimeError):
            spec.loader.exec_module(module)

    def test_load_rejects_ordinary_worker_before_actual_import(self):
        snapshot = self.captured()
        with mock.patch.object(runtime, '_native_platform', return_value='nt'), \
                mock.patch.object(sys, 'flags', types.SimpleNamespace(isolated=0, no_site=0)), \
                mock.patch('importlib.import_module', side_effect=AssertionError('must not import')):
            with self.assertRaises(runtime.NumpyRuntimeError):
                runtime.load_numpy(snapshot['profile'], snapshot, root=self.root)

    def test_load_rejects_preexisting_numpy_without_provenance(self):
        snapshot = self.captured()
        with mock.patch.object(runtime, '_native_platform', return_value='nt'), \
                mock.patch.object(sys, 'flags', types.SimpleNamespace(isolated=1, no_site=1)), \
                mock.patch.object(sys, 'dont_write_bytecode', True), \
                mock.patch.object(runtime, '_current_modules', return_value={'numpy': object()}), \
                mock.patch('importlib.import_module', side_effect=AssertionError('must not import')):
            with self.assertRaises(runtime.NumpyRuntimeError):
                runtime.load_numpy(snapshot['profile'], snapshot, root=self.root)


if __name__ == '__main__':
    unittest.main()
