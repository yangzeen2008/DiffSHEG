"""Pure/file-only CPU runtime refusal controls; never load psutil or native DLLs."""
from pathlib import Path
import builtins
import contextlib
import copy
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_cpu_runtime_v1 as runtime


def binding(path, raw=b'bound fixture bytes'):
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def profile(base=None):
    base = Path(base) if base is not None else ROOT / 'cpu-runtime-fixture' / 'python.exe'
    return dict(schema=runtime.SCHEMA, fixture_only=True, execution_ready=False,
        base_executable=str(base), base_version=[3, 9, 13], launch_flags=['-I', '-S', '-B'],
        worker_creation_flags=12, child_creation_flags=8,
        venv_config_binding=binding(runtime.CONFIG_PATH),
        psutil_bindings=[binding(path) for path in sorted(runtime.MODULE_FILES.values())],
        image_bindings=[binding(path) for path in sorted([str(base), str(base.parent / 'python39.dll')])])


def create_fixture(root):
    value = profile(root / 'base' / 'python.exe')
    base = Path(value['base_executable'])
    config = '\n'.join(['home = ' + str(base.parent), 'implementation = CPython',
        'version_info = 3.9.13.final.0', 'include-system-site-packages = false',
        'base-prefix = ' + str(base.parent), 'base-exec-prefix = ' + str(base.parent),
        'base-executable = ' + str(base), 'virtualenv = 20.31.2', '']).encode('utf8')
    value['venv_config_binding'] = binding(runtime.CONFIG_PATH, config)
    payloads = {runtime.CONFIG_PATH: config}
    for row in value['psutil_bindings']:
        raw = b'VALUE = 731\n' if row['path'].endswith('.py') else b'CPU fake extension never loaded'
        row.update(binding(row['path'], raw)); payloads[row['path']] = raw
    for row in value['image_bindings']:
        raw = b'CPU fake image never loaded'
        row.update(binding(row['path'], raw)); payloads[row['path']] = raw
    for path, raw in payloads.items():
        target = Path(path) if Path(path).is_absolute() else root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return value


class RuntimeChecks(unittest.TestCase):
    def test_default_describe_has_no_file_import_native_or_process_entry(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split('.')[0] in ('psutil', 'ctypes', 'subprocess', 'torch', 'numpy', 'models'):
                raise AssertionError('Forbidden heavy import')
            return original(name, *args, **kwargs)
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=guarded), \
            mock.patch.object(Path, 'open', side_effect=AssertionError('File read')), \
            contextlib.redirect_stdout(output):
            self.assertEqual(runtime.main(['--describe']), 0)
        row = json.loads(output.getvalue())
        self.assertEqual((row['native_calls'], row['process_launches'], row['model_calls']), (0, 0, 0))
        self.assertFalse(row['execution_ready']); self.assertFalse(row['actual_authority'])
        self.assertFalse(row['standard_library_closure_claimed'])

    def test_unknown_cli_arguments_cannot_enter_runtime(self):
        for args in (['--execute'], ['--load'], ['--describe', '--load']):
            with mock.patch.object(runtime, 'capture_runtime', side_effect=AssertionError('Capture')) as capture:
                self.assertEqual(runtime.main(args), 2); capture.assert_not_called()

    def test_profile_validation_pure_deepcopy_and_no_runtime_file_access(self):
        value = profile()
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Read')), \
            mock.patch.object(Path, 'stat', side_effect=AssertionError('Stat')):
            result = runtime.validate_profile(value)
        result['base_version'][0] = 100
        self.assertEqual(value['base_version'], [3, 9, 13])

    def test_profile_closed_and_fixture_authority_required(self):
        variants = []
        value = profile(); value['extra'] = 0; variants.append(value)
        value = profile(); del value['base_version']; variants.append(value)
        for key, bad in (('fixture_only', 1), ('fixture_only', False), ('execution_ready', 0),
            ('execution_ready', True), ('schema', 'old_schema')):
            value = profile(); value[key] = bad; variants.append(value)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_profile(value)

    def test_exact_version_flags_and_typed_creation_flags(self):
        for key, bad in (('base_version', [True, 9, 13]), ('base_version', [3, 9, 14]),
            ('base_version', (3, 9, 13)), ('launch_flags', ['-S', '-I', '-B']),
            ('launch_flags', ['-I', '-S']), ('worker_creation_flags', True),
            ('worker_creation_flags', 0x08000004), ('child_creation_flags', 0),
            ('child_creation_flags', 0x01000008)):
            value = profile(); value[key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_profile(value)

    def test_base_image_and_adjacent_dll_are_exact(self):
        for bad in ('python.exe', str(ROOT / 'other.exe'), str(ROOT / 'x' / '..' / 'python.exe')):
            value = profile(); value['base_executable'] = bad
            with self.subTest(bad=bad), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_profile(value)
        value = profile(); value['image_bindings'][0]['path'] = str(ROOT / 'other' / 'python.exe')
        with self.assertRaises(runtime.RuntimeContractError): runtime.validate_profile(value)

    def test_binding_bytes_digest_and_closed_fields_fail_closed(self):
        for key, bad in (('bytes', 0), ('bytes', True), ('bytes', 1024 * 1024 + 1),
            ('sha256', 'A' * 64), ('sha256', 'f' * 63), ('path', '../psutil.py')):
            value = profile(); value['psutil_bindings'][0][key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_profile(value)
        value = profile(); value['psutil_bindings'][0]['extra'] = 1
        with self.assertRaises(runtime.RuntimeContractError): runtime.validate_profile(value)
        value = profile(); value['image_bindings'][0]['bytes'] = 16 * 1024 * 1024 + 1
        with self.assertRaises(runtime.RuntimeContractError): runtime.validate_profile(value)

    def test_exact_five_windows_modules_sorted_without_unknown_or_duplicate_files(self):
        for operation in ('reverse', 'duplicate', 'extra', 'missing'):
            value = profile()
            if operation == 'reverse': value['psutil_bindings'].reverse()
            elif operation == 'duplicate': value['psutil_bindings'][1] = copy.deepcopy(value['psutil_bindings'][0])
            elif operation == 'extra': value['psutil_bindings'].append(binding(runtime.PACKAGE_PATH + '/_pslinux.py'))
            else: value['psutil_bindings'].pop()
            with self.subTest(operation=operation), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_profile(value)

    def test_capture_eight_original_runtime_files_without_image_or_package_import(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root)
            with mock.patch.object(runtime, '_make_finder', side_effect=AssertionError('Load')):
                captured = runtime.capture_runtime(value, root)
            self.assertEqual(set(captured), {'schema', 'profile', 'files'})
            self.assertEqual(len(captured['files']), 8)
            self.assertEqual([row['path'] for row in captured['files']], sorted(row['path'] for row in captured['files']))
            self.assertTrue(runtime.recheck_runtime(captured, root))
            self.assertTrue(all(set(row) == {'binding', 'path', 'device', 'inode', 'size', 'mtime_ns'} for row in captured['files']))

    def test_config_base_version_systemsite_and_duplicate_keys_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root)
            raw = (root / runtime.CONFIG_PATH).read_bytes()
            for changed in (raw.replace(b'3.9.13', b'3.9.14'), raw.replace(b'= false', b'= true'),
                raw + b'home = duplicate\n', raw.replace(b'CPython', b'PyPy'), b'\xff'):
                candidate = copy.deepcopy(value)
                candidate['venv_config_binding'] = binding(runtime.CONFIG_PATH, changed)
                (root / runtime.CONFIG_PATH).write_bytes(changed)
                with self.subTest(changed=changed[:24]), self.assertRaises(runtime.RuntimeContractError):
                    runtime.capture_runtime(candidate, root)

    def test_source_hash_drift_and_missing_file_refuse_original_snapshot(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            target = root / runtime.MODULE_FILES['psutil._common']
            target.write_bytes(b'VALUE = 732\n')
            self.assertFalse(runtime.recheck_runtime(captured, root))
            target.unlink()
            self.assertFalse(runtime.recheck_runtime(captured, root))

    def test_snapshot_identity_change_rejected_even_if_binding_is_same(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            for key in ('device', 'inode', 'mtime_ns'):
                changed = copy.deepcopy(captured); changed['files'][0][key] += 1
                self.assertFalse(runtime.recheck_runtime(changed, root))

    def test_malformed_snapshot_zero_identity_unknown_and_reordered_entries_refused(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            variants = [None, {'schema': runtime.SNAPSHOT_SCHEMA}]
            candidate = copy.deepcopy(captured); candidate['files'][0]['inode'] = 0; variants.append(candidate)
            candidate = copy.deepcopy(captured); candidate['files'][0]['size'] = True; variants.append(candidate)
            candidate = copy.deepcopy(captured); candidate['files'][0]['unknown'] = 1; variants.append(candidate)
            candidate = copy.deepcopy(captured); candidate['files'].reverse(); variants.append(candidate)
            for candidate in variants:
                self.assertFalse(runtime.recheck_runtime(candidate, root))

    def test_runtime_capture_rejects_zero_length_and_wrong_hash(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root)
            target = root / runtime.MODULE_FILES['psutil._common']; target.write_bytes(b'')
            with self.assertRaises(runtime.RuntimeContractError): runtime.capture_runtime(value, root)

    def test_source_loader_compiles_verified_bytes_and_ignores_existing_bytecode(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            cache = root / runtime.PACKAGE_PATH / '__pycache__' / '_common.cpython-39.pyc'
            cache.parent.mkdir(); cache.write_bytes(b'Unbound stale bytecode must never be read')
            finder = runtime._make_finder(value, captured, root)
            spec = finder.find_spec('psutil._common'); module = importlib.util.module_from_spec(spec)
            original = Path.open
            def reject_cache(path, *args, **kwargs):
                if path.suffix == '.pyc': raise AssertionError('Bytecode read')
                return original(path, *args, **kwargs)
            with mock.patch.object(Path, 'open', new=reject_cache), \
                mock.patch.object(importlib.machinery.SourceFileLoader, 'get_code', side_effect=AssertionError('Ordinary loader')):
                spec.loader.exec_module(module)
            self.assertEqual(module.VALUE, 731); self.assertIsNone(module.__cached__)
            self.assertEqual(module.__file__, str(root / runtime.MODULE_FILES['psutil._common']))

    def test_source_loader_drift_refused_before_compilation(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            finder = runtime._make_finder(value, captured, root)
            spec = finder.find_spec('psutil._common'); module = importlib.util.module_from_spec(spec)
            (root / runtime.MODULE_FILES['psutil._common']).write_bytes(b'VALUE = 732\n')
            with self.assertRaises(runtime.RuntimeContractError): spec.loader.exec_module(module)
            self.assertFalse(hasattr(module, 'VALUE'))

    def test_finder_rejects_unknown_psutil_module_and_leaves_other_imports_alone(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            finder = runtime._make_finder(value, captured, root)
            self.assertIsNone(finder.find_spec('json'))
            for name in ('psutil._pslinux', 'psutil.tests', 'psutil.arbitrary'):
                with self.assertRaises(runtime.RuntimeContractError): finder.find_spec(name)

    def test_native_extension_spec_has_exact_path_without_loading_native(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            finder = runtime._make_finder(value, captured, root)
            with mock.patch.object(importlib.machinery.ExtensionFileLoader, 'create_module', side_effect=AssertionError('Native load')) as load:
                spec = finder.find_spec('psutil._psutil_windows')
            load.assert_not_called()
            self.assertEqual(spec.origin, str(root / runtime.MODULE_FILES['psutil._psutil_windows']))

    def test_preexisting_psutil_with_forged_profile_attribute_cannot_gain_provenance(self):
        with tempfile.TemporaryDirectory(prefix='e187-runtime-control-') as temp:
            root = Path(temp).absolute(); value = create_fixture(root); captured = runtime.capture_runtime(value, root)
            fake = types.ModuleType('psutil'); fake.__diffsheg_runtime_profile_sha256__ = runtime.profile_sha256(value)
            with mock.patch.dict(sys.modules, {'psutil': fake}), \
                mock.patch.object(runtime, '_native_platform', return_value='nt'), \
                mock.patch.object(runtime, '_make_finder', side_effect=AssertionError('Load')) as load:
                with self.assertRaises(runtime.RuntimeContractError): runtime.load_psutil(value, captured, root)
            load.assert_not_called()

    def test_nonwindows_platform_refuses_before_file_custody_or_native_load(self):
        with mock.patch.object(runtime, '_native_platform', return_value='posix'), \
            mock.patch.object(runtime, 'recheck_runtime', side_effect=AssertionError('Read')) as read:
            with self.assertRaises(runtime.RuntimeContractError): runtime.load_psutil(profile(), {}, ROOT)
        read.assert_not_called()

    def test_receipt_profile_canonical_sha_and_exact_sorted_five_modules(self):
        value = profile(); receipt = runtime._receipt(value, ROOT)
        expected = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()
        self.assertEqual(receipt['profile'], expected)
        self.assertEqual([row['name'] for row in receipt['modules']], sorted(runtime.MODULE_FILES))
        self.assertTrue(receipt['source_bytecode_cache_bypassed']); self.assertTrue(receipt['native_extension_exact_path'])
        self.assertFalse(receipt['actual_authority'])

    def test_sanitize_environment_removes_redirector_and_python_injection_preserves_fixture(self):
        original = {'PYTHONPATH': 'untrusted', 'PythonHome': 'untrusted', 'PYTHONSTARTUP': 'untrusted',
            '__PYVENV_LAUNCHER__': 'redirector.exe', 'VIRTUAL_ENV': 'other', 'CUDA_VISIBLE_DEVICES': '',
            'DIFFSHEG_FULL_FIXTURE_ONLY': '1', 'PATH': 'ordinary'}
        result = runtime.sanitize_environment(original)
        self.assertEqual(result, {'CUDA_VISIBLE_DEVICES': '', 'DIFFSHEG_FULL_FIXTURE_ONLY': '1', 'PATH': 'ordinary'})
        self.assertIn('PYTHONPATH', original)

    def test_sanitize_environment_rejects_nonstring_nul_and_ambiguous_names(self):
        for bad in (None, {'x': 1}, {1: 'x'}, {'x': '\x00'}, {'': 'x'}, {'x=y': 'x'}, {'PATH': 'one', 'Path': 'two'}):
            with self.subTest(bad=bad), self.assertRaises(runtime.RuntimeContractError): runtime.sanitize_environment(bad)

    def test_actual_isolated_flags_executable_base_and_version_must_all_match(self):
        value = profile()
        valid = types.SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=1)
        with mock.patch.object(sys, 'flags', valid), mock.patch.object(sys, 'executable', value['base_executable']), \
            mock.patch.object(sys, '_base_executable', value['base_executable'], create=True), \
            mock.patch.object(sys, 'version_info', (3, 9, 13, 'final', 0)):
            self.assertEqual(runtime.validate_isolated_worker(value), value)
            for field in ('isolated', 'no_site', 'dont_write_bytecode'):
                changed = types.SimpleNamespace(**vars(valid)); setattr(changed, field, 0)
                with mock.patch.object(sys, 'flags', changed), self.assertRaises(runtime.RuntimeContractError):
                    runtime.validate_isolated_worker(value)
            with mock.patch.object(sys, 'executable', str(ROOT / '.venv' / 'Scripts' / 'python.exe')), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_isolated_worker(value)
            with mock.patch.object(sys, '_base_executable', str(ROOT / 'other' / 'python.exe')), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_isolated_worker(value)
            with mock.patch.object(sys, 'version_info', (3, 9, 14)), self.assertRaises(runtime.RuntimeContractError):
                runtime.validate_isolated_worker(value)


if __name__ == '__main__':
    unittest.main()
