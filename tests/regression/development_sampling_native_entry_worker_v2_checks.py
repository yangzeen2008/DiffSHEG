"""Private CPU bootstrap/environment/cleanup fixtures; no successful native mock."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_native_entry_worker_v2 as worker


def environment():
    return dict(SystemRoot='C:/Windows', TEMP='C:/private', DIFFSHEG_E191_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='',
        DIFFSHEG_E191_OUTPUT=str(worker.ROOT / worker.NAMESPACE), DIFFSHEG_E191_SOURCE_CLUSTER_JSON='[]',
        DIFFSHEG_E191_RUNTIME_PROFILE_JSON='{}', DIFFSHEG_E191_DESCRIPTOR_JSON='{}')


class PureWorkerChecks(unittest.TestCase):
    def test_old_e190_environment_cannot_bootstrap_new_worker(self):
        value = {key.replace('E191', 'E190'): item for key, item in environment().items()}
        with mock.patch.object(worker, 'load_supervisor_from_bound_source', side_effect=AssertionError('IO')):
            with self.assertRaises(worker.WorkerError): worker.validate_environment(value)

    def test_new_worker_refuses_old_cpu_native_entry_namespace(self):
        value = environment()
        value['DIFFSHEG_E191_OUTPUT'] = str(worker.ROOT / 'logs/e190_native_entry_capability_20261011/cpu_native_entry_v1')
        with self.assertRaises(worker.WorkerError): worker.validate_environment(value)
        self.assertEqual(worker.NAMESPACE, 'logs/e191_native_close_integration_20261011/cpu_native_entry_v2')

    def test_default_describe_never_bootstraps_or_samples(self):
        with mock.patch.object(worker, 'run_cpu_worker', side_effect=AssertionError('native')), \
             mock.patch.object(worker, 'load_supervisor_from_bound_source', side_effect=AssertionError('read')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(worker.main([]), 0); self.assertEqual(worker.main(['--describe']), 0)
        self.assertIn('DESCRIBE_ONLY_NO_IO', output.getvalue()); self.assertEqual(worker.describe()['native_calls'], 0)

    def test_unknown_cli_never_enters_worker(self):
        with mock.patch.object(worker, 'run_cpu_worker', side_effect=AssertionError('native')):
            self.assertEqual(worker.main(['--gpu-worker']), 2)
        self.assertFalse(worker.describe()['actual_authority'])

    def test_main_reports_failed_worker_without_success_claim(self):
        with mock.patch.object(worker, 'run_cpu_worker', side_effect=worker.WorkerError('private guarded stop')), \
             contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(worker.main(['--cpu-worker']), 2)
        self.assertIn('private guarded stop', error.getvalue())

    def test_minimal_environment_returns_separate_candidate_metadata_only(self):
        sources, profile, descriptor = worker.validate_environment(environment())
        self.assertEqual(sources, []); self.assertEqual(profile, {}); self.assertEqual(descriptor, {})
        self.assertFalse(worker.describe()['gpu_capability_issued'])

    def test_environment_rejects_python_override_and_unowned_variables(self):
        for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', '__PYVENV_LAUNCHER__', 'PATH', 'SECRET'):
            value = environment(); value[key] = 'unowned'
            with self.assertRaises(worker.WorkerError): worker.validate_environment(value)
        self.assertNotIn('SECRET', environment())

    def test_environment_rejects_ambiguous_case_alias_and_nonstring(self):
        value = environment(); value['systemroot'] = 'C:/other'
        with self.assertRaises(worker.WorkerError): worker.validate_environment(value)
        value = environment(); value['TEMP'] = 1
        with self.assertRaises(worker.WorkerError): worker.validate_environment(value)

    def test_environment_requires_hidden_devices_explicit_cpu_and_fixed_namespace(self):
        for key, bad in (('CUDA_VISIBLE_DEVICES', '0'), ('DIFFSHEG_E191_CPU_ONLY', 'true'), ('DIFFSHEG_E191_OUTPUT', 'C:/other')):
            value = environment(); value[key] = bad
            with self.assertRaises(worker.WorkerError): worker.validate_environment(value)
        self.assertEqual(environment()['DIFFSHEG_E191_CPU_ONLY'], '1')

    def test_metadata_duplicate_nonfinite_empty_and_oversize_are_rejected(self):
        for value in ('{"x":1,"x":2}', '{"x":NaN}', '', 'x' * (16 << 10)):
            with self.assertRaises(worker.WorkerError): worker.strict_metadata(value)
        self.assertEqual(worker.strict_metadata('{"x":false}'), {'x': False})

    def test_candidate_metadata_types_are_not_interchangeable(self):
        value = environment(); value['DIFFSHEG_E191_SOURCE_CLUSTER_JSON'] = '{}'
        with self.assertRaises(worker.WorkerError): worker.validate_environment(value)
        value = environment(); value['DIFFSHEG_E191_DESCRIPTOR_JSON'] = '[]'
        with self.assertRaises(worker.WorkerError): worker.validate_environment(value)

    def test_run_rejects_nonisolated_flags_before_any_source_or_native_read(self):
        flags = types.SimpleNamespace(isolated=0, no_site=0, ignore_environment=0, dont_write_bytecode=1)
        with mock.patch.object(worker.sys, 'flags', flags), \
             mock.patch.object(worker, 'load_supervisor_from_bound_source', side_effect=AssertionError('source')):
            with self.assertRaises(worker.WorkerError): worker.run_cpu_worker(environment())
        self.assertEqual(flags.isolated, 0)

    def test_inference_and_remote_imports_are_blocked(self):
        guard = worker._NoInference()
        for name in ('torch', 'numpy.core', 'models.sample', 'datasets', 'pynvml', 'nvidia', 'requests', 'paramiko', 'cv2'):
            with self.assertRaises(worker.WorkerError): guard.find_spec(name)
        self.assertIsNone(guard.find_spec('json'))

    def test_unregistered_source_binding_is_rejected_before_file_open(self):
        for rows in ([], [{'path': 'other.py'}], [{'path': worker.SUPERVISOR_PATH, 'bytes': True, 'sha256': '0' * 64}]):
            with mock.patch.object(Path, 'open', side_effect=AssertionError('file')):
                with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertFalse(worker.describe()['gpu_capability_issued'])

    def test_duplicate_supervisor_binding_is_rejected_before_file_open(self):
        row = dict(path=worker.SUPERVISOR_PATH, bytes=3, sha256='0' * 64)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('file')):
            with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source([row, copy.deepcopy(row)])
        self.assertEqual(len([row, copy.deepcopy(row)]), 2)

    def test_cleanup_calls_original_token_exactly_once(self):
        token = object(); receipt = {'duplicate_handle_closed': True}
        native = types.SimpleNamespace(close_cpu_custody=mock.Mock(return_value=receipt))
        self.assertIs(worker.close_worker_custody(native, token), receipt)
        native.close_cpu_custody.assert_called_once_with(token)

    def test_cleanup_none_never_closes_untrusted_integer_handle(self):
        native = types.SimpleNamespace(close_cpu_custody=mock.Mock(side_effect=AssertionError('close')))
        self.assertIsNone(worker.close_worker_custody(native, None)); native.close_cpu_custody.assert_not_called()

    def test_close_failure_without_primary_remains_original_exception(self):
        class CloseStop(BaseException): pass
        close_error = CloseStop('private native-close failure')
        native = types.SimpleNamespace(close_cpu_custody=mock.Mock(side_effect=close_error))
        with self.assertRaises(CloseStop) as found: worker.close_worker_custody(native, object())
        self.assertIs(found.exception, close_error); self.assertEqual(native.close_cpu_custody.call_count, 1)

    def test_close_failure_preserves_original_primary_identity(self):
        class PrimaryStop(BaseException): pass
        primary = PrimaryStop('original budget stop'); close_error = OSError('secondary close failure')
        native = types.SimpleNamespace(close_cpu_custody=mock.Mock(side_effect=close_error))
        self.assertIsNone(worker.close_worker_custody(native, object(), primary=primary))
        self.assertEqual(str(primary), 'original budget stop')
        self.assertEqual(primary.native_worker_close_failure, {'type': 'OSError', 'message': 'secondary close failure'})
        self.assertEqual(native.close_cpu_custody.call_count, 1)

    def test_finally_close_failure_cannot_replace_original_runtime_exception(self):
        primary = RuntimeError('original entry failure'); captured = None
        native = types.SimpleNamespace(close_cpu_custody=mock.Mock(side_effect=OSError('secondary close failure')))
        with self.assertRaises(RuntimeError) as found:
            try:
                raise primary
            except BaseException as error:
                captured = error
                raise
            finally:
                worker.close_worker_custody(native, object(), primary=captured)
        self.assertIs(found.exception, primary)
        self.assertEqual(found.exception.native_worker_close_failure['type'], 'OSError')


class PrivateSourceCompilerChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='e191_private_worker_'); self.root = Path(self.temp.name)
        self.root_patch = mock.patch.object(worker, 'ROOT', self.root); self.root_patch.start()
        self.modules_patch = mock.patch.dict(sys.modules); self.modules_patch.start()
        self.name = worker.SUPERVISOR_PATH[:-3].replace('/', '.')
        sys.modules.pop(self.name, None)
        package = types.ModuleType('assets'); package.__path__ = [str(self.root / 'assets')]; sys.modules['assets'] = package
        self.path = self.root / worker.SUPERVISOR_PATH; self.path.parent.mkdir(parents=True)

    def tearDown(self):
        self.modules_patch.stop(); self.root_patch.stop(); self.temp.cleanup()

    def source(self, raw=b'PRIVATE_CPU_FIXTURE = 7\n'):
        self.path.write_bytes(raw)
        return [dict(path=worker.SUPERVISOR_PATH, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())]

    def test_bound_source_compiles_canonical_cpu_module_without_bytecode(self):
        module = worker.load_supervisor_from_bound_source(self.source())
        self.assertIs(sys.modules[self.name], module); self.assertEqual(module.PRIVATE_CPU_FIXTURE, 7)
        self.assertEqual(module.__file__, str(self.path)); self.assertIsNone(module.__cached__)
        self.assertFalse(list(self.path.parent.glob('__pycache__/*')))

    def test_source_hash_and_size_mismatch_never_register_module(self):
        rows = self.source(); rows[0]['sha256'] = '0' * 64
        with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)
        rows = self.source(); rows[0]['bytes'] += 1
        with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)

    def test_existing_canonical_registry_cannot_be_reissued(self):
        rows = self.source(); first = worker.load_supervisor_from_bound_source(rows)
        with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertIs(sys.modules[self.name], first)

    def test_failed_compilation_unregisters_original_module(self):
        rows = self.source(b'raise ValueError("private compile failure")\n')
        with self.assertRaisesRegex(ValueError, 'private compile failure'): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)

    def test_original_open_handle_inode_mutation_is_rejected(self):
        rows = self.source(); original = os.fstat
        def changed(fd):
            info = original(fd); values = list(info); values[1] += 1; return os.stat_result(values)
        with mock.patch.object(worker.os, 'fstat', side_effect=changed):
            with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)

    def test_same_byte_source_path_replacement_during_read_is_rejected(self):
        rows = self.source(); original = os.fstat; count = 0
        def changed(fd):
            nonlocal count
            info = original(fd); count += 1
            if count == 2:
                replacement = self.path.with_suffix('.replacement'); replacement.write_bytes(self.path.read_bytes())
                os.replace(replacement, self.path)
            return info
        with mock.patch.object(worker.os, 'fstat', side_effect=changed):
            with self.assertRaises((worker.WorkerError, PermissionError)): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)

    def test_source_reparse_ancestry_rejects_before_source_open(self):
        rows = self.source(); original = Path.lstat
        def reparse(path):
            info = original(path)
            if path == self.path.parent: return types.SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info
        with mock.patch.object(Path, 'lstat', reparse), mock.patch.object(Path, 'open', side_effect=AssertionError('source')):
            with self.assertRaises(worker.WorkerError): worker.load_supervisor_from_bound_source(rows)
        self.assertNotIn(self.name, sys.modules)


if __name__ == '__main__':
    raise SystemExit(2)  # Only the separately frozen root CPU runner executes.
