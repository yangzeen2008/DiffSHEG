"""Focused CPU parent/source controls; fakes confer no native or GPU authority.

These tests use small temporary text files and fake original process objects.
They do not launch a worker, call Windows APIs, decode scientific arrays, or
retry a consumed native attempt.
"""
import builtins
import contextlib
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_native_reference_support_v1 as support
from assets import development_sampling_native_reference_parent_v1 as parent


def source_row(path='assets/bound_cpu_v1.py'):
    return dict(binding=dict(path=path, bytes=9, sha256='a' * 64),
                identity=dict(device=1, inode=2, size=9, mtime_ns=3, ctime_ns=4))


class FakeProcess:
    def __init__(self, events, *, code=None, failures=None):
        self.events, self.returncode = events, code
        self.failures = {} if failures is None else failures
        self.calls = dict(poll=0, kill=0, wait=0)

    def _call(self, name):
        self.events.append(name)
        self.calls[name] += 1
        if name in self.failures:
            raise self.failures[name]

    def poll(self):
        self._call('poll')
        return self.returncode

    def kill(self):
        self._call('kill')

    def wait(self, timeout):
        self._call('wait')
        if not 0 <= timeout <= 2:
            raise AssertionError('Cleanup retains its shared bounded wait')
        self.wait_timeout = timeout
        self.returncode = 2 if self.returncode is None else self.returncode
        return self.returncode


class FakeJob:
    def __init__(self, events, failures=None):
        self.events = events
        self.failures = {} if failures is None else failures
        self.calls = dict(stop=0, members=0, job_close=0)

    def _call(self, name):
        self.events.append(name)
        self.calls[name] += 1
        if name in self.failures:
            raise self.failures[name]

    def hard_stop(self):
        self._call('stop')

    def members(self):
        self._call('members')
        return {}

    def close(self):
        self._call('job_close')
        return dict(close_handle_checked=True)


class NativeReferenceParentChecks(unittest.TestCase):
    def test_default_import_and_describe_do_no_file_native_or_framework_work(self):
        sources = [(path, path.read_bytes()) for path in (
            ROOT / 'assets/development_sampling_native_reference_support_v1.py',
            ROOT / 'assets/development_sampling_native_reference_parent_v1.py')]
        original_import = builtins.__import__
        def checked_import(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'psutil', 'ctypes', 'models', 'datasets', 'paramiko'):
                raise AssertionError('Forbidden default framework/native import')
            return original_import(name, *args, **kwargs)
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked_import), \
             mock.patch.object(builtins, 'open', side_effect=AssertionError('No default file IO')), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('No default Path IO')), \
             mock.patch.object(Path, 'stat', side_effect=AssertionError('No default file stat')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No default ancestry IO')), \
             mock.patch.object(subprocess, 'Popen', side_effect=AssertionError('No default process')), \
             contextlib.redirect_stdout(output):
            for path, raw in sources:
                namespace = {'__name__': 'cpu_default_import', '__file__': str(path)}
                exec(compile(raw, str(path), 'exec'), namespace)
                if 'main' in namespace:
                    self.assertEqual(namespace['main']([]), 0)
        described = json.loads(output.getvalue())
        self.assertEqual(described['status'], 'DESCRIBE_ONLY_NO_IO')
        self.assertIs(described['cpu_only'], True)
        self.assertIs(described['gpu_capability_issued'], False)
        self.assertIs(described['real_execution_admitted'], False)

    def test_invalid_cli_and_nonwindows_entry_refuse_before_bootstrap(self):
        with mock.patch.object(parent, '_bootstrap', side_effect=AssertionError('Must not bootstrap')), \
             mock.patch.object(parent.os, 'name', 'posix'):
            for args in (['--unknown'], ['--cpu-parent', '--cpu-parent'], ['--cpu-worker']):
                self.assertEqual(parent.main(args), 2)
            with self.assertRaisesRegex(ValueError, 'isolated no-site Windows'):
                parent.run_parent()

    def test_source_metadata_requires_exact_integer_fields_and_closed_rows(self):
        base = source_row()
        for section, key in (('binding', 'bytes'), ('identity', 'device'), ('identity', 'inode'),
                             ('identity', 'size'), ('identity', 'mtime_ns'), ('identity', 'ctime_ns')):
            for bad in (True, 0, -1, 9.0):
                row = copy.deepcopy(base)
                row[section][key] = bad
                with self.assertRaises(support.ReferenceError):
                    support.validate_sources([row])
        for section in (None, 'binding', 'identity'):
            row = copy.deepcopy(base)
            (row if section is None else row[section])['extra'] = 1
            with self.assertRaises(support.ReferenceError):
                support.validate_sources([row])

    def test_source_paths_hashes_order_and_duplicates_are_rejected(self):
        for bad in (False, '../file.py', 'assets//file.py', 'assets/./file.py',
                    '/file.py', 'C:/file.py', 'assets\\file.py'):
            with self.assertRaises(support.ReferenceError):
                support.validate_sources([source_row(bad)])
        for bad in ('A' * 64, 'a' * 63, 'g' * 64):
            row = source_row()
            row['binding']['sha256'] = bad
            with self.assertRaises(support.ReferenceError):
                support.validate_sources([row])
        a, b = source_row('assets/a.py'), source_row('assets/b.py')
        for rows in ([a, a], [b, a], []):
            with self.assertRaises(support.ReferenceError):
                support.validate_sources(rows)

    def test_source_capture_and_recheck_use_original_raw_file_and_callback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'assets').mkdir()
            raw = b'value=17\n'
            (root / 'assets/bound_cpu_v1.py').write_bytes(raw)
            checks = []
            with mock.patch.object(support, 'ROOT', root):
                rows = support.capture_sources(['assets/bound_cpu_v1.py'], check=lambda: checks.append('capture'))
                self.assertEqual(rows[0]['binding']['sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(support.read_source(rows[0]), raw)
                self.assertIs(support.recheck_sources(rows, check=lambda: checks.append('recheck')), True)
            self.assertEqual(checks, ['capture', 'recheck'])

    def test_byte_identical_replacement_is_not_the_captured_source_inode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'assets').mkdir()
            source = root / 'assets/bound_cpu_v1.py'
            source.write_bytes(b'value=17\n')
            with mock.patch.object(support, 'ROOT', root):
                rows = support.capture_sources(['assets/bound_cpu_v1.py'])
                replacement = root / 'replacement.py'
                replacement.write_bytes(source.read_bytes())
                os.replace(str(replacement), str(source))
                self.assertNotEqual(source.stat().st_ino, rows[0]['identity']['inode'])
                with self.assertRaisesRegex(support.ReferenceError, 'Captured original source inode'):
                    support.read_source(rows[0])

    def test_metadata_read_rejects_duplicate_nonfinite_and_oversized_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'metadata.json'
            for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}'):
                path.write_bytes(raw)
                with self.assertRaises(support.ReferenceError):
                    support.read_json(path)
            path.write_bytes(b'{"a":1e400}')
            with self.assertRaises(ValueError):
                support.read_json(path)
            path.write_bytes(b'{"value":17}')
            with self.assertRaisesRegex(support.ReferenceError, 'Bounded metadata file'):
                support.read_json(path, max_bytes=4)
            with mock.patch.object(Path, 'open', side_effect=AssertionError('Oversized bootstrap must refuse before read')):
                with self.assertRaisesRegex(ValueError, 'before allocation'):
                    parent._bootstrap_read(path, 4)
            raw, captured = parent._bootstrap_read(path, 2 << 20)
            self.assertEqual(raw, b'{"value":17}')
            self.assertEqual(captured, support.identity(path.stat()))
            self.assertEqual(support.read_json(path), {'value': 17})

    def test_publication_is_exclusive_and_finite_with_exact_raw_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'publication.json'
            value = dict(cpu_only=True, value=17)
            receipt = support.publish(path, value)
            original = path.read_bytes()
            self.assertEqual(receipt, dict(bytes=len(original), sha256=hashlib.sha256(original).hexdigest()))
            with self.assertRaises(FileExistsError):
                support.publish(path, value)
            self.assertEqual(path.read_bytes(), original)
            invalid = Path(directory) / 'nonfinite.json'
            with self.assertRaises(ValueError):
                support.publish(invalid, dict(value=float('nan')))
            self.assertFalse(invalid.exists())

    def test_recursive_export_counts_pending_and_only_pending_may_disappear(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / 'nested'
            nested.mkdir()
            final, pending = nested / 'final.json', nested / 'window.pending.npz'
            final.write_bytes(b'123')
            pending.write_bytes(b'45678')
            self.assertEqual(support.export_bytes(root), 8)
            original_plain = support.plain
            def vanished_pending(path, directory=False):
                if Path(path) == pending:
                    raise FileNotFoundError('Pending publication renamed')
                return original_plain(path, directory=directory)
            with mock.patch.object(support, 'plain', side_effect=vanished_pending):
                self.assertEqual(support.export_bytes(root), 3)
            def vanished_final(path, directory=False):
                if Path(path) == final:
                    raise FileNotFoundError('Unexpected final publication removed')
                return original_plain(path, directory=directory)
            with mock.patch.object(support, 'plain', side_effect=vanished_final):
                with self.assertRaisesRegex(support.ReferenceError, 'Only journal pending'):
                    support.export_bytes(root)

    def test_export_reparse_directory_is_rejected_before_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            linked = root / 'linked'
            linked.mkdir()
            original_lstat = Path.lstat
            def lstat(path):
                if path == linked:
                    return types.SimpleNamespace(st_file_attributes=0x400)
                return original_lstat(path)
            with mock.patch.object(Path, 'lstat', lstat):
                with self.assertRaisesRegex(support.ReferenceError, 'without reparse'):
                    support.export_bytes(root)

    def test_source_finder_loads_only_bound_cpu_project_source_and_restores_globals(self):
        def project_name(name):
            return name.split('.')[0] in ('assets', 'utils')
        saved_packages = {name: value for name, value in list(sys.modules.items()) if project_name(name)}
        saved_meta = list(sys.meta_path)
        try:
            for name in saved_packages:
                del sys.modules[name]
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'assets').mkdir()
                (root / 'assets/bound_cpu_v1.py').write_bytes(b'value=17\n')
                with mock.patch.object(support, 'ROOT', root):
                    rows = support.capture_sources(['assets/bound_cpu_v1.py'])
                    finder = support.install_source_finder(rows)
                    loaded = importlib.import_module('assets.bound_cpu_v1')
                    self.assertEqual(loaded.value, 17)
                    self.assertIs(finder.owned_modules['assets.bound_cpu_v1'], loaded)
                    self.assertEqual(sys.modules['assets'].__path__, [])
                    for name in ('assets.unbound_cpu_v1', 'utils.unbound_cpu_v1', 'torch', 'models.cpu'):
                        with self.assertRaises(support.ReferenceError):
                            finder.find_spec(name)
                    self.assertIsNone(finder.find_spec('numpy'))
        finally:
            sys.meta_path[:] = saved_meta
            for name in list(sys.modules):
                if project_name(name):
                    del sys.modules[name]
            sys.modules.update(saved_packages)
        self.assertIs(sys.modules['assets.development_sampling_native_reference_support_v1'], support)

    def test_cleanup_success_closes_exact_original_objects_once(self):
        events, errors = [], []
        process, job = FakeProcess(events), FakeJob(events)
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        facts = support.cleanup_original(process, job, close, lambda stage, error: errors.append((stage, error)))
        self.assertEqual(events, ['stop', 'poll', 'kill', 'wait', 'popen_close', 'members', 'job_close'])
        self.assertEqual(process.calls, dict(poll=1, kill=1, wait=1))
        self.assertEqual(job.calls, dict(stop=1, members=1, job_close=1))
        self.assertEqual(errors, [])
        self.assertIs(facts['job_empty'], True)
        self.assertIs(facts['popen_close']['physical_handle_closed'], True)

    def test_cleanup_stop_query_poll_wait_errors_preserve_first_and_finish_close(self):
        events = []
        primary = ValueError('Original owner clock expired before cleanup')
        failures = [OSError('Job stop failed'), OSError('Popen poll failed'),
                    TimeoutError('Original wait failed'), OSError('Job query failed')]
        errors = [('parent_execution', primary)]
        process = FakeProcess(events, failures=dict(poll=failures[1], wait=failures[2]))
        job = FakeJob(events, failures=dict(stop=failures[0], members=failures[3]))
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        facts = support.cleanup_original(process, job, close, lambda stage, error: errors.append((stage, error)))
        self.assertIs(errors[0][1], primary)
        self.assertEqual([stage for stage, unused in errors[1:]],
                         ['job_hard_stop', 'original_popen_poll', 'original_popen_wait', 'job_empty_query'])
        self.assertEqual([error for unused, error in errors[1:]], failures)
        self.assertEqual(events, ['stop', 'poll', 'kill', 'wait', 'popen_close', 'members', 'job_close'])
        self.assertIs(facts['job_empty'], False)
        self.assertIs(facts['job_close']['close_handle_checked'], True)

    def test_unassigned_suspended_original_popen_is_killed_waited_and_closed(self):
        events, errors = [], []
        process = FakeProcess(events)
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        facts = support.cleanup_original(process, None, close, lambda stage, error: errors.append((stage, error)))
        self.assertEqual(events, ['poll', 'kill', 'wait', 'popen_close'])
        self.assertIs(facts['stop_attempted'], False)
        self.assertIs(facts['wait_attempted'], True)
        self.assertIsNone(facts['job_close'])
        self.assertEqual(errors, [])

    def test_physical_close_failure_retains_observation_and_still_closes_job_once(self):
        events, errors = [], []
        process, job = FakeProcess(events, code=0), FakeJob(events)
        error = OSError('Physical original handle close failed')
        observation = dict(physical_handle_closed=False, close_attempted=True)
        error.popen_close_observation = observation
        calls = []
        def close(original):
            self.assertIs(original, process)
            calls.append(original)
            events.append('popen_close')
            raise error
        facts = support.cleanup_original(process, job, close, lambda stage, failure: errors.append((stage, failure)))
        self.assertEqual(calls, [process])
        self.assertEqual(process.calls, dict(poll=1, kill=0, wait=1))
        self.assertEqual(job.calls, dict(stop=1, members=1, job_close=1))
        self.assertIs(facts['popen_close'], observation)
        self.assertEqual(errors[0][0], 'popen_physical_close')
        self.assertIs(errors[0][1], error)
        self.assertEqual(events[-1], 'job_close')

    def test_job_close_error_is_secondary_after_physical_close_without_retry(self):
        events = []
        primary, secondary = ValueError('Original sampling failure'), OSError('Original Job CloseHandle failure')
        errors = [('parent_execution', primary)]
        process, job = FakeProcess(events, code=0), FakeJob(events, failures=dict(job_close=secondary))
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        facts = support.cleanup_original(process, job, close, lambda stage, error: errors.append((stage, error)))
        self.assertIs(errors[0][1], primary)
        self.assertEqual(errors[1][0], 'original_job_checked_close')
        self.assertIs(errors[1][1], secondary)
        self.assertIs(facts['popen_close']['physical_handle_closed'], True)
        self.assertIsNone(facts['job_close'])
        self.assertEqual(job.calls['job_close'], 1)

    def test_broken_failure_ledger_and_exception_string_cannot_skip_physical_cleanup(self):
        class UnprintableError(Exception):
            def __str__(self):
                raise RuntimeError('Exception text is unavailable')
        events = []
        stop_error, ledger_error = UnprintableError(), UnprintableError()
        process, job = FakeProcess(events), FakeJob(events, failures=dict(stop=stop_error))
        ledger_calls = []
        def ledger(stage, error):
            ledger_calls.append((stage, error))
            raise ledger_error
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        facts = support.cleanup_original(process, job, close, ledger)
        self.assertEqual(ledger_calls[0][0], 'job_hard_stop')
        self.assertIs(ledger_calls[0][1], stop_error)
        self.assertEqual(facts['failure_facts'][0], dict(stage='job_hard_stop',
            type='UnprintableError', message='<exception message unavailable>'))
        self.assertEqual(facts['ledger_failure_facts'][0], dict(stage='cleanup_failure_ledger',
            type='UnprintableError', message='<exception message unavailable>'))
        self.assertIs(facts['popen_close']['physical_handle_closed'], True)
        self.assertIs(facts['job_close']['close_handle_checked'], True)
        self.assertEqual(events, ['stop', 'poll', 'kill', 'wait', 'popen_close', 'members', 'job_close'])

    def test_wait_and_job_drain_share_one_two_second_horizon(self):
        class PopulatedJob(FakeJob):
            def members(self):
                self._call('members')
                return {123: dict(rss_bytes=1)}
        events, errors = [], []
        process, job = FakeProcess(events), PopulatedJob(events)
        def close(original):
            self.assertIs(original, process)
            events.append('popen_close')
            return dict(physical_handle_closed=True)
        with mock.patch('time.monotonic', side_effect=[100., 100.4, 102.1]), \
             mock.patch('time.sleep', side_effect=AssertionError('Shared wait is already exhausted')):
            facts = support.cleanup_original(process, job, close,
                lambda stage, error: errors.append((stage, error)))
        self.assertAlmostEqual(process.wait_timeout, 1.6)
        self.assertEqual(facts['cleanup_wait_horizon_seconds'], 2)
        self.assertEqual(facts['cleanup_wait_clock'], 'monotonic_wait_only_never_execution_authority')
        self.assertIs(facts['job_empty'], False)
        self.assertEqual(errors[0][0], 'job_empty_query')
        self.assertIsInstance(errors[0][1], support.ReferenceError)
        self.assertEqual(job.calls['members'], 1)
        self.assertEqual(job.calls['job_close'], 1)
        self.assertIs(facts['popen_close']['physical_handle_closed'], True)


if __name__ == '__main__':
    unittest.main()
