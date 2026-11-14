"""Pure metadata and physical-close protocol controls; no native execution."""
import copy
import io
import unittest
from unittest.mock import patch

from assets import development_sampling_native_reference_worker_v1 as worker


def request():
    sources = []
    for path in sorted(worker.SOURCE_DEPENDENCIES):
        sources.append(dict(binding=dict(path=path, bytes=13, sha256='a' * 64),
            identity=dict(device=1, inode=len(sources) + 1, size=13, mtime_ns=2, ctime_ns=3)))
    base = 'C:\\BoundPython\\python.exe'
    return dict(schema=worker.REQUEST_SCHEMA,
        descriptor=dict(owner_nonce='b' * 32, owner_pid=101, owner_create_time=10.0),
        runtime_snapshot=dict(profile={}), numpy_snapshot=dict(profile={}), sources=sources,
        query_handle=200, parent=dict(pid=101, birth=10.0, executable=base),
        worker=dict(pid=202, native_birth_100ns=100000, executable=base,
            command=[base, '-I', '-S', '-B', str(worker.ROOT / worker.SOURCE), '--cpu-worker']),
        nonce='b' * 32, caps=dict(worker.CAPS), diagnostic_caps=dict(worker.DIAGNOSTIC_CAPS))


class MetadataChecks(unittest.TestCase):
    def test_default_cli_has_no_execution_or_workspace_read(self):
        with patch.object(worker, 'run_worker', side_effect=AssertionError('execution')) as run, \
             patch.object(worker.Path, 'open', side_effect=AssertionError('file read')), \
             patch.object(worker.Path, 'lstat', side_effect=AssertionError('stat')), \
             patch('sys.stdout', new=io.StringIO()) as output:
            self.assertEqual(worker.main([]), 0)
            self.assertIn('DESCRIBE_ONLY_NO_IO', output.getvalue())
            run.assert_not_called()

    def test_unknown_cli_has_no_execution(self):
        with patch.object(worker, 'run_worker', side_effect=AssertionError('execution')) as run:
            self.assertEqual(worker.main(['--gpu']), 2)
            run.assert_not_called()

    def test_describe_caps_cannot_mutate_contract(self):
        value = worker.describe()
        value['resource_caps']['wall_seconds'] = 1
        value['diagnostic_caps']['wall_seconds'] = 1
        self.assertEqual(worker.CAPS['wall_seconds'], 900)
        self.assertEqual(worker.DIAGNOSTIC_CAPS['wall_seconds'], 120)

    def test_minimal_cpu_environment(self):
        self.assertTrue(worker.validate_environment(dict(E195_CPU_ONLY='1',
            CUDA_VISIBLE_DEVICES='', DIFFSHEG_E195_OUT=str(worker.OUT))))

    def test_environment_rejects_python_path(self):
        with self.assertRaises(worker.WorkerError):
            worker.validate_environment(dict(E195_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='',
                DIFFSHEG_E195_OUT=str(worker.OUT), PYTHONPATH='unreviewed'))

    def test_environment_rejects_gpu_and_namespace(self):
        for change in ({'CUDA_VISIBLE_DEVICES': '0'}, {'DIFFSHEG_E195_OUT': 'other'}):
            value = dict(E195_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='', DIFFSHEG_E195_OUT=str(worker.OUT))
            value.update(change)
            with self.assertRaises(worker.WorkerError):
                worker.validate_environment(value)

    def test_environment_rejects_case_ambiguity(self):
        with self.assertRaises(worker.WorkerError):
            worker.validate_environment(dict(E195_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='',
                DIFFSHEG_E195_OUT=str(worker.OUT), e195_cpu_only='1'))

    def test_exact_metadata_request(self):
        value = request()
        self.assertIs(worker.validate_request(value), value)

    def test_request_rejects_extra_authority_flag(self):
        value = request()
        value['actual_authority'] = True
        with self.assertRaises(worker.WorkerError):
            worker.validate_request(value)

    def test_query_handle_exact_integer(self):
        for handle in (True, 0, -1, 1 << 63, '200'):
            value = request()
            value['query_handle'] = handle
            with self.assertRaises(worker.WorkerError):
                worker.validate_request(value)

    def test_parent_birth_and_nonce_join(self):
        for key, value in (('nonce', 'c' * 32), ('parent', dict(pid=101, birth=11.0, executable='x'))):
            metadata = request()
            metadata[key] = value
            with self.assertRaises(worker.WorkerError):
                worker.validate_request(metadata)

    def test_request_caps_cannot_use_bool_or_expand_scope(self):
        for key, value in (('wall_seconds', True), ('field_calls', 10001)):
            metadata = request()
            metadata['caps'][key] = value
            with self.assertRaises(worker.WorkerError):
                worker.validate_request(metadata)

    def test_fixed_isolated_worker_command(self):
        for change in ('--cpu-child', '--cpu-worker-retry'):
            metadata = request()
            metadata['worker']['command'][-1] = change
            with self.assertRaises(worker.WorkerError):
                worker.validate_request(metadata)

    def test_source_dependency_cannot_be_missing(self):
        metadata = request()
        metadata['sources'].pop()
        with self.assertRaises(worker.WorkerError):
            worker.validate_request(metadata)

    def test_source_paths_sorted_unique_and_plain(self):
        metadata = request()
        metadata['sources'][0]['binding']['path'] = '../source.py'
        with self.assertRaises(worker.WorkerError):
            worker.validate_request(metadata)
        metadata = request()
        metadata['sources'].append(copy.deepcopy(metadata['sources'][0]))
        with self.assertRaises(worker.WorkerError):
            worker.validate_request(metadata)

    def test_source_identity_size_and_type(self):
        for key, value in (('size', 12), ('inode', True)):
            metadata = request()
            metadata['sources'][0]['identity'][key] = value
            with self.assertRaises(worker.WorkerError):
                worker.validate_request(metadata)

    def test_strict_json_rejects_duplicate_and_nonfinite(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e400}', b'\xff'):
            with self.assertRaises(worker.WorkerError):
                worker.strict_json(raw)

    def test_strict_json_bounds(self):
        for raw in (b'', b' ' * (worker.MAX_METADATA_BYTES + 1), '{}'):
            with self.assertRaises(worker.WorkerError):
                worker.strict_json(raw)


class QueryCloseChecks(unittest.TestCase):
    class C:
        def __init__(self):
            self.error = 0
        def set_last_error(self, value):
            self.error = value
        def get_last_error(self):
            return self.error
        def byref(self, value):
            return value
        def WinError(self, value):
            return OSError(value, 'native close rejected')

    class W:
        HANDLE = staticmethod(lambda value: value)
        class DWORD:
            value = 0

    def api(self, *, close_result=1, after_result=0, after_error=6):
        c = self.C()
        calls = []
        class K:
            def CloseHandle(self, handle):
                calls.append(('close', handle))
                c.error = 5 if close_result == 0 else 0
                return close_result
            def GetHandleInformation(self, handle, flags):
                if not calls:
                    calls.append(('before', handle))
                    c.error = 0
                    return 1
                calls.append(('after', handle))
                c.error = after_error
                return after_result
        return (c, self.W(), K()), calls

    def test_exact_verified_query_close_and_invalid_observation(self):
        api, calls = self.api()
        receipt = worker._checked_query_close(api, 200)
        self.assertEqual(calls, [('before', 200), ('close', 200), ('after', 200)])
        self.assertTrue(receipt['closed'])
        self.assertTrue(receipt['close_handle_checked'])
        self.assertTrue(receipt['invalid_handle_observed'])
        self.assertTrue(receipt['noninheritable_verified'])
        self.assertEqual(receipt['close_attempts'], 1)

    def test_close_rejection_keeps_partial_native_facts(self):
        api, calls = self.api(close_result=0)
        with self.assertRaises(OSError) as caught:
            worker._checked_query_close(api, 200)
        self.assertEqual(calls, [('before', 200), ('close', 200), ('after', 200)])
        self.assertFalse(caught.exception.query_close_receipt['close_handle_checked'])
        self.assertEqual(caught.exception.query_close_receipt['calls'][1]['last_error'], 5)

    def test_after_close_failure_does_not_retry_close(self):
        api, calls = self.api(after_result=1, after_error=0)
        with self.assertRaises(worker.WorkerError) as caught:
            worker._checked_query_close(api, 200)
        self.assertEqual(calls, [('before', 200), ('close', 200), ('after', 200)])
        receipt = caught.exception.query_close_receipt
        self.assertTrue(receipt['close_handle_checked'])
        self.assertFalse(receipt['closed'])

    def test_unprintable_preobservation_error_keeps_original_and_closes_once(self):
        class UnprintableError(OSError):
            def __str__(self):
                raise RuntimeError('formatting failed')
        original = UnprintableError()
        c = self.C()
        calls = []
        class K:
            def GetHandleInformation(self, handle, flags):
                if not calls:
                    calls.append(('before', handle))
                    raise original
                calls.append(('after', handle))
                c.error = 6
                return 0
            def CloseHandle(self, handle):
                calls.append(('close', handle))
                c.error = 0
                return 1
        with self.assertRaises(UnprintableError) as caught:
            worker._checked_query_close((c, self.W(), K()), 200)
        self.assertIs(caught.exception, original)
        self.assertEqual(calls, [('before', 200), ('close', 200), ('after', 200)])
        self.assertEqual(original.query_close_receipt['failure']['message'],
                         '<exception message unavailable>')
        self.assertTrue(original.query_close_receipt['closed'])
        self.assertTrue(original.query_close_receipt['close_handle_checked'])
        self.assertTrue(original.query_close_receipt['invalid_handle_observed'])


if __name__ == '__main__':
    unittest.main()
