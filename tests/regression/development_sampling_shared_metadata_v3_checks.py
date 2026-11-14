"""Shared metadata CPU controls; no model, GPU, dataset or production worker."""
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from assets import development_sampling_shared_metadata_v3 as shared


class StrictJsonControls(unittest.TestCase):
    def test_valid_utf8_and_twenty_digit_integer(self):
        self.assertEqual(shared.parse_json_bytes('{"文字":12345678901234567890,"flag":true}'.encode()),
            {'文字': 12345678901234567890, 'flag': True})

    def test_duplicate_root_and_nested_keys_reject(self):
        for raw in (b'{"a":1,"a":2}', b'{"nested":{"a":1,"a":2}}'):
            with self.subTest(raw=raw), self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(raw)

    def test_nonfinite_constants_and_float_overflow_reject(self):
        for raw in (b'NaN', b'Infinity', b'-Infinity', b'1e999'):
            with self.subTest(raw=raw), self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(raw)

    def test_twenty_one_digit_integers_reject_both_signs(self):
        for raw in (b'1'*21, b'-'+b'1'*21):
            with self.subTest(raw=raw), self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(raw)

    def test_invalid_utf8_and_nonbytes_input_reject(self):
        for raw in (b'{"a":"\xff"}', '{}', bytearray(b'{}')):
            with self.subTest(raw=raw), self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(raw)

    def test_depth_and_metadata_limit_reject(self):
        for raw, maximum in ((b'['*65+b'0'+b']'*65, 1024), (b'"'+b'a'*10+b'"', 8)):
            with self.subTest(maximum=maximum), self.assertRaises(shared.SharedMetadataError):
                shared.parse_json_bytes(raw, maximum=maximum)

    def test_boolean_float_zero_and_extended_limits_reject(self):
        for maximum in (True, 1.0, 0, shared.MAX_METADATA_BYTES+1):
            with self.subTest(maximum=maximum), self.assertRaises(shared.SharedMetadataError):
                shared.parse_json_bytes(b'{}', maximum=maximum)

    def test_default_description_has_no_explicit_io_or_runtime(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('default file read')), \
            mock.patch.object(shared, '_opener', side_effect=AssertionError('default native opener')), \
            mock.patch('builtins.print'):
            self.assertEqual(shared.main([]), 0)
        self.assertFalse(any(name in sys.modules for name in ('torch', 'numpy', 'models', 'datasets')))


class DescriptorControls(unittest.TestCase):
    def test_real_regular_file_read_uses_exact_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value.json'; path.write_bytes(b'{"seq":1}\n')
            self.assertEqual(shared.read_json(path), {'seq': 1})

    def test_directory_and_oversize_refuse_before_descriptor_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'value'; path.write_bytes(b'12345')
            with mock.patch.object(shared, '_opener', side_effect=AssertionError('unsafe opener reached')):
                for selected in (root, path):
                    with self.subTest(selected=selected), self.assertRaises(shared.SharedMetadataError):
                        shared.read_bytes(selected, maximum=4)

    def test_reparse_or_symlink_lstat_refuses_before_open(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value'; path.write_bytes(b'{}')
            original=Path.lstat
            for mode, attrs in ((stat.S_IFLNK, 0), (stat.S_IFREG, 0x400)):
                def observed(member, *args, **kwargs):
                    if member == path: return SimpleNamespace(st_mode=mode, st_file_attributes=attrs, st_size=2)
                    return original(member, *args, **kwargs)
                with self.subTest(mode=mode, attrs=attrs), mock.patch.object(Path, 'lstat', observed), \
                    mock.patch.object(shared, '_opener', side_effect=AssertionError('unsafe opener reached')), \
                    self.assertRaises(shared.SharedMetadataError): shared.read_bytes(path)

    def test_descriptor_type_drift_rejects_and_closes_fd(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value'; path.write_bytes(b'{}'); fd=os.open(path, os.O_RDONLY)
            with mock.patch.object(shared, '_opener', return_value=lambda selected: fd), \
                mock.patch.object(shared.os, 'fstat', return_value=SimpleNamespace(st_mode=stat.S_IFIFO, st_size=2)), \
                self.assertRaises(shared.SharedMetadataError): shared.read_bytes(path)
            with self.assertRaises(OSError): os.fstat(fd)

    def test_growth_after_open_rejects_limit_plus_one(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value'; path.write_bytes(b'{}')
            with shared.shared_snapshot(path, maximum=4) as snapshot:
                with path.open('ab') as stream: stream.write(b'xxxxx')
                with self.assertRaises(shared.SharedMetadataError): snapshot.read_bytes()

    def test_descriptor_same_length_mutation_rejects_stamp_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value'; path.write_bytes(b'{}')
            with shared.shared_snapshot(path) as snapshot:
                prior=path.stat(); path.write_bytes(b'[]')
                os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns+1000000))
                with self.assertRaises(shared.SharedMetadataError): snapshot.read_bytes()

    def test_held_shared_handle_five_calls_reject_and_preserve_old_and_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'worker_resources.json'; candidate=path.with_name(path.name+'.pending')
            path.write_bytes(b'{"seq":0}\n'); candidate.write_bytes(b'{"seq":1}\n')
            with shared.shared_snapshot(path) as held:
                with self.assertRaises(shared.SharedMetadataReplaceError) as caught:
                    shared.bounded_replace_metadata(candidate, path, deadline=time.monotonic()+2,
                        owned_stop_reader=lambda: False)
                receipt=caught.exception.receipt
                self.assertEqual(len(receipt['attempts']), 5)
                self.assertEqual([row['requested_seconds'] for row in receipt['waits']], [.005,.010,.020,.040])
                self.assertTrue(all(row['winerror'] in (5,32,33) for row in receipt['attempts']))
                self.assertEqual(held.read_json(), {'seq': 0})
                self.assertEqual(shared.read_json(path), {'seq': 0})
                self.assertEqual(shared.read_json(candidate), {'seq': 1})
                with self.assertRaises(shared.SharedMetadataError): held.read_bytes()

    def test_parse_error_and_fdopen_failure_both_close_descriptor(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value'; path.write_bytes(b'bad-json')
            for open_failure in (False, True):
                fd=os.open(path, os.O_RDONLY)
                with mock.patch.object(shared, '_opener', return_value=lambda selected: fd):
                    if open_failure:
                        with mock.patch.object(shared.os, 'fdopen', side_effect=OSError('injected fdopen')):
                            with self.assertRaises(OSError): shared.read_json(path)
                    else:
                        with self.assertRaises(shared.SharedMetadataError): shared.read_json(path)
                with self.assertRaises(OSError): os.fstat(fd)

    def test_frozen_opener_source_hash_drift_refuses(self):
        original=Path.read_bytes
        def changed(path):
            return b'x'*shared.DEPENDENCY['bytes'] if path == ROOT/shared.DEPENDENCY['path'] else original(path)
        with mock.patch.object(Path, 'read_bytes', changed), self.assertRaises(shared.SharedMetadataError): shared._opener()


class ArtifactSnapshotControls(unittest.TestCase):
    def test_present_artifacts_and_pending_count_all_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            (output/'worker_resources.json').write_bytes(b'123')
            (output/'worker_resources.json.pending').write_bytes(b'45')
            self.assertEqual(shared.encoded_bytes_snapshot(output, maximum=5), 5)

    def test_only_two_direct_pending_disappearances_reserve_fixed_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            paths=[output/name for name in shared.TRANSIENT_DIRECT_NAMES]
            with mock.patch.object(Path, 'rglob', return_value=iter(paths)):
                self.assertEqual(shared.encoded_bytes_snapshot(output), 4096+(1 << 20))

    def test_unknown_canonical_and_nested_pending_disappearance_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            for name in ('worker_resources.json', 'unknown.tmp', 'nested/worker_resources.json.pending'):
                with self.subTest(name=name), mock.patch.object(Path, 'rglob', return_value=iter([output/name])), \
                    self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(output)

    def test_missing_pending_export_reserve_accepts_boundary_and_rejects_plus_one(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); known=output/'known'; missing=output/'worker_resources.json.pending'
            known.write_bytes(b'a'*4)
            with mock.patch.object(Path, 'rglob', return_value=iter([known, missing])):
                self.assertEqual(shared.encoded_bytes_snapshot(output, maximum=4100), 4100)
            with mock.patch.object(Path, 'rglob', return_value=iter([known, missing])), \
                self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(output, maximum=4099)

    def test_declared_pending_oversize_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); (output/'worker_resources.json.pending').write_bytes(b'a'*4097)
            with self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(output)

    def test_artifact_count_includes_missing_pending_and_keeps_256_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); names=[]
            for index in range(256):
                path=output/str(index); path.write_bytes(b'x'); names.append(path)
            with mock.patch.object(Path, 'rglob', return_value=iter(names)):
                self.assertEqual(shared.encoded_bytes_snapshot(output), 256)
            with mock.patch.object(Path, 'rglob', return_value=iter([*names, output/'worker_resources.json.pending'])), \
                self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(output)

    def test_output_symlink_reparse_and_special_files_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory); path=output/'value'; path.write_bytes(b'x'); original=Path.lstat
            for mode, attrs in ((stat.S_IFLNK, 0), (stat.S_IFREG, 0x400), (stat.S_IFIFO, 0)):
                def observed(member, *args, **kwargs):
                    return SimpleNamespace(st_mode=mode, st_file_attributes=attrs, st_size=1) if member == path else original(member, *args, **kwargs)
                with self.subTest(mode=mode, attrs=attrs), mock.patch.object(Path, 'lstat', observed), \
                    self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(output)


class ReplaceControls(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory(); self.addCleanup(self.directory.cleanup)
        self.target=Path(self.directory.name)/'worker_resources.json'
        self.pending=self.target.with_name(self.target.name+'.pending')
        self.target.write_bytes(b'{"seq":0}'); self.pending.write_bytes(b'{"seq":1}')
        self.now=1.; self.delays=[]

    def clock(self): return self.now
    def sleep(self, delay): self.delays.append(delay); self.now += delay
    def error(self, winerror):
        error=PermissionError(13, 'injected metadata lock'); error.winerror=winerror; return error
    def run_io(self, replace, *, deadline=2., stop=lambda: False):
        return shared.bounded_replace_metadata(self.pending, self.target, deadline=deadline,
            owned_stop_reader=stop, clock=self.clock, sleep=self.sleep, replace=replace)

    def test_each_allowed_windows_error_success_on_fifth_exact_waits(self):
        for code in (5,32,33):
            self.now=1.; self.delays=[]
            replace=mock.Mock(side_effect=[self.error(code)]*4+[None])
            with self.subTest(code=code), mock.patch.object(shared, '_windows', return_value=True):
                receipt=self.run_io(replace)
                self.assertEqual(receipt['status'], 'REPLACED'); self.assertEqual(replace.call_count, 5)
                self.assertEqual(self.delays, [.005,.010,.020,.040]); self.assertEqual(receipt['deadline'], 2.)
                self.assertEqual([row.get('winerror') for row in receipt['attempts']], [code]*4+[None])
                self.assertEqual(receipt['automatic_task_retries'], 0)

    def test_permanent_mock_lock_five_attempts_only(self):
        replace=mock.Mock(side_effect=self.error(32))
        with mock.patch.object(shared, '_windows', return_value=True), self.assertRaises(shared.SharedMetadataReplaceError) as caught:
            self.run_io(replace)
        self.assertEqual(replace.call_count, 5); self.assertEqual(len(caught.exception.receipt['waits']), 4)
        self.assertEqual(self.target.read_bytes(), b'{"seq":0}'); self.assertEqual(self.pending.read_bytes(), b'{"seq":1}')

    def test_other_windows_errors_and_no_winerror_reject_once(self):
        for error in (self.error(2), self.error(87), PermissionError('no winerror')):
            self.delays=[]; replace=mock.Mock(side_effect=error)
            with self.subTest(error=repr(error)), mock.patch.object(shared, '_windows', return_value=True), self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace)
            self.assertEqual(replace.call_count, 1); self.assertEqual(self.delays, [])

    def test_nonwindows_allowed_numeric_error_reject_once(self):
        replace=mock.Mock(side_effect=self.error(32))
        with mock.patch.object(shared, '_windows', return_value=False), self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace)
        self.assertEqual(replace.call_count, 1); self.assertEqual(self.delays, [])

    def test_expired_original_deadline_calls_no_replace(self):
        replace=mock.Mock()
        with self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace, deadline=1.)
        replace.assert_not_called()

    def test_fixed_wait_not_truncated_or_deadline_extended(self):
        replace=mock.Mock(side_effect=self.error(5))
        with self.assertRaises(shared.SharedMetadataReplaceError) as caught: self.run_io(replace, deadline=1.004)
        self.assertEqual(replace.call_count, 1); self.assertEqual(self.delays, [])
        self.assertEqual(caught.exception.receipt['deadline'], 1.004)

    def test_direct_stop_after_wait_prevents_next_attempt(self):
        replace=mock.Mock(side_effect=self.error(5))
        with self.assertRaises(shared.SharedMetadataReplaceError) as caught:
            self.run_io(replace, stop=lambda: bool(self.delays))
        self.assertEqual(replace.call_count, 1); self.assertEqual(self.delays, [.005])
        self.assertEqual(caught.exception.receipt['reason'], 'Owned STOP requested')

    def test_stop_before_launch_and_nonbool_stop_reject(self):
        for stop in (lambda: True, lambda: 1):
            replace=mock.Mock()
            with self.subTest(stop=stop), self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace, stop=stop)
            replace.assert_not_called()

    def test_bool_nonfinite_and_invalid_deadline_reject(self):
        for value in (True, float('nan'), float('inf'), 0, '2'):
            replace=mock.Mock()
            with self.subTest(value=value), self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace, deadline=value)
            replace.assert_not_called()

    def test_exact_pending_names_json_and_size_required_without_replace(self):
        replace=mock.Mock()
        with self.assertRaises(shared.SharedMetadataReplaceError):
            shared.bounded_replace_metadata(self.pending, self.target.with_name('other.json'), deadline=2.,
                owned_stop_reader=lambda: False, clock=self.clock, replace=replace)
        for raw in (b'{"a":1,"a":2}', b'x'*4097):
            self.pending.write_bytes(raw)
            with self.assertRaises(shared.SharedMetadataReplaceError): self.run_io(replace)
        replace.assert_not_called()

    def test_keyboardinterrupt_and_systemexit_propagate_without_retry(self):
        for error in (KeyboardInterrupt(), SystemExit(7)):
            replace=mock.Mock(side_effect=error)
            with self.subTest(error=repr(error)), self.assertRaises(type(error)) as caught: self.run_io(replace)
            self.assertEqual(replace.call_count, 1); self.assertEqual(self.delays, [])
            self.assertEqual(caught.exception.metadata_replace_receipt['status'], 'REPLACE_INTERRUPTED')

    def test_short_real_lock_released_in_same_io_wait_succeeds(self):
        held=self.target.open('rb'); self.addCleanup(held.close)
        def release(delay): self.sleep(delay); held.close()
        receipt=shared.bounded_replace_metadata(self.pending, self.target, deadline=2., owned_stop_reader=lambda: False,
            clock=self.clock, sleep=release)
        self.assertEqual(len(receipt['attempts']), 2); self.assertEqual(self.delays, [.005])
        self.assertEqual(shared.read_json(self.target), {'seq': 1}); self.assertFalse(self.pending.exists())

    def test_wait_and_stop_reader_interruptions_retain_io_and_original_type(self):
        for kind in (KeyboardInterrupt, SystemExit):
            replace=mock.Mock(side_effect=self.error(5))
            def cancelled(delay): raise kind()
            with self.subTest(kind=kind), self.assertRaises(kind) as caught:
                shared.bounded_replace_metadata(self.pending, self.target, deadline=2.,
                    owned_stop_reader=lambda: False, clock=self.clock, sleep=cancelled, replace=replace)
            receipt=caught.exception.metadata_replace_receipt
            self.assertEqual(len(receipt['attempts']), 1); self.assertEqual(receipt['attempts'][0]['winerror'], 5)
            self.assertEqual(len(receipt['waits']), 1)
        def stop_cancel(): raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt) as caught: self.run_io(mock.Mock(), stop=stop_cancel)
        self.assertEqual(caught.exception.metadata_replace_receipt['attempts'], [])

    def test_clock_interrupt_after_os_error_preserves_actual_failure_fields(self):
        clock=mock.Mock(side_effect=[1.,1.,KeyboardInterrupt()]); replace=mock.Mock(side_effect=self.error(32))
        with self.assertRaises(KeyboardInterrupt) as caught:
            shared.bounded_replace_metadata(self.pending, self.target, deadline=2., owned_stop_reader=lambda: False,
                clock=clock, sleep=self.sleep, replace=replace)
        row=caught.exception.metadata_replace_receipt['attempts'][0]
        self.assertEqual(row['status'], 'OS_ERROR'); self.assertEqual(row['winerror'], 32)
        self.assertEqual(row['errno'], 13); self.assertIn('injected metadata lock', row['message'])
        self.assertEqual(replace.call_count, 1)

    def test_clock_interrupt_after_success_preserves_actual_replaced_state(self):
        clock=mock.Mock(side_effect=[1.,1.,SystemExit(9)]); replace=mock.Mock()
        with self.assertRaises(SystemExit) as caught:
            shared.bounded_replace_metadata(self.pending, self.target, deadline=2., owned_stop_reader=lambda: False,
                clock=clock, sleep=self.sleep, replace=replace)
        self.assertEqual(caught.exception.metadata_replace_receipt['attempts'][0]['status'], 'REPLACED')
        self.assertEqual(caught.exception.code, 9); self.assertEqual(replace.call_count, 1)


if __name__ == '__main__': unittest.main(verbosity=2)
