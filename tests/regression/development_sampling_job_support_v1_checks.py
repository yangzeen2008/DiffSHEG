"""E185 private synthetic arrays and injected clocks/resources; no native/model run."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_job_support_v1 as support
from assets import development_sampling_qpc_contract_v1 as qpc


class RawClock:
    def __init__(self):
        self.tick = 10000000
        self.frequency = 1000000
        self.host = 'a' * 64
        self.boot = '12345678-1234-1234-1234-123456789abc'

    def sample(self):
        self.tick += 1
        return dict(backend=qpc.BACKEND, host_id=self.host, boot_id=self.boot,
                    frequency_hz=self.frequency, tick=self.tick)

    def __call__(self):
        return self.tick / self.frequency

    def advance(self, seconds):
        self.tick += max(1, int(seconds * self.frequency))

    def descriptor(self):
        return dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id=self.host, boot_id=self.boot,
                    frequency_hz=self.frequency, owner_nonce='b' * 32, owner_pid=101,
                    owner_create_time=10.0, owner_start_tick=10000000,
                    owner_deadline_tick=910000000, wall_seconds=900)


def resources():
    return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=32 << 20)


def metadata(mode='reference', index=0, steps=50):
    return dict(mode=mode, steps=steps, seed=144123 + index, seed_base=144123,
                window_index=index, kind='reference', repetition=None, timed=False,
                own_generated_history=True, prefix_present=index != 0,
                prefix_raw_sha256=None if index == 0 else 'c' * 64,
                commit_slice=[0, 30] if index == 0 else [20, 30], lookahead_discarded=4)


def sharing_error(code=32):
    value = PermissionError('synthetic same-file sharing error')
    value.winerror = code
    return value


class JobSupportChecks(unittest.TestCase):
    def assert_durable_bindings(self, journal):
        encoded = support.PARENT_SEAL_RESERVATION_BYTES
        for name, binding in journal.paths.items():
            path = journal.directory / name
            hasher = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    hasher.update(block)
            digest = hasher.hexdigest()
            self.assertEqual(binding, dict(path=name, bytes=path.stat().st_size, sha256=digest))
            encoded += binding['bytes']
        self.assertEqual(journal.monitor.raw_export_bytes, encoded)
        self.assertLessEqual(len(support.canonical(journal.receipt()).encode('utf8')), support.MAX_JSON_BYTES)

    def setup_monitor(self, *, stop_reader=None, resource_reader=resources, descriptor=None,
                      owner=None, fixture_only=True, capability=None):
        clock = RawClock()
        value = clock.descriptor() if descriptor is None else descriptor
        monitor = support.Monitor(descriptor=value,
            owner=dict(pid=101, create_time=10.0) if owner is None else owner,
            sample_reader=clock.sample, resource_reader=resource_reader,
            stop_reader=(lambda: False) if stop_reader is None else stop_reader,
            fixture_only=fixture_only, capability=capability)
        return clock, monitor

    def test_default_main_no_heavy_native_or_process_import(self):
        import builtins
        original = builtins.__import__
        def controlled(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'torch', 'psutil', 'ctypes', 'subprocess', 'models', 'datasets'):
                raise AssertionError('Forbidden default import: ' + name)
            return original(name, *args, **kwargs)
        capture = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=controlled), contextlib.redirect_stdout(capture):
            runpy.run_path(str(ROOT / 'assets/development_sampling_job_support_v1.py'), run_name='__main__')
        value = json.loads(capture.getvalue())
        self.assertFalse(value['actual_ready'])
        self.assertEqual((value['actual_model_calls'], value['native_calls'], value['process_launches']), (0, 0, 0))

    def test_fixed_caps_and_parent_seal_reservation_match_frozen_scheduler(self):
        from assets import development_sampling_runtime_v1 as runtime
        self.assertEqual(support.CAPS, runtime.CAPS)
        clock, monitor = self.setup_monitor()
        self.assertEqual(monitor.raw_export_bytes, 256 << 10)
        self.assertEqual(monitor.descriptor, clock.descriptor())
        self.assertFalse(monitor.receipt()['os_hard_rss_enforced_by_worker'])

    def test_actual_monitor_rejects_without_issuer_before_native_or_resources(self):
        for capability in (None, True, lambda: True, dict(status='PASS')):
            clock = RawClock()
            resource = mock.Mock(side_effect=AssertionError('No actual resource reader admitted'))
            sample = mock.Mock(side_effect=AssertionError('No actual QPC admitted'))
            with self.subTest(type=type(capability).__name__), self.assertRaises(ValueError):
                support.Monitor(descriptor=clock.descriptor(), owner=dict(pid=101, create_time=10.0),
                    sample_reader=sample, resource_reader=resource, fixture_only=False, capability=capability)
            sample.assert_not_called()
            resource.assert_not_called()

    def test_wrong_owner_pid_birth_or_bool_rejected(self):
        for owner in (dict(pid=True, create_time=10.0), dict(pid=102, create_time=10.0),
                      dict(pid=101, create_time=11.0), dict(pid=101, create_time=10),
                      dict(pid=101, create_time=10.0, nonce='b' * 32)):
            with self.subTest(owner=owner), self.assertRaises(support.JobSupportError):
                self.setup_monitor(owner=owner)

    def test_original_wall_cap_cannot_widen_or_shorten(self):
        for wall in (899, 901, True, 900.0):
            value = RawClock().descriptor()
            value['wall_seconds'] = wall
            value['owner_deadline_tick'] = value['owner_start_tick'] + int(wall) * value['frequency_hz']
            with self.subTest(wall=wall), self.assertRaises((ValueError, support.JobSupportError)):
                self.setup_monitor(descriptor=value)

    def test_original_deadline_equality_rejects_without_renewal(self):
        clock, monitor = self.setup_monitor()
        original = monitor.descriptor
        clock.tick = original['owner_deadline_tick']
        with self.assertRaisesRegex(ValueError, 'deadline'):
            monitor.check('deadline')
        self.assertEqual(monitor.descriptor, original)

    def test_domain_frequency_host_boot_drift_and_regression_fail(self):
        for key, value in [('host', 'd' * 64), ('boot', '87654321-4321-4321-4321-cba987654321'),
                           ('frequency', 1000001), ('tick', 1)]:
            clock, monitor = self.setup_monitor()
            setattr(clock, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                monitor.check('foreign_domain')

    def test_typed_stop_true_and_nonbool_reject(self):
        flag = [False]
        _, monitor = self.setup_monitor(stop_reader=lambda: flag[0])
        for value in (True, 1, None, {}):
            flag[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                monitor.check('stop_observation')

    def test_resource_exact_fields_types_and_reserved_join(self):
        bads = [dict(resources(), extra=0), dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0),
                dict(resources(), host_rss_bytes=True), dict(resources(), host_rss_bytes=-1),
                dict(resources(), cuda_allocated_bytes=1, cuda_reserved_bytes=0),
                dict(resources(), cuda_allocated_bytes=(2 << 30) + 1, cuda_reserved_bytes=(2 << 30) + 1),
                dict(resources(), host_rss_bytes=(8 << 30) + 1)]
        for value in bads:
            with self.subTest(value=value), self.assertRaises(support.JobSupportError):
                self.setup_monitor(resource_reader=lambda: value)

    def test_resource_peaks_retained_after_cap_rejection(self):
        current = [resources()]
        _, monitor = self.setup_monitor(resource_reader=lambda: current[0])
        current[0] = dict(resources(), host_rss_bytes=(8 << 30) + 1)
        with self.assertRaises(support.JobSupportError) as result:
            monitor.check('peak_violation')
        self.assertEqual(result.exception.job_monitor_receipt['observed_resource_peaks']['host_rss_bytes'], (8 << 30) + 1)

    def test_synthetic_hook_count_cannot_claim_actual_calls(self):
        _, monitor = self.setup_monitor()
        for _ in range(3):
            monitor.before_forward()
        receipt = monitor.receipt()
        self.assertEqual((monitor.field_calls, receipt['simulated_field_calls'], receipt['actual_model_calls']), (3, 3, 0))
        self.assertFalse(receipt['parent_cleanup_verified'])
        with self.assertRaises(support.JobSupportError):
            monitor.register_model_hook(object())

    def test_forward_cap_prevents_next_entry_and_keeps_entered_count(self):
        _, monitor = self.setup_monitor()
        monitor.field_calls = 10000
        with self.assertRaises(support.JobSupportError):
            monitor.before_forward()
        self.assertEqual(monitor.field_calls, 10000)

    def test_action_original_exception_not_replaced(self):
        _, monitor = self.setup_monitor()
        original = RuntimeError('synthetic primary action failure')
        def operation():
            raise original
        with self.assertRaises(RuntimeError) as result:
            monitor.action('synthetic_action', operation)
        self.assertIs(result.exception, original)
        self.assertEqual(original.job_monitor_receipt['pending_or_failed_guard_events'][-1]['label'], 'synthetic_action:before')

    def test_nested_monitor_check_keeps_original_action_until_final_status(self):
        _, monitor = self.setup_monitor()
        monitor.action('synthetic_outer_action', lambda: monitor.check('synthetic_nested_check'))
        receipt = monitor.receipt()
        rows = [row for row in receipt['critical_guard_events']
                if row.get('operation') == 'ACTION' and row.get('label') == 'synthetic_outer_action']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['status'], 'GUARDED_ACTION_COMPLETED')
        self.assertEqual(receipt['pending_or_failed_guard_events'], [])

    def test_reserve_export_includes_parent_seal_and_rejects_next_byte(self):
        _, monitor = self.setup_monitor()
        monitor.reserve_export(support.CAPS['raw_export_bytes'] - support.PARENT_SEAL_RESERVATION_BYTES)
        self.assertEqual(monitor.raw_export_bytes, support.CAPS['raw_export_bytes'])
        with self.assertRaises(support.JobSupportError):
            monitor.reserve_export(1)
        with self.assertRaises(support.JobSupportError):
            monitor.reserve_export(True)

    def test_descriptor_return_copy_cannot_extend_internal_deadline(self):
        _, monitor = self.setup_monitor()
        before = monitor.descriptor
        changed = monitor.descriptor
        changed['owner_deadline_tick'] += 1
        self.assertEqual(monitor.descriptor, before)

    def test_journal_exclusive_json_binding_and_same_provenance(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            binding = journal.json('identity.json', dict(status='FIXTURE', fixture_only=True))
            raw = (journal.directory / 'identity.json').read_bytes()
            self.assertEqual(binding, dict(path='identity.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
            self.assertEqual(monitor.raw_export_bytes, len(raw) + support.PARENT_SEAL_RESERVATION_BYTES)
            with self.assertRaises(support.JobSupportError):
                journal.json('identity.json', dict(status='RETRY'))
            self.assertEqual((journal.directory / 'identity.json').read_bytes(), raw)

    def test_json_nan_schema_and_provenance_tampering_rejected(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            for value in (dict(v=float('nan')), dict(schema='wrong'), dict(fixture_only=False), dict(fixture_only=1)):
                with self.subTest(value=value), self.assertRaises(support.JobSupportError):
                    journal.json('bad.json', value)
            self.assertEqual(list(journal.directory.iterdir()), [])

    def test_nonfresh_journal_cannot_resume_or_replace(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            path = Path(temp)
            old = path / 'old.json'
            old.write_bytes(b'old fixture')
            with self.assertRaises(support.JobSupportError):
                support.Journal(path, monitor, mode='reference')
            self.assertEqual(old.read_bytes(), b'old fixture')

    def test_path_escape_basename_and_existing_untracked_file_reject(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            for name in ('../x.json', 'nested/x.json', 'C:/x.json', 'x\\y.json', '/x.json', 'x.npy'):
                with self.subTest(name=name), self.assertRaises(support.JobSupportError):
                    journal.json(name, dict(status='BAD'))
            path = journal.directory / 'reserved.json'
            path.write_bytes(b'old fixture')
            with self.assertRaises(support.JobSupportError):
                journal.json('reserved.json', dict(status='BAD'))
            self.assertEqual(path.read_bytes(), b'old fixture')

    def test_original_directory_identity_replacement_rejects(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            journal.json('first.json', dict(status='COMPLETE'))
            journal.directory.rename(Path(temp) / 'original')
            journal.directory.mkdir()
            with self.assertRaises(support.JobSupportError):
                journal.json('second.json', dict(status='BAD'))
            self.assertTrue((Path(temp) / 'original/first.json').is_file())

    def test_same_file_partial_write_retries_original_offset_without_task_retry(self):
        clock, monitor = self.setup_monitor()
        writes = []
        opens = []
        def writer(handle, data):
            writes.append(handle)
            if len(writes) == 1:
                os.write(handle, data[:7])
                raise sharing_error()
            return os.write(handle, data)
        def opener(*args):
            handle = os.open(*args)
            opens.append(handle)
            return handle
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference', io_writer=writer,
                                      io_open=opener, windows=True, sleep=clock.advance)
            result = journal.json('same.json', dict(status='SYNTHETIC_SAME_FILE'))
            raw = (journal.directory / 'same.json').read_bytes()
            self.assertEqual(len(opens), 1)
            self.assertEqual(writes, [opens[0], opens[0]])
            self.assertEqual(result['sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(monitor.field_calls, 0)
            self.assertEqual(sum(row['same_io_retries'] for row in journal.publications[0]['same_io_receipts']), 1)

    def test_nonretryable_write_preserves_partial_and_original_error(self):
        _, monitor = self.setup_monitor()
        error = sharing_error(123)
        entered = []
        def writer(handle, data):
            entered.append(handle)
            os.write(handle, data[:7])
            raise error
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference', io_writer=writer, windows=True)
            with self.assertRaises(PermissionError) as result:
                journal.json('partial.json', dict(status='FAIL'))
            self.assertIs(result.exception, error)
            self.assertEqual(len(entered), 1)
            self.assertEqual((journal.directory / 'partial.json').stat().st_size, 7)
            self.assertFalse(journal.publications[0]['accepted'])
            self.assertEqual(journal.paths, {})

    def test_retry_exhaustion_exact_five_same_handle_attempts_preserved(self):
        clock, monitor = self.setup_monitor()
        entered = []
        error = sharing_error()
        def writer(handle, data):
            entered.append(handle)
            raise error
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference', io_writer=writer,
                                      windows=True, sleep=clock.advance)
            with self.assertRaises(PermissionError) as result:
                journal.json('exhausted.json', dict(status='FAIL'))
            self.assertIs(result.exception, error)
            self.assertEqual(len(entered), 5)
            self.assertEqual(len(set(entered)), 1)
            self.assertEqual(len(error.owned_clock_io_receipt['attempts']), 5)
            self.assertTrue((journal.directory / 'exhausted.json').exists())

    def test_successful_io_followed_by_stop_cannot_retry_or_accept(self):
        flag = [False]
        _, monitor = self.setup_monitor(stop_reader=lambda: flag[0])
        entered = []
        def writer(handle, data):
            entered.append(handle)
            size = os.write(handle, data)
            flag[0] = True
            return size
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference', io_writer=writer)
            with self.assertRaises(ValueError):
                journal.json('unaccepted.json', dict(status='UNACCEPTED'))
            self.assertEqual(len(entered), 1)
            self.assertTrue((journal.directory / 'unaccepted.json').exists())
            self.assertFalse(journal.publications[0]['accepted'])
            self.assertEqual(journal.paths, {})

    def test_fsync_failure_preserves_written_bytes(self):
        _, monitor = self.setup_monitor()
        error = OSError('synthetic fsync failure')
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference',
                                      io_fsync=mock.Mock(side_effect=error))
            with self.assertRaises(OSError) as result:
                journal.json('written.json', dict(status='NOT_DURABLE'))
            self.assertIs(result.exception, error)
            self.assertGreater((journal.directory / 'written.json').stat().st_size, 0)
            self.assertFalse(journal.publications[0]['accepted'])

    def test_close_secondary_does_not_override_original_publication_failure(self):
        _, monitor = self.setup_monitor()
        primary = OSError('synthetic write primary')
        native_close = os.close
        def failed_close(handle):
            native_close(handle)
            raise OSError('synthetic close secondary')
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference',
                                      io_writer=mock.Mock(side_effect=primary))
            with mock.patch.object(support.os, 'close', side_effect=failed_close), self.assertRaises(OSError) as result:
                journal.json('failed.json', dict(status='FAIL'))
            self.assertIs(result.exception, primary)
            row = primary.job_journal_receipt['publications'][0]
            self.assertEqual(row['secondary_cleanup_failures'][0]['stage'], 'original_export_handle_close')

    def test_successful_publication_close_failure_becomes_unknown(self):
        _, monitor = self.setup_monitor()
        native_close = os.close
        def failed_close(handle):
            native_close(handle)
            raise OSError('synthetic close failure')
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            with mock.patch.object(support.os, 'close', side_effect=failed_close), self.assertRaises(OSError):
                journal.json('candidate.json', dict(status='UNKNOWN'))
            self.assertTrue((journal.directory / 'candidate.json').is_file())
            self.assertFalse(journal.publications[0]['accepted'])
            self.assertEqual(journal.paths, {})

    def test_array_only_explicit_shape_dtype_finite_and_hash(self):
        import numpy as np
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            value = np.zeros(support.SHAPE, dtype=np.float32)
            for bad in (value.astype(np.float64), value[:, :30], np.full(support.SHAPE, np.nan, dtype=np.float32),
                        np.array([object()], dtype=object)):
                with self.subTest(dtype=str(bad.dtype)), self.assertRaises(support.JobSupportError):
                    journal.array('bad.npz', bad)
            binding = journal.array('good.npz', value)
            with np.load(journal.directory / 'good.npz', allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {'output'})
                self.assertEqual(archive['output'].tobytes(), value.tobytes())
            self.assertEqual(binding['sha256'], hashlib.sha256((journal.directory / 'good.npz').read_bytes()).hexdigest())

    def test_started_window_failure_keeps_completed_prefix_and_active_unknown(self):
        import numpy as np
        flag = [False]
        _, monitor = self.setup_monitor(stop_reader=lambda: flag[0])
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            first = metadata()
            number = journal.begin_window(first)
            monitor.field_calls = 200
            journal.complete_window(number, np.zeros(support.SHAPE, dtype=np.float32), first, .01, 200)
            completed = (journal.directory / 'window_0001_complete.json').read_bytes()
            journal.begin_window(metadata(index=1))
            flag[0] = True
            with self.assertRaises(ValueError):
                monitor.check('next_window_stopped')
            value = journal.receipt()
            self.assertEqual(value['completed_windows'], 1)
            self.assertEqual(value['active_unknown_window']['number'], 2)
            self.assertEqual((journal.directory / 'window_0001_complete.json').read_bytes(), completed)
            self.assertTrue((journal.directory / 'window_0002_started.json').is_file())
            self.assertFalse((journal.directory / 'window_0002_complete.json').exists())
            with self.assertRaises(support.JobSupportError):
                journal.begin_window(metadata(index=1))

    def test_complete_window_metadata_count_order_and_seconds_tamper_rejected(self):
        import numpy as np
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            meta = metadata()
            journal.begin_window(meta)
            monitor.field_calls = 200
            array = np.zeros(support.SHAPE, dtype=np.float32)
            for number, changed, seconds, calls in [(2, meta, .1, 200), (True, meta, .1, 200),
                    (1, dict(meta, seed=244123), .1, 200), (1, meta, float('nan'), 200),
                    (1, meta, 0, 200), (1, meta, .1, 199), (1, meta, .1, True)]:
                with self.subTest(number=number, calls=calls), self.assertRaises(support.JobSupportError):
                    journal.complete_window(number, array, changed, seconds, calls)
            self.assertEqual(journal.window_count, 0)
            self.assertEqual(journal.active_window['number'], 1)

    def test_complete_chain_requires_original_latest_sixteen_and_new_support(self):
        _, monitor = self.setup_monitor()
        with tempfile.TemporaryDirectory(prefix='e185-support-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            with self.assertRaises(support.JobSupportError):
                journal.complete_chain(dict(status='BAD'), [])
            records = [dict(path='fixture_%02d.json' % index, bytes=1, sha256='c' * 64) for index in range(16)]
            journal.window_records = copy.deepcopy(records)
            journal.window_count = 16
            with self.assertRaises(support.JobSupportError):
                journal.complete_chain(dict(steps=50), records[::-1])
            journal.complete_chain(dict(steps=50), records)
            with self.assertRaises(support.JobSupportError):
                journal.complete_chain(dict(steps=50), records)

    def test_frozen_reference_scheduler_durable_complete_counts_and_zero_actual_calls(self):
        from assets import development_sampling_runtime_v1 as runtime
        clock, monitor = self.setup_monitor()
        backend = runtime.FixtureBackend(monitor, clock=clock)
        with tempfile.TemporaryDirectory(prefix='e185-support-reference-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='reference')
            result = runtime.run_reference(backend, monitor, journal, clock=clock)
            self.assertEqual((monitor.field_calls, journal.window_count, journal.chain_count), (6600, 33, 2))
            self.assertEqual(result['normalized_outputs']['step_50'].shape, support.REFERENCE_SHAPE)
            self.assertEqual(len(list(journal.directory.glob('window_*_complete.json'))), 33)
            journal.array('normalized_outputs.npz', result['normalized_outputs'])
            self.assert_durable_bindings(journal)
            self.assertLess(monitor.raw_export_bytes, support.CAPS['raw_export_bytes'])
            self.assertIsNone(journal.active_window)
            self.assertFalse(result['scientific_completion'])
            self.assertEqual(monitor.receipt()['actual_model_calls'], 0)
            self.assertEqual(backend.close_count, 1)

    def test_frozen_timing_scheduler_gate_first_then_25_50_durable_counts(self):
        from assets import development_sampling_runtime_v1 as runtime
        clock, monitor = self.setup_monitor()
        backend = runtime.FixtureBackend(monitor, clock=clock)
        reference = runtime.fixture_reference()
        with tempfile.TemporaryDirectory(prefix='e185-support-timing-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='timing')
            result = runtime.run_timing(reference, backend, monitor, journal, seed=144123,
                                        repetition=0, measured_order=[25, 50], clock=clock)
            self.assertEqual((monitor.field_calls, journal.window_count, journal.chain_count), (8500, 51, 3))
            gate = json.loads((journal.directory / 'untimed50_identity_gate.json').read_text(encoding='utf8'))
            self.assertEqual(gate['field_calls'], 3400)
            self.assertFalse(gate['step25_calls_started'])
            first_measured = json.loads((journal.directory / 'window_0018_started.json').read_text(encoding='utf8'))
            self.assertEqual(first_measured['steps'], 25)
            journal.array('normalized_outputs.npz', result['normalized_outputs'])
            self.assert_durable_bindings(journal)
            self.assertLess(monitor.raw_export_bytes, support.CAPS['raw_export_bytes'])
            self.assertTrue(result['timing']['untimed_gate_accepted'])
            self.assertFalse(result['parent_cleanup_verified'])
            self.assertEqual(monitor.receipt()['actual_model_calls'], 0)

    def test_untimed_gate_mismatch_stops_before_25_and_retains_seventeen_windows(self):
        from assets import development_sampling_runtime_v1 as runtime
        clock, monitor = self.setup_monitor()
        backend = runtime.FixtureBackend(monitor, clock=clock)
        reference = runtime.fixture_reference()
        reference['seed144123'][0, 0, 0, 0] += 1
        with tempfile.TemporaryDirectory(prefix='e185-support-gate-') as temp:
            journal = support.Journal(Path(temp) / 'job', monitor, mode='timing')
            with self.assertRaisesRegex(runtime.IncompleteRun, 'reference gate failed'):
                runtime.run_timing(reference, backend, monitor, journal, seed=144123,
                                   repetition=0, measured_order=[25, 50], clock=clock)
            self.assertEqual((monitor.field_calls, journal.window_count, journal.chain_count), (3400, 17, 1))
            self.assertNotIn(25, backend.samples)
            gate = json.loads((journal.directory / 'untimed50_identity_gate.json').read_text(encoding='utf8'))
            self.assertEqual(gate['status'], 'REFERENCE_REJECTED')
            self.assertFalse(journal.receipt()['scientific_completion'])
            self.assertEqual(backend.close_count, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
