"""Six new CPU controls for scoped raw material-cost instrumentation.

All sixteen fixed role paths exist only below a fresh temporary directory and
contain synthetic raw bytes. The runtime loader is patched only in each test
scope; no real psutil import, native entry, model, array decode, or GPU is used.
The synthetic CPU runtime receipt is metadata and grants no execution authority.
"""
import copy
import hashlib
import io
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from assets import development_sampling_cpu_runtime_v1 as runtime
from assets import development_sampling_full_material_v2 as material
from assets import development_sampling_material_cost_v1 as cost


class PrimaryStop(BaseException):
    pass


class SyntheticProcess:
    def __init__(self, *, rss=4096, stop_at=None, stop=None):
        self.rss = rss
        self.calls = 0
        self.stop_at = stop_at
        self.stop = stop

    def memory_info(self):
        self.calls += 1
        if self.calls == self.stop_at:
            raise self.stop
        return types.SimpleNamespace(rss=self.rss)


class MaterialCostChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='material_cost_cpu_fixture_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).absolute()
        self.profile = material.trusted_profile()
        self.profile['fixture_only'] = True
        self.payloads = {}
        for row in self.profile['materials']:
            raw = b'' if row['role'] == 'source_utils_init' else (
                b'E202 synthetic CPU raw: ' + row['role'].encode('ascii'))
            row['bytes'] = len(raw)
            row['sha256'] = hashlib.sha256(raw).hexdigest()
            self.payloads[row['path']] = raw
            path = self.root / row['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.snapshot = dict(profile=dict(synthetic_cpu_fixture=True))
        self.runtime_receipt = dict(status='SYNTHETIC_CPU_RUNTIME_METADATA_ONLY',
            fixture_only=True, actual_authority=False, native_entry_registered=False)

    def originals(self):
        return io.open, material.hashlib, material._plain_info, material._stable_file

    def restored(self, original):
        for before, after in zip(original, self.originals()):
            self.assertIs(after, before)
        self.assertIs(cost._ACTIVE, False)

    def observe(self, process=None, profile=None):
        process = process if process is not None else SyntheticProcess()
        synthetic_psutil = types.SimpleNamespace(Process=lambda pid: process)
        with mock.patch.object(runtime, 'load_psutil', return_value=(
                synthetic_psutil, copy.deepcopy(self.runtime_receipt))) as load:
            result = cost.profile_material_reader(self.root,
                self.profile if profile is None else profile, self.snapshot)
            load.assert_called_once_with(self.snapshot['profile'], self.snapshot, self.root)
        return result

    def test_fixture_all_sixteen_files_preserve_bytes_identity_and_callback_formula(self):
        receipt = self.observe()
        original = receipt['original_material_receipt']
        total = sum(map(len, self.payloads.values()))
        chunks = sum((row['bytes'] + material.CHUNK_BYTES - 1) // material.CHUNK_BYTES
                     for row in self.profile['materials'])
        components = {(row['phase'], row['component']): row for row in receipt['timings']}
        self.assertEqual(receipt['file_open_count'], 32)
        self.assertEqual(receipt['file_closed_count'], 32)
        self.assertEqual(len(receipt['files']), 32)
        self.assertEqual(original['raw_read_passes'], 2)
        self.assertEqual(original['raw_bytes_read_this_pass'], total)
        self.assertEqual(original['cumulative_raw_bytes_read'], total * 2)
        self.assertEqual(original['complete_material_count'], 16)
        self.assertIs(original['fixture_only'], True)
        for row in original['original_files']:
            binding = row['binding']
            path = self.root / binding['path']
            self.assertEqual(binding, next(item for item in self.profile['materials']
                                          if item['path'] == binding['path']))
            self.assertEqual(row['identity'], material._identity(path.stat()))
            self.assertEqual(binding['sha256'], hashlib.sha256(self.payloads[binding['path']]).hexdigest())
        for phase, callbacks in (('capture', 148 + 2 * chunks), ('recheck', 147 + 2 * chunks)):
            self.assertEqual(components[(phase, 'cpu_budget_callback')]['calls'], callbacks)
            self.assertEqual(components[(phase, 'raw_read')]['calls'], chunks)
            self.assertEqual(components[(phase, 'raw_read')]['bytes'], total)
            self.assertEqual(components[(phase, 'raw_sha256_update')]['bytes'], total)
            self.assertEqual(components[(phase, 'raw_sha256_construct')]['calls'], 16)
            self.assertEqual(components[(phase, 'file_open')]['calls'], 16)
            self.assertEqual(components[(phase, 'file_close')]['calls'], 16)
        fixed_chunks = sum((row['bytes'] + material.CHUNK_BYTES - 1) // material.CHUNK_BYTES
                           for row in material.trusted_profile()['materials'])
        self.assertEqual(148 + 2 * fixed_chunks, 3790)
        self.assertEqual((chunks, 148 + 2 * chunks, 147 + 2 * chunks), (15, 178, 177))
        self.assertEqual(receipt['runtime_load_receipt'], self.runtime_receipt)
        for field in ('actual_authority', 'original_native_guard_measured', 'arrays_decoded',
                      'native_clock_or_job_or_original_entry_used'):
            self.assertIs(receipt[field], False)
        self.assertEqual((receipt['gpu_calls'], receipt['model_calls'], receipt['process_launches'],
                          receipt['optimizer_updates']), (0, 0, 0, 0))

    def test_success_restores_all_four_original_instrumentation_objects(self):
        original = self.originals()
        receipt = self.observe()
        self.restored(original)
        self.assertIs(receipt['instrumentation_restored'], True)
        self.assertIs(receipt['original_material_reader_unchanged'], True)
        self.assertIs(receipt['nested_file_totals_are_not_additive_components'], True)
        self.assertEqual([row['name'] for row in receipt['phases']], ['capture', 'recheck'])

    def test_bad_sha_and_failed_enter_close_stream_and_restore_originals(self):
        original = self.originals()
        changed = copy.deepcopy(self.profile)
        changed['materials'][0]['sha256'] = '0' * 64
        with self.assertRaises(material.MaterialError) as caught:
            self.observe(profile=changed)
        partial = caught.exception.material_cost_partial_observation
        self.assertEqual((partial['file_open_count'], partial['file_closed_count']), (1, 1))
        self.restored(original)
        primary = PrimaryStop('synthetic raw stream enter STOP')
        raw_streams = []
        original_open = io.open
        class FailedEnter:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                raise primary
            def close(self):
                return self.stream.close()
            @property
            def closed(self):
                return self.stream.closed
        def open_failed_enter(*args, **kwargs):
            stream = original_open(*args, **kwargs)
            raw_streams.append(stream)
            return FailedEnter(stream)
        with mock.patch.object(io, 'open', open_failed_enter):
            scoped_originals = self.originals()
            with self.assertRaises(PrimaryStop) as stopped:
                self.observe()
            self.assertIs(stopped.exception, primary)
            self.restored(scoped_originals)
        self.restored(original)
        self.assertEqual(len(raw_streams), 1)
        self.assertTrue(all(stream.closed for stream in raw_streams))
        self.assertEqual((primary.material_cost_partial_observation['file_open_count'],
                          primary.material_cost_partial_observation['file_closed_count']), (1, 1))

    def test_guard_baseexception_inside_with_keeps_first_object_and_closes(self):
        primary = PrimaryStop('original synthetic CPU guard STOP')
        process = SyntheticProcess(stop_at=6, stop=primary)
        original = self.originals()
        with self.assertRaises(PrimaryStop) as caught:
            self.observe(process)
        self.assertIs(caught.exception, primary)
        self.assertEqual(process.calls, 6)
        partial = primary.material_cost_partial_observation
        self.assertEqual((partial['file_open_count'], partial['file_closed_count']), (1, 1))
        self.assertEqual(partial['files'], [])
        self.assertFalse(any(row['component'] == 'raw_read' for row in partial['timings']))
        self.restored(original)

    def test_scoped_open_refuses_foreign_path_or_nonraw_mode_before_original_io(self):
        declared = self.root / self.profile['materials'][0]['path']
        for path, mode in ((self.root / 'undeclared.raw', 'rb'), (declared, 'r')):
            with self.subTest(path=str(path), mode=mode):
                def unexpected_capture(*args, **kwargs):
                    io.open(path, mode)
                with mock.patch.object(io, 'open', side_effect=AssertionError('Original I/O must not run')) as opened, \
                        mock.patch.object(material, 'capture_material_files', unexpected_capture):
                    original = self.originals()
                    with self.assertRaisesRegex(ValueError, 'Only the original declared raw'):
                        self.observe()
                    opened.assert_not_called()
                    self.restored(original)

    def test_single_scope_and_cooperative_fixed_budget_refusals_have_no_authority(self):
        original = self.originals()
        for active, count in ((True, 1), (False, 2)):
            with self.subTest(active=active, python_threads=count):
                with mock.patch.object(cost, '_ACTIVE', active), \
                        mock.patch.object(cost.threading, 'active_count', return_value=count), \
                        mock.patch.object(runtime, 'load_psutil', side_effect=AssertionError('Gate precedes runtime')):
                    with self.assertRaisesRegex(ValueError, 'One single-threaded'):
                        cost.profile_material_reader(self.root, self.profile, self.snapshot)
        self.restored(original)
        with self.assertRaisesRegex(ValueError, 'RSS bound exceeded') as rss_error:
            self.observe(SyntheticProcess(rss=(512 << 20) + 1))
        self.assertEqual(rss_error.exception.material_cost_partial_observation['file_open_count'], 0)
        self.restored(original)
        ticks = iter((0, 0, 0, 60 * 1000000000, 60 * 1000000000))
        with mock.patch.object(cost.time, 'perf_counter_ns', side_effect=lambda: next(ticks)):
            with self.assertRaisesRegex(ValueError, 'fixed CPU profiling deadline') as deadline_error:
                self.observe()
        partial = deadline_error.exception.material_cost_partial_observation
        self.assertEqual(partial['file_open_count'], 0)
        self.assertEqual((partial['fixed_cpu_wall_seconds'], partial['fixed_cpu_rss_bytes']), (60, 512 << 20))
        self.assertIs(partial['actual_authority'], False)
        self.restored(original)
        receipt = self.observe(SyntheticProcess(rss=512 << 20))
        self.assertIs(receipt['cpu_deadline_starts_after_runtime_setup'], True)
        self.assertIs(receipt['blocking_read_or_query_cannot_be_interrupted_by_this_callback'], True)
        self.assertIs(receipt['python_thread_count_check_is_not_os_isolation'], True)
        self.assertEqual(receipt['cpu_deadline_kind'], 'COOPERATIVE_CALLBACK_ONLY_NOT_OS_WATCHDOG')


if __name__ == '__main__':
    unittest.main()
