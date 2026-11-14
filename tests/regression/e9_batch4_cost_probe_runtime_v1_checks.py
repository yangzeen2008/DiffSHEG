"""CPU-only injected controls for the one-shot cold-window cost probe."""
from __future__ import annotations

import contextlib
import copy
import errno
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import run_e9_batch4_cost_probe_v1 as probe


class Clock:
    def __init__(self):
        self.value = 10.
    def __call__(self):
        return self.value
    def advance(self, value):
        self.value += value


def resources():
    return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=1)


def saved_bank():
    # Only the already-open CPU bank/archive, after production binding checks.
    contract = probe.contract_module()
    protocol = contract.make_protocol()
    return contract.load_bank(protocol)


class Backend:
    def __init__(self, bank, monitor, clock):
        self.array = bank['seed144123'][:, 0].copy()
        self.monitor, self.clock = monitor, clock
        self.calls, self.hash_calls, self.readonly_checks = [], 0, 0
        self.nfe, self.changed_hash = 200, False
    def prepare(self, wi, prefix):
        self.calls.append(('prepare', wi, prefix))
        self.clock.advance(.4)
        return None
    def seed(self, seed):
        self.calls.append(('seed', seed))
    def synchronize(self):
        self.calls.append(('sync',))
    def sample(self, steps, prepared):
        self.calls.append(('sample', steps))
        for _ in range(self.nfe):
            self.monitor.before_forward()
        self.clock.advance(1.25)
        return self.array
    def to_numpy(self, prediction):
        self.clock.advance(.5)
        return prediction
    def state_hash(self):
        self.hash_calls += 1
        return ('changed' if self.changed_hash and self.hash_calls == 2 else
                '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5')
    def assert_readonly(self):
        self.readonly_checks += 1


class ProbeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.archive = saved_bank()
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.clock = Clock()
        self.events = []
        self.monitor = probe.ProbeMonitor(clock=self.clock, started=10., caps=probe.CAPS,
            resource_reader=resources, heartbeat=lambda stage, res, now: self.events.append((stage, now)))
        self.journal = probe.Batch4Journal(self.directory / 'milestones', self.monitor, fixture_only=True)
        self.backend = Backend(self.archive, self.monitor, self.clock)
    def tearDown(self):
        self.temp.cleanup()
    def run_probe(self):
        return probe.run_probe(self.bank, self.archive, self.backend, self.monitor, self.journal, clock=self.clock)
    def test_exact_one_cold_window_and_calls(self):
        result = self.run_probe()
        self.assertEqual(result['field_calls'], 200)
        self.assertEqual(self.backend.calls.count(('sample', 50)), 1)
        self.assertEqual(self.backend.calls[0], ('prepare', 0, None))
        self.assertIn(('seed', 144123), self.backend.calls)
        self.assertEqual(self.journal.window_count, 1)
        self.assertEqual(self.journal.chain_count, 0)
    def test_timing_excludes_prepare_d2h_and_save(self):
        self.assertEqual(self.run_probe()['sampling_seconds'], 1.25)
        self.assertGreater(self.monitor.receipt()['inclusive_elapsed_seconds'], 1.25)
    def test_every_entered_nfe_number_observed(self):
        self.run_probe()
        values = [stage for stage, _ in self.events if stage.startswith('sampling_nfe_entered_')]
        self.assertEqual(values, ['sampling_nfe_entered_%03d' % i for i in range(1, 201)])
    def test_call_201_refused_before_evaluation(self):
        self.backend.nfe = 201
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'before next evaluation'):
            self.run_probe()
        self.assertEqual(self.monitor.field_calls, 200)
        self.assertFalse((self.journal.output / 'window_0001_complete.json').exists())
    def test_199_calls_not_completed(self):
        self.backend.nfe = 199
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Exactly 200'):
            self.run_probe()
        self.assertFalse((self.journal.output / 'window_0001_complete.json').exists())
    def test_bitwise_output_replay(self):
        self.assertTrue(self.run_probe()['bitwise_first_window_replay'])
    def test_one_bit_mismatch_saved_but_not_replay_accepted(self):
        self.backend.array.view(np.uint32).flat[0] ^= 1
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'bitwise replay'):
            self.run_probe()
        rows = probe.inspect_milestones(self.journal.output)
        self.assertEqual(len(rows), 1)
        self.assertFalse((self.journal.output / 'readonly_replay_complete.json').exists())
    def test_archived_identity_fails_before_sampling(self):
        changed = {key: value.copy() for key, value in self.archive.items()}
        changed['seed144123'].view(np.uint32).flat[0] ^= 1
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'raw identity'):
            probe.run_probe(self.bank, changed, self.backend, self.monitor, self.journal, clock=self.clock)
        self.assertEqual(self.monitor.field_calls, 0)
    def test_hash_after_failure_leaves_output_durable(self):
        self.backend.changed_hash = True
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'parameters or buffers'):
            self.run_probe()
        self.assertEqual(len(probe.inspect_milestones(self.journal.output)), 1)
        self.assertFalse((self.journal.output / 'readonly_replay_complete.json').exists())
    def test_save_precedes_model_hash_after(self):
        original = self.backend.state_hash
        def state_hash():
            if self.backend.hash_calls == 1:
                self.assertTrue((self.journal.output / 'window_0001_output.npz').is_file())
                self.assertTrue((self.journal.output / 'window_0001_complete.json').is_file())
            return original()
        self.backend.state_hash = state_hash
        self.run_probe()
    def test_deadline_at_120_refused(self):
        self.clock.advance(120.)
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'wall budget'):
            self.monitor.check()
    def test_host_rss_boundary(self):
        self.monitor.resource_reader = lambda: {**resources(), 'host_rss_bytes': 8 << 30}
        self.monitor.check()
        self.monitor.resource_reader = lambda: {**resources(), 'host_rss_bytes': (8 << 30) + 1}
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'host_rss_bytes'):
            self.monitor.check()
    def test_cuda_boundary(self):
        self.monitor.resource_reader = lambda: {**resources(), 'cuda_allocated_bytes': 2 << 30, 'cuda_reserved_bytes': 2 << 30}
        self.monitor.check()
        self.monitor.resource_reader = lambda: {**resources(), 'cuda_allocated_bytes': (2 << 30) + 1, 'cuda_reserved_bytes': (2 << 30) + 1}
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'cuda_allocated_bytes'):
            self.monitor.check()
    def test_export_cap_includes_encoded_bytes(self):
        self.monitor.raw_export_bytes = (32 << 20) - 1
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'export budget'):
            self.journal.publish('fixture.bin', b'xx')
        self.assertFalse((self.journal.output / 'fixture.bin').exists())
    def test_pending_does_not_admit_observation(self):
        (self.journal.output / 'window_0001_output.npz.pending').write_bytes(b'unfinished')
        self.assertEqual(probe.inspect_milestones(self.journal.output), [])
    def test_publication_failure_removes_final_keeps_pending(self):
        original = self.monitor.check
        def check(stage=None):
            if stage == 'milestone_published':
                raise probe.core.IncompleteRun('fixture stop after link')
            return original(stage)
        self.monitor.check = check
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'fixture stop'):
            self.journal.publish('fixture.bin', b'data')
        self.assertFalse((self.journal.output / 'fixture.bin').exists())
        self.assertTrue((self.journal.output / 'fixture.bin.pending').exists())
    def test_tampered_sealed_npz_refused(self):
        self.run_probe()
        with (self.journal.output / 'window_0001_output.npz').open('ab') as stream:
            stream.write(b'x')
        with self.assertRaisesRegex(RuntimeError, 'identity changed'):
            probe.inspect_milestones(self.journal.output)
    def test_wrong_shape_rejected(self):
        self.backend.array = np.zeros((2, 33, 192), np.float32)
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'float32'):
            self.run_probe()
    def test_wrong_dtype_rejected(self):
        self.backend.array = self.backend.array.astype(np.float64)
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'float32'):
            self.run_probe()
    def test_nonfinite_output_rejected(self):
        self.backend.array.flat[0] = np.nan
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'float32'):
            self.run_probe()
    def test_zero_duration_rejected(self):
        self.clock.advance = lambda value: None
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Positive synchronized'):
            self.run_probe()
    def test_fresh_journal_refuses_existing(self):
        with self.assertRaises(FileExistsError):
            probe.Batch4Journal(self.journal.output, self.monitor, fixture_only=True)
    def test_fixed_new_output_accepted(self):
        self.assertEqual(probe.confined_output(ROOT / probe.OUT_REL / 'runtime'), ROOT / probe.OUT_REL / 'runtime')
    def test_old_e167_scope_rejected(self):
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'single-window runtime'):
            probe.confined_output(ROOT / probe.core.contract_module().OUT_REL / 'runtime')
    def test_new_nested_escape_rejected(self):
        with self.assertRaises(probe.core.IncompleteRun):
            probe.confined_output(ROOT / probe.OUT_REL / 'runtime' / 'elsewhere')
    def test_unready_admission_before_torch(self):
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'not ready'):
            probe.core.require_execution_ready({'execution_ready': False})
        self.assertNotIn('torch', sys.modules)
    def test_invalid_json_duplicate_rejected(self):
        path = self.directory / 'duplicate.json'
        path.write_text('{"a":1,"a":2}', encoding='utf-8')
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Duplicate'):
            probe.read_json(path)
    def test_invalid_json_nan_rejected(self):
        path = self.directory / 'nan.json'
        path.write_text('{"a":NaN}', encoding='utf-8')
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Nonfinite'):
            probe.read_json(path)
    def test_partial_parent_seal_does_not_promote_window(self):
        self.run_probe()
        protocol = self.directory / 'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        probe.core.write_new_json(self.directory / 'execution_started.json', dict(protocol_sha256=probe.core.file_hash(protocol)))
        receipt = dict(completed=False, cleanup_verified=True, status='STOP_INCOMPLETE', stop_reason='AGGREGATE_WALL_DEADLINE')
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertEqual(result['completed_windows'], 1)
        self.assertEqual(result['proven_field_calls_through_last_completed_window'], 200)
        self.assertIsNone(result['actual_field_calls'])
        self.assertTrue(result['bitwise_first_window_replay'])
        self.assertTrue(result['state_unchanged'])
    def test_partial_parent_without_window(self):
        protocol = self.directory / 'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        probe.core.write_new_json(self.directory / 'execution_started.json', dict(protocol_sha256=probe.core.file_hash(protocol)))
        result = probe.terminal_manifest(self.directory, protocol, dict(completed=False, cleanup_verified=True), started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertEqual(result['completed_windows'], 0)
        self.assertIsNone(result['bitwise_first_window_replay'])
        self.assertIsNone(result['state_unchanged'])
    def terminal_fixture(self):
        result = self.run_probe()
        protocol = self.directory / 'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        sha = probe.core.file_hash(protocol)
        probe.core.write_new_json(self.directory / 'execution_started.json', dict(protocol_sha256=sha))
        probe.core.write_new_json(self.directory / 'worker_report.json',
                                  {**result, 'protocol_sha256': sha, 'nonce': 'cpu_fixture_owned', 'worker_pid': 123})
        probe.core.write_new_json(self.directory / 'worker_finish.json', dict(schema_version=1,
            nonce='cpu_fixture_owned', pid=123, status='WORKER_COMPLETE_REQUIRES_REVIEW',
            case_ids=[probe.CASE_ID], optimizer_updates=0, training_authorized=False, heartbeat_seq=1))
        receipt = dict(completed=True, cleanup_verified=True, status='WORKER_COMPLETE_REQUIRES_REVIEW',
                       nonce='cpu_fixture_owned', pid=123, telemetry_pid=123, heartbeat_seq=1, optimizer_updates=0,
                       training_authorized=False, finish_sha256=probe.core.file_hash(self.directory / 'worker_finish.json'))
        return protocol, receipt
    def test_complete_parent_requires_all_readonly_replay_bindings(self):
        protocol, receipt = self.terminal_fixture()
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertTrue(result['completed'])
        self.assertEqual(result['status'], probe.COMPLETE)
        self.assertEqual(result['actual_field_calls'], 200)
        self.assertIn('milestones/window_0001_output.npz', result['inventory'])
    def test_complete_without_cleanup_refused_as_partial(self):
        protocol, receipt = self.terminal_fixture()
        receipt['cleanup_verified'] = False
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertTrue(result['bitwise_first_window_replay'])
    def test_complete_after_deadline_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        self.clock.advance(120.)
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertTrue(result['state_unchanged'])
    def test_finish_sha_changed_refused(self):
        protocol, receipt = self.terminal_fixture()
        receipt['finish_sha256'] = '0' * 64
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'finish binding'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
    def test_sealed_readonly_identity_changed_refused(self):
        protocol, receipt = self.terminal_fixture()
        path = self.journal.output / 'readonly_replay_complete.json'
        value = json.loads(path.read_text())
        value['model_hash_after'] = '0' * 64
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'readonly/replay identity'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
    def test_parent_protocol_changed_rejected(self):
        protocol = self.directory / 'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        probe.core.write_new_json(self.directory / 'execution_started.json', dict(protocol_sha256='a' * 64))
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'raw protocol identity'):
            probe.terminal_manifest(self.directory, protocol, dict(completed=False), started=10., clock=self.clock)
    def test_owned_cpu_hard_stop_leaves_started_observation(self):
        from utils.rollout_process_supervisor import supervise_worker
        output = self.directory / 'owned_stop'
        command = [sys.executable, '-B', '-c', 'import os,pathlib,time; p=pathlib.Path(os.environ["DIFFSHEG_SUPERVISOR_DIR"]); (p/"unsealed_fixture_started.txt").write_text("CPU only, no complete output"); time.sleep(60)']
        receipt = supervise_worker(command, output, dict(wall_time_seconds=.5,
            case_wall_time_seconds=.5, host_rss_bytes=256 << 20, cuda_allocated_bytes=1,
            cpu_gradient_storage_bytes=1, case_ids=['cpu_only_fixture']))
        self.assertFalse(receipt['completed'])
        self.assertTrue(receipt['cleanup_verified'])
        self.assertEqual(receipt['remaining_running_pids'], [])
        self.assertEqual(receipt['stop_reason'], 'AGGREGATE_WALL_DEADLINE')
        self.assertTrue((output / 'unsealed_fixture_started.txt').exists())
        self.assertNotIn('torch', sys.modules)
    def permission_error(self, number=5):
        error = PermissionError(errno.EACCES, 'CPU fixture sharing refusal')
        error.winerror = number
        return error
    def writer(self, replace, *, stop_reader=lambda: False, windows=True):
        return probe.bounded_replace_telemetry(self.directory / 'heartbeat.json', {'fixture_only': True},
            started=10., stop_reader=stop_reader, clock=self.clock,
            sleeper=self.clock.advance, replace=replace, windows=windows)
    def test_transient_sharing_failures_then_success(self):
        calls = []
        def replace(source, target):
            calls.append(1)
            if len(calls) <= 2:
                raise self.permission_error()
            os.replace(source, target)
        self.assertEqual(self.writer(replace), 3)
        self.assertAlmostEqual(self.clock() - 10., .015)
        self.assertEqual(json.loads((self.directory / 'heartbeat.json').read_text()), {'fixture_only': True})
        self.assertEqual(list(self.directory.glob('*.tmp')), [])
    def test_persistent_sharing_fails_after_exact_five_attempts(self):
        calls = []
        def replace(source, target):
            calls.append(1)
            raise self.permission_error(32)
        with self.assertRaises(PermissionError):
            self.writer(replace)
        self.assertEqual(len(calls), 5)
        self.assertAlmostEqual(self.clock() - 10., .075)
        self.assertFalse((self.directory / 'heartbeat.json').exists())
        self.assertEqual(list(self.directory.glob('*.tmp')), [])
    def test_nonsharing_oserror_is_never_retried(self):
        calls = []
        def replace(source, target):
            calls.append(1)
            raise OSError(errno.ENOSPC, 'CPU fixture disk failure')
        with self.assertRaises(OSError):
            self.writer(replace)
        self.assertEqual(len(calls), 1)
    def test_posix_access_denied_is_never_retried(self):
        calls = []
        def replace(source, target):
            calls.append(1)
            raise self.permission_error()
        with self.assertRaises(PermissionError):
            self.writer(replace, windows=False)
        self.assertEqual(len(calls), 1)
    def test_unsupported_windows_error_is_never_retried(self):
        calls = []
        def replace(source, target):
            calls.append(1)
            raise self.permission_error(123)
        with self.assertRaises(PermissionError):
            self.writer(replace)
        self.assertEqual(len(calls), 1)
    def test_wall_deadline_refuses_before_first_write(self):
        self.clock.advance(120.)
        calls = []
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'wall budget'):
            self.writer(lambda source, target: calls.append(1))
        self.assertEqual(calls, [])
    def test_retry_wait_cannot_extend_deadline(self):
        self.clock.advance(119.999)
        calls = []
        def replace(source, target):
            calls.append(1)
            raise self.permission_error()
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'retry wait'):
            self.writer(replace)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(self.clock(), 129.999)
    def test_owned_stop_interrupts_retry_without_new_attempt(self):
        stopped = False
        calls = []
        def replace(source, target):
            nonlocal stopped
            calls.append(1)
            stopped = True
            raise self.permission_error()
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'supervisor requested stop'):
            self.writer(replace, stop_reader=lambda: stopped)
        self.assertEqual(len(calls), 1)
    def test_exclusive_telemetry_new_file_is_complete_json(self):
        self.assertEqual(self.writer(os.replace), 1)
        self.assertEqual(json.loads((self.directory / 'heartbeat.json').read_text()), {'fixture_only': True})
    def test_old_v1_scope_rejected(self):
        with self.assertRaises(probe.core.IncompleteRun):
            probe.confined_output(ROOT / 'bvh_output/official_diffsheg/e9_single_window_cost_probe_v1/runtime')

    def write_fixture_json(self, path, changes):
        value = probe.read_json(path)
        value.update(changes)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_all_26112_coordinates_preserved_in_new_journal(self):
        self.run_probe()
        rows = probe.inspect_milestones(self.journal.output, fixture_only=True)
        with np.load(self.journal.output/rows[0]['output']['path'], allow_pickle=False) as arrays:
            output = arrays['output']
        self.assertEqual(output.size, 26112)
        self.assertTrue(probe.core.same_float32_bytes(output, self.archive['seed144123'][:, 0]))
        self.assertEqual(rows[0]['schema'], probe.JOURNAL_SCHEMA)

    def test_old_two_clip_output_rejected(self):
        self.backend.array = self.backend.array[:2].copy()
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'float32'):
            self.run_probe()
        self.assertFalse((self.journal.output/'window_0001_complete.json').exists())

    def test_old_two_clip_archive_rejected_before_any_forward(self):
        archive = {key: value[:2] for key, value in self.archive.items()}
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'archive|Archived'):
            probe.run_probe(self.bank, archive, self.backend, self.monitor, self.journal, clock=self.clock)
        self.assertEqual(self.monitor.field_calls, 0)

    def test_model_identity_before_mismatch_refuses_all_forward(self):
        self.backend.state_hash = lambda: 'a'*64
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'before sampling'):
            self.run_probe()
        self.assertEqual(self.monitor.field_calls, 0)
        self.assertFalse((self.journal.output/'window_0001_started.json').exists())

    def test_prepare_seed_initial_sync_outside_post_sync_inside_timer(self):
        original = self.backend.synchronize
        calls = []
        def synchronize():
            calls.append(1)
            self.clock.advance(7 if len(calls) == 1 else 3)
            return original()
        self.backend.synchronize = synchronize
        result = self.run_probe()
        self.assertEqual(result['sampling_seconds'], 4.25)
        self.assertAlmostEqual(result['sampling_substage_seconds']['condition_prepare_seed_initial_synchronize'], 7.4)
        self.assertEqual(len(calls), 2)

    def test_slow_d2h_consumes_original_inclusive_deadline(self):
        def slow_copy(prediction):
            self.clock.advance(119)
            return prediction
        self.backend.to_numpy = slow_copy
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'wall budget'):
            self.run_probe()
        self.assertEqual(self.monitor.field_calls, 200)
        self.assertFalse((self.journal.output/'window_0001_complete.json').exists())

    def test_slow_hash_after_preserves_completed_window_but_not_readonly(self):
        original = self.backend.state_hash
        def slow_hash():
            if self.backend.hash_calls == 1:
                self.clock.advance(120)
            return original()
        self.backend.state_hash = slow_hash
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'wall budget'):
            self.run_probe()
        self.assertEqual(len(probe.inspect_milestones(self.journal.output, fixture_only=True)), 1)
        self.assertFalse((self.journal.output/'readonly_replay_complete.json').exists())

    def test_fixture_cannot_enter_real_terminal(self):
        protocol, receipt = self.terminal_fixture()
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Fixture'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock)

    def test_old_journal_schema_refused(self):
        self.run_probe()
        self.write_fixture_json(self.journal.output/'window_0001_complete.json', {'schema': 'e9_solver_comparison_durable_v2'})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'schema'):
            probe.inspect_milestones(self.journal.output)

    def test_changed_schedule_refused_before_parent_promotion(self):
        self.run_probe()
        self.write_fixture_json(self.journal.output/'window_0001_complete.json', {'seed': 244123})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'schedule'):
            probe.inspect_milestones(self.journal.output)

    def test_boolean_window_index_refused(self):
        self.run_probe()
        self.write_fixture_json(self.journal.output/'window_0001_complete.json', {'window_index': False})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'schedule'):
            probe.inspect_milestones(self.journal.output)

    def test_replay_hash_claim_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        self.write_fixture_json(self.journal.output/'first_window_replay.json', {'expected_normalized_sha256': '0'*64})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Replay acceptance'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_worker_sampling_time_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        self.write_fixture_json(self.directory/'worker_report.json', {'sampling_seconds': 1.5})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'timing/window binding'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_worker_zero_update_boolean_refused(self):
        protocol, receipt = self.terminal_fixture()
        self.write_fixture_json(self.directory/'worker_report.json', {'optimizer_updates': False})
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'integer: optimizer_updates'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_worker_resource_counter_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        path = self.directory/'worker_report.json'
        record = probe.read_json(path)
        record['resources']['actual_field_calls'] = 199
        path.write_text(json.dumps(record), encoding='utf-8')
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Resource snapshot bounds'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_success_snapshot_resource_overrun_refused(self):
        protocol, receipt = self.terminal_fixture()
        path = self.directory/'worker_report.json'
        record = probe.read_json(path)
        record['resources']['peak_host_rss_bytes'] = (8 << 30)+1
        path.write_text(json.dumps(record), encoding='utf-8')
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Resource snapshot bounds'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_success_missing_cleanup_arrays_accepted(self):
        protocol, receipt = self.terminal_fixture()
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertTrue(result['completed'])

    def test_success_running_pids_nonempty_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        receipt['remaining_running_pids'] = [123]
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertIsNone(result['actual_field_calls'])

    def test_success_zombie_pids_none_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        receipt['remaining_zombie_pids'] = None
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])

    def test_success_cleanup_errors_scalar_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        receipt['cleanup_errors'] = 0
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])

    def test_success_pending_export_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        (self.directory/'worker_report.json.pending').write_bytes(b'uncommitted')
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertIn('worker_report.json.pending', result['pending_files'])

    def test_success_failure_marker_is_partial(self):
        protocol, receipt = self.terminal_fixture()
        probe.core.write_new_json(self.directory/'failure.json', {'fixture_only': True})
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])

    def test_owned_finish_nonce_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        receipt['nonce'] = 'other_cpu_fixture'
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Owned finish identity'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_owned_finish_heartbeat_seq_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        receipt['heartbeat_seq'] = 2
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Owned finish identity'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_root_json_export_bytes_reserved(self):
        path = self.directory/'worker_report.json'
        probe.publish_json(path, {'fixture_only': True}, self.monitor)
        self.assertEqual(self.monitor.raw_export_bytes, path.stat().st_size)
        self.assertFalse(path.with_name(path.name+'.pending').exists())

    def test_root_json_failure_removes_final_keeps_pending(self):
        original = self.monitor.check
        def check(stage=None):
            if stage == 'root_artifact_published':
                raise probe.core.IncompleteRun('fixture after root publication')
            return original(stage)
        self.monitor.check = check
        path = self.directory/'worker_report.json'
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'fixture after root'):
            probe.publish_json(path, {'fixture_only': True}, self.monitor)
        self.assertFalse(path.exists())
        self.assertTrue(path.with_name(path.name+'.pending').exists())

    def test_final_finish_seq_has_one_last_heartbeat(self):
        prior = len(self.events)
        path = self.directory/'worker_finish.json'
        probe.publish_finish(path, dict(heartbeat_seq=prior+1, fixture_only=True), self.monitor)
        self.assertEqual(len(self.events), prior+1)
        self.assertEqual(probe.read_json(path)['heartbeat_seq'], len(self.events))
        self.assertEqual(self.monitor.raw_export_bytes, path.stat().st_size)

    def test_final_finish_stop_after_save_never_promotes(self):
        checks = []
        def stop_reader():
            checks.append(1)
            return len(checks) >= 3
        self.monitor.stop_reader = stop_reader
        path = self.directory/'worker_finish.json'
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Owned stop'):
            probe.publish_finish(path, dict(heartbeat_seq=1, fixture_only=True), self.monitor)
        self.assertFalse(path.exists())
        self.assertTrue(path.with_name(path.name+'.pending').exists())

    def test_default_cli_validates_without_torch_or_output(self):
        protocol = probe.make_protocol()
        path = self.directory/'cpu_protocol.json'
        probe.core.write_new_json(path, protocol)
        output = self.directory/'never_output'
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            probe.main(['--protocol', str(path), '--output', str(output)])
        value = json.loads(captured.getvalue())
        self.assertEqual(value['status'], 'PROTOCOL_VALIDATED_NO_EXECUTION')
        self.assertFalse(value['torch_imported'])
        self.assertFalse(value['output_written'])
        self.assertFalse(output.exists())
        self.assertNotIn('torch', sys.modules)

    def test_unready_execute_refuses_before_output_and_torch(self):
        path = self.directory/'cpu_protocol.json'
        probe.core.write_new_json(path, probe.make_protocol())
        output = self.directory/'never_output'
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'not ready'):
            probe.execute(path, output)
        self.assertFalse(output.exists())
        self.assertNotIn('torch', sys.modules)

    def test_unready_worker_refuses_before_output_and_torch(self):
        path = self.directory/'cpu_protocol.json'
        probe.core.write_new_json(path, probe.make_protocol())
        output = self.directory/'never_output'
        with self.assertRaisesRegex(probe.contract_module().ContractError, 'ready|unready'):
            probe.worker(path, output)
        self.assertFalse(output.exists())
        self.assertNotIn('torch', sys.modules)

    def test_parent_publication_expiring_deadline_never_complete(self):
        protocol, receipt = self.terminal_fixture()
        original = probe.os.link
        def link(source, target):
            original(source, target)
            self.clock.advance(120)
        with mock.patch.object(probe.os, 'link', side_effect=link):
            with self.assertRaisesRegex(probe.core.IncompleteRun, 'final publication'):
                probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertFalse((self.directory/'terminal_manifest.json').exists())
        self.assertTrue((self.directory/'terminal_manifest.json.pending').exists())

    def test_owned_redirector_leader_distinct_from_telemetry_worker_accepted(self):
        protocol, receipt = self.terminal_fixture()
        receipt['pid'] = 124
        self.assertEqual(receipt['telemetry_pid'],123)
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertTrue(result['completed'])

    def test_owned_telemetry_pid_mismatch_refused(self):
        protocol, receipt = self.terminal_fixture()
        receipt['telemetry_pid'] = 125
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Owned finish identity'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_owned_telemetry_pid_missing_refused(self):
        protocol, receipt = self.terminal_fixture()
        del receipt['telemetry_pid']
        with self.assertRaisesRegex(probe.core.IncompleteRun, 'Owned finish identity'):
            probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)

    def test_sampling_interruption_after_entered_hook_not_completed(self):
        def interrupted_sample(steps, prepared):
            for _ in range(17):
                self.monitor.before_forward()
            raise probe.core.IncompleteRun('CPU fixture incomplete actual forward')
        self.backend.sample = interrupted_sample
        with self.assertRaisesRegex(probe.core.IncompleteRun,'incomplete actual forward'):
            self.run_probe()
        self.assertEqual(self.monitor.field_calls,17)
        self.assertEqual(probe.inspect_milestones(self.journal.output),[])
        self.assertTrue((self.journal.output/'window_0001_started.json').exists())

    def test_readonly_and_worker_resource_deltas_individually_accepted(self):
        protocol, receipt = self.terminal_fixture()
        path = self.directory/'worker_report.json'
        record = probe.read_json(path)
        record['resources']['raw_export_bytes'] += 1000
        record['resources']['inclusive_elapsed_seconds'] += .01
        path.write_text(json.dumps(record),encoding='utf-8')
        result = probe.terminal_manifest(self.directory, protocol, receipt, started=10., clock=self.clock, fixture_only=True)
        self.assertTrue(result['completed'])


class ArrayTensor(np.ndarray):
    """A NumPy double implementing only cold-prepare tensor operations."""
    def long(self):
        return self.astype(np.int64).view(ArrayTensor)
    def float(self):
        return self.astype(np.float32).view(ArrayTensor)


class ShapeChecks(unittest.TestCase):
    def backend(self):
        backend = object.__new__(probe.Batch4TorchBackend)
        def zeros(shape, *, dtype, device):
            return np.zeros(shape, dtype=dtype).view(ArrayTensor)
        def full(shape, value, *, dtype, device):
            return np.full(shape, value, dtype=dtype).view(ArrayTensor)
        def one_hot(values, *, num_classes):
            return np.eye(num_classes, dtype=np.int64)[values].view(ArrayTensor)
        backend.torch = SimpleNamespace(float32=np.float32, bool=np.bool_, long=np.int64,
            zeros=zeros, full=full, no_grad=contextlib.nullcontext,
            nn=SimpleNamespace(functional=SimpleNamespace(one_hot=one_hot)))
        backend.device = 'cpu_fixture_only'
        backend.opt = SimpleNamespace(speaker_dim=5, PE='fixture', batch_size=4)
        backend.mel = np.zeros((4,16,34,128), np.float32).view(ArrayTensor)
        backend.hubert = np.zeros((4,16,34,1024), np.float32).view(ArrayTensor)
        backend.speaker = np.array([0,1,2,3], np.int32)[:,None,None]*np.ones((4,16,1), np.int32)
        backend.speaker = backend.speaker.view(ArrayTensor)
        backend.model = object()
        return backend

    def test_prepare_all_four_conditions_lengths_speakers_without_prefix(self):
        backend = self.backend()
        prepared = backend.prepare(0, None)
        self.assertEqual(prepared['condition']['gt'].shape, (4,34,192))
        self.assertEqual(prepared['condition']['outpainting_mask'].shape, (4,34,192))
        self.assertFalse(prepared['condition']['outpainting_mask'].any())
        self.assertFalse(prepared['condition']['gt'].any())
        self.assertEqual(prepared['kwargs']['length'].tolist(), [34,34,34,34])
        self.assertEqual(prepared['kwargs']['audio_emb'].shape, (4,34,128))
        self.assertEqual(prepared['kwargs']['add_cond']['pretrain_aud_feat'].shape, (4,34,1024))
        self.assertEqual(prepared['kwargs']['person_id'].argmax(1).tolist(), [0,1,2,3])
        self.assertEqual(probe.core.SHAPE, (2,34,192))
        self.assertNotIn('torch', sys.modules)

    def test_prepare_rejects_prefix_later_window_and_boolean_index(self):
        backend = self.backend()
        for wi, prefix in ((1,None), (False,None), (0,np.zeros((4,20,192),np.float32))):
            with self.subTest(wi=wi):
                with self.assertRaises(probe.core.IncompleteRun):
                    backend.prepare(wi, prefix)

    def test_sample_passes_four_batch_shape_once_without_global_mutation(self):
        backend = self.backend()
        prepared = backend.prepare(0,None)
        calls = []
        def sample(model, shape, **kwargs):
            calls.append((model, shape, kwargs))
            return np.zeros(shape,np.float32)
        backend.diffusion = SimpleNamespace(sample_steps=0, sample_with_inpaint=sample)
        output = backend.sample(50,prepared)
        self.assertEqual(output.shape,(4,34,192))
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][1],(4,34,192))
        self.assertIs(calls[0][2]['model_kwargs'], prepared['kwargs'])
        self.assertEqual(backend.diffusion.sample_steps,50)
        self.assertEqual(probe.core.SHAPE,(2,34,192))
        self.assertNotIn('torch',sys.modules)

    def test_sample_rejects_any_non50_schedule(self):
        backend = self.backend()
        for steps in (25, 50., True):
            with self.subTest(steps=steps):
                with self.assertRaises(probe.core.IncompleteRun):
                    backend.sample(steps,{})

    def test_backend_unready_gate_before_bank_or_torch(self):
        with self.assertRaisesRegex(probe.core.IncompleteRun,'not ready'):
            probe.Batch4TorchBackend({'execution_ready':False}, {}, None)
        self.assertNotIn('torch',sys.modules)

    def test_backend_rejects_two_conditions_before_base_torch_loader(self):
        protocol = dict(execution_ready=True,target_preflight=dict(status='FROZEN_TARGET_PREFLIGHT_READY',
            readonly_inference_authorized=True))
        with self.assertRaisesRegex(probe.core.IncompleteRun,'batch4 feature/stat'):
            probe.Batch4TorchBackend(protocol, {'mel':np.zeros((2,16,34,128),np.float32)},None)
        self.assertNotIn('torch',sys.modules)

    def test_contract_runtime_constants_identical_and_old_globals_unchanged(self):
        contract = probe.contract_module()
        self.assertEqual(probe.TIMING_SCOPE,contract.TIMING_SCOPE)
        self.assertEqual(probe.CAPS,contract.CAPS)
        self.assertEqual(probe.SCHEMA,contract.SCHEMA)
        self.assertEqual(probe.OUT_REL,contract.OUT_REL)
        self.assertEqual(probe.EXPECTED_HASH,contract.EXPECTED_RAW_SHA)
        self.assertEqual(probe.HEARTBEAT_WRITE_POLICY,contract.HEARTBEAT_WRITE_POLICY)
        self.assertEqual(probe.core.SHAPE,(2,34,192))
        self.assertEqual(probe.core.EXPECTED_CALLS,29100)
        self.assertNotIn('torch',sys.modules)


if __name__ == '__main__':
    unittest.main(verbosity=2)
