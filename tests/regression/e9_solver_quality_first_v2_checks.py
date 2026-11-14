"""CPU-only injected regression checks for complete quality-first scheduling."""
from __future__ import annotations

import copy
import errno
import json
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import run_e9_solver_quality_first_v2 as run


class Clock:
    def __init__(self):
        self.value = 10.
    def __call__(self):
        return self.value
    def advance(self, amount):
        self.value += amount


def resources():
    return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=1)


def bank():
    with np.load(ROOT / 'bvh_output/official_diffsheg/shared_speaker_replication_v1/e9_outputs.npz', allow_pickle=False) as data:
        return {'archived_e9': np.stack((data['seed144123'], data['seed244123']))}


class Backend:
    def __init__(self, saved, monitor, clock):
        self.saved, self.monitor, self.clock = saved, monitor, clock
        self.events, self.prepares, self.samples = [], [], []
        self.duration, self.nfe_offset = 1.25, 0
        self.mismatch50, self.changed_hash, self.bad_output = False, False, None
        self.hash_calls = 0
        self.readonly_checks = 0
    def prepare(self, wi, prefix):
        self.prepares.append((wi, None if prefix is None else prefix.copy()))
        self.events.append(('prepare', wi))
        self.clock.advance(.4)
        return wi, prefix
    def seed(self, value):
        self.seed_value = value
        self.events.append(('seed', value))
    def synchronize(self):
        self.events.append(('sync',))
    def sample(self, steps, prepared):
        wi, prefix = prepared
        si = 0 if self.seed_value < 200000 else 1
        array = self.saved['archived_e9'][si, :, wi].copy()
        if steps == 25:
            # Distinct generated tail tests that 25 follows its own feedback.
            array[:, 20:30] += np.float32(.05)
        if prefix is not None:
            array[:, :20] = prefix
        if self.mismatch50 and steps == 50 and len(self.samples) == 1:
            array.view(np.uint32)[0, 29, 0] ^= 1
        self.samples.append((steps, self.seed_value, wi))
        self.events.append(('sample', steps))
        for _ in range(4 * steps + self.nfe_offset):
            self.monitor.before_forward()
        self.clock.advance(self.duration)
        if self.bad_output == 'float64':
            array = array.astype(np.float64)
        elif self.bad_output == 'nonfinite':
            array.flat[0] = np.nan
        elif self.bad_output == 'shape':
            array = array[:, :33]
        elif self.bad_output == 'prefix' and prefix is not None:
            array.view(np.uint32)[0, 0, 0] ^= 1
        return array
    def to_numpy(self, prediction):
        self.clock.advance(.5)
        return prediction
    def state_hash(self):
        self.hash_calls += 1
        return ('changed' if self.changed_hash and self.hash_calls > 1 else
                run.core.contract_module().HISTORICAL_IDENTITY['encoder_state_sha256'])
    def assert_readonly(self):
        self.readonly_checks += 1


class ScheduleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = bank()
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.clock = Clock()
        self.events = []
        self.monitor = run.QualityMonitor(clock=self.clock, started=10., caps=run.CAPS,
            resource_reader=resources, heartbeat=lambda stage, res, now: self.events.append(stage))
        self.journal = run.durable_module().DurableJournal(self.directory / 'milestones', self.monitor, fixture_only=True)
        self.backend = Backend(self.saved, self.monitor, self.clock)
    def tearDown(self):
        self.temp.cleanup()
    def execute(self):
        return run.run_comparison(self.saved, self.backend, self.monitor, self.journal, clock=self.clock)
    def test_complete_9900_66_windows_4_chains(self):
        value = self.execute()
        self.assertEqual(self.monitor.field_calls, 9900)
        self.assertEqual((self.journal.window_count, self.journal.chain_count), (66, 4))
        self.assertEqual([row['steps'] for row in value['timing']['warmups']], [50, 25])
        self.assertEqual([(r['steps'], r['seed'], r['repetition']) for r in value['timing']['repetitions']],
            [(50, 144123, 0), (50, 244123, 0), (25, 144123, 0), (25, 244123, 0)])
        self.assertTrue(all(mask.all() for mask in value['completed'].values()))
        self.assertTrue(run.core.same_float32_bytes(value['normalized_outputs']['step_50'], self.saved['archived_e9']))
        self.assertFalse(run.core.same_float32_bytes(value['normalized_outputs']['step_25'], self.saved['archived_e9']))
    def test_complete_seed_and_window_sequence(self):
        self.execute()
        expected = [(50, 144123, 0)]
        expected += [(50, seed + wi, wi) for seed in run.core.SEEDS for wi in range(16)]
        expected += [(25, 144123, 0)]
        expected += [(25, seed + wi, wi) for seed in run.core.SEEDS for wi in range(16)]
        self.assertEqual(self.backend.samples, expected)
    def test_both_conditions_have_own_history(self):
        value = self.execute()
        rows = run.durable_module().inspect_milestones(self.journal.output)
        self.assertEqual(len(rows), 66)
        for index, row in enumerate(rows):
            wi, prefix = self.backend.prepares[index]
            if row['kind'] == 'warmup' or wi == 0:
                self.assertIsNone(prefix)
                self.assertIsNone(row['prefix_raw_sha256'])
            else:
                si = run.core.SEEDS.index(row['seed_base'])
                expected = value['normalized_outputs']['step_' + str(row['steps'])][si, :, wi - 1, 10:30]
                self.assertTrue(run.core.same_float32_bytes(prefix, expected))
                self.assertEqual(row['prefix_raw_sha256'], run.core.array_hash(expected))
            self.assertEqual(row['own_history'], row['kind'] == 'chain')
            self.assertEqual(row['commit_slice'], [0, 30] if wi == 0 else [20, 30])
            self.assertEqual(row['lookahead_discarded'], 4)
    def test_complete50_gate_before_any25_call(self):
        self.backend.mismatch50 = True
        with self.assertRaisesRegex(run.core.IncompleteRun, 'no RK4/25'):
            self.execute()
        self.assertEqual(self.monitor.field_calls, 6600)
        self.assertEqual(self.journal.window_count, 33)
        self.assertEqual(self.journal.chain_count, 2)
        self.assertTrue(all(steps == 50 for steps, _, _ in self.backend.samples))
        gate = run.read_json(self.journal.output / 'replay_gate.json')
        self.assertFalse(gate['bitwise_both_seeds_all_windows'])
        self.assertFalse(gate['step25_calls_started'])
    def test_replay_gate_immediately_sealed_at6600(self):
        self.execute()
        gate = run.read_json(self.journal.output / 'replay_gate.json')
        self.assertEqual(gate['actual_field_calls'], 6600)
        self.assertTrue(gate['bitwise_both_seeds_all_windows'])
        self.assertEqual(gate['normalized_sha256'], gate['archived_normalized_sha256'])
    def test_all_actual_hook_progress_not_planned_count(self):
        self.execute()
        progress = [stage for stage in self.events if stage.startswith('sampling_nfe_entered_')]
        self.assertEqual(progress, ['sampling_nfe_entered_%05d' % i for i in range(1, 9901)])
    def test_timing_excludes_prepare_d2h_and_saves(self):
        result = self.execute()
        self.assertEqual(sum(r['sampling_seconds'] for r in result['timing']['repetitions']), 64 * 1.25)
        self.assertEqual([r['sampling_seconds'] for r in result['timing']['warmups']], [1.25, 1.25])
        self.assertGreater(self.monitor.receipt()['inclusive_elapsed_seconds'], 66 * 1.25)
        self.assertEqual(result['timing']['repeat_output_equality'], 'NOT_EVALUATED_SINGLE_REPETITION')
    def test_zero_duration_refused(self):
        self.backend.duration = 0
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Positive synchronized'):
            self.execute()
        self.assertEqual(self.journal.window_count, 0)
    def test_wrong_nfe_refused(self):
        self.backend.nfe_offset = -1
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Observed RK4'):
            self.execute()
        self.assertEqual(self.journal.window_count, 0)
    def test_call10001_refused_before_forward(self):
        self.monitor.field_calls = 10000
        with self.assertRaisesRegex(run.core.IncompleteRun, 'before next evaluation'):
            self.monitor.before_forward()
        self.assertEqual(self.monitor.field_calls, 10000)
    def test_changed_model_rejects_completion_after_saved_windows(self):
        self.backend.changed_hash = True
        with self.assertRaisesRegex(run.core.IncompleteRun, 'parameters or buffers changed'):
            self.execute()
        self.assertEqual(self.journal.window_count, 66)
        self.assertFalse((self.journal.output / 'sampling_complete.json').exists())
    def test_float64_refused(self):
        self.backend.bad_output = 'float64'
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Finite float32'):
            self.execute()
    def test_nonfinite_refused(self):
        self.backend.bad_output = 'nonfinite'
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Finite float32'):
            self.execute()
    def test_shape_refused(self):
        self.backend.bad_output = 'shape'
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Finite float32'):
            self.execute()
    def test_prefix_bit_mismatch_refused(self):
        self.backend.bad_output = 'prefix'
        with self.assertRaisesRegex(run.core.IncompleteRun, 'prefix not preserved'):
            self.execute()
        self.assertEqual(self.journal.window_count, 2)
    def test_deadline_retains_sealed_windows_without_complete(self):
        self.backend.duration = 250
        with self.assertRaisesRegex(run.core.IncompleteRun, 'wall budget exhausted'):
            self.execute()
        self.assertEqual(self.journal.window_count, 3)
        rows = run.durable_module().inspect_milestones(self.journal.output)
        self.assertEqual(rows[-1]['actual_field_calls'], 600)
        self.assertFalse((self.journal.output / 'sampling_complete.json').exists())
    def test_partial_parent_keeps_completed_support(self):
        self.backend.duration = 250
        with self.assertRaises(run.core.IncompleteRun):
            self.execute()
        protocol = self.directory / 'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        run.core.write_new_json(self.directory / 'execution_started.json', {'protocol_sha256': run.core.file_hash(protocol)})
        result = run.terminal_manifest(self.directory, protocol, dict(status='STOPPED', completed=False,
            cleanup_verified=True, stop_reason='AGGREGATE_WALL_DEADLINE'), started=10., clock=self.clock, fixture_only=True)
        self.assertFalse(result['completed'])
        self.assertEqual(result['completed_windows'], 3)
        self.assertEqual(result['proven_field_calls_through_last_completed_window'], 600)
        self.assertIsNone(result['actual_field_calls'])
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
        self.assertIn('milestones/window_0001_complete.json', result['inventory'])
    def test_sealed_window_modified_rejected(self):
        self.execute()
        path = self.journal.output / 'window_0001_output.npz'
        payload = bytearray(path.read_bytes()); payload[-1] ^= 1; path.write_bytes(payload)
        with self.assertRaisesRegex(RuntimeError, 'identity changed'):
            run.durable_module().inspect_milestones(self.journal.output)
    def test_commit_disposes_all_lookahead(self):
        values = self.saved['archived_e9'].copy()
        baseline = run.core.commit_windows(values)
        values[:, :, :, 30:] = 12345
        self.assertTrue(run.core.same_float32_bytes(baseline, run.core.commit_windows(values)))
        self.assertEqual(baseline.shape, (2, 2, 180, 192))
    def test_cpu_fixture_never_imports_torch(self):
        self.execute()
        self.assertNotIn('torch', sys.modules)
        self.assertFalse(any(name.startswith('trainers') for name in sys.modules))


class ParentCompletionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.source = Path(cls.fixture.name)
        cls.clock = Clock()
        monitor = run.QualityMonitor(clock=cls.clock, started=10., caps=run.CAPS, resource_reader=resources)
        journal = run.durable_module().DurableJournal(cls.source / 'milestones', monitor, fixture_only=True)
        saved = bank()
        backend = Backend(saved, monitor, cls.clock)
        result = run.run_comparison(saved, backend, monitor, journal, clock=cls.clock)
        cls.protocol = cls.source / 'protocol.json'
        cls.protocol.write_text('{}', encoding='utf-8')
        protocol_sha = run.core.file_hash(cls.protocol)
        run.core.write_new_json(cls.source / 'execution_started.json', {'protocol_sha256': protocol_sha})
        with (cls.source / 'normalized_outputs.npz').open('xb') as stream:
            np.savez(stream, **result['normalized_outputs'])
        run.core.write_new_json(cls.source / 'timing.json', result['timing'])
        model_hash = result['model_hash_before']
        run.core.write_new_json(cls.source / 'worker_report.json', dict(status='WORKER_COMPLETE_REQUIRES_REVIEW',
            field_calls=9900, replay_accepted=True, state_unchanged=True, gradients_absent=True,
            model_hash_before=model_hash, model_hash_after=model_hash, model_updates=0,
            optimizer_constructed=False, optimizer_updates=0, training_authorized=False,
            protocol_sha256=protocol_sha, resources=monitor.receipt(), completed_windows=66, completed_chains=4))
        run.core.write_new_json(cls.source / 'resources.json', monitor.receipt())
        run.core.write_new_json(cls.source / 'worker_finish.json', {'fixture_only': True})
        cls.receipt = dict(status='WORKER_COMPLETE_REQUIRES_REVIEW', completed=True, cleanup_verified=True,
            optimizer_updates=0, finish_sha256=run.core.file_hash(cls.source / 'worker_finish.json'))
        run.core.write_new_json(cls.source / 'supervisor_receipt.json', cls.receipt)
    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / 'runtime'
        shutil.copytree(self.source, self.directory)
        self.clock = Clock(); self.clock.value = self.__class__.clock.value
    def tearDown(self):
        self.temp.cleanup()
    def terminal(self, receipt=None):
        return run.terminal_manifest(self.directory, self.directory / 'protocol.json',
            self.receipt if receipt is None else receipt, started=10., clock=self.clock, fixture_only=True)
    def test_success_parent_seals_full_support_and_exports(self):
        value = self.terminal()
        self.assertTrue(value['completed'])
        completion = run.read_json(self.directory / 'runtime_completion.json')
        self.assertEqual(completion['status'], run.COMPLETE)
        self.assertEqual((completion['field_calls'], completion['completed_windows'], completion['completed_chains']), (9900, 66, 4))
        self.assertEqual(len(completion['inventory']), 6)
        self.assertIn('milestones/replay_gate.json', value['inventory'])
        self.assertIn('milestones/model_identity_before.json', value['inventory'])
        self.assertIn('milestones/chain_04_complete.json', value['inventory'])
    def test_failed_cleanup_never_complete(self):
        value = self.terminal({**self.receipt, 'cleanup_verified': False})
        self.assertFalse(value['completed'])
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
    def test_explicit_malformed_cleanup_never_complete(self):
        value = self.terminal({**self.receipt, 'remaining_running_pids': None})
        self.assertFalse(value['completed'])
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
    def test_nonempty_cleanup_never_complete(self):
        value = self.terminal({**self.receipt, 'remaining_zombie_pids': [1]})
        self.assertFalse(value['completed'])
    def test_expired_parent_cannot_complete(self):
        self.clock.value = 910.
        value = self.terminal()
        self.assertFalse(value['completed'])
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
    def test_finish_binding_mismatch_refused(self):
        with self.assertRaisesRegex(run.core.IncompleteRun, 'finish SHA differs'):
            self.terminal({**self.receipt, 'finish_sha256': '0' * 64})
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
    def test_exported50_mismatch_refused(self):
        path = self.directory / 'normalized_outputs.npz'
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays['step_50'].view(np.uint32)[0, 0, 15, 29, 0] ^= 1
        with path.open('wb') as stream:
            np.savez(stream, **arrays)
        with self.assertRaises(ValueError):
            self.terminal()
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
    def test_late_parent_publication_keeps_no_complete_name(self):
        original = run.os.link
        def late_link(source, target):
            original(source, target)
            if Path(target).name == 'runtime_completion.json':
                self.clock.value = 910.
        with mock.patch.object(run.os, 'link', side_effect=late_link):
            with self.assertRaisesRegex(run.core.IncompleteRun, 'during completion publication'):
                self.terminal()
        self.assertFalse((self.directory / 'runtime_completion.json').exists())
        self.assertFalse((self.directory / 'terminal_manifest.json').exists())
        self.assertTrue((self.directory / 'runtime_completion.json.pending').exists())


class WriterAndScopeChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'heartbeat.json'
        self.clock = Clock()
    def tearDown(self):
        self.temp.cleanup()
    def write(self, **kwargs):
        return run.bounded_replace_telemetry(self.path, {'fixture': True}, started=10.,
            stop_reader=lambda: False, clock=self.clock, sleeper=self.clock.advance, windows=True, **kwargs)
    def test_writer_accepts_past120_below900(self):
        self.clock.value = 160.
        self.assertEqual(self.write(), 1)
    def test_writer_original900_deadline(self):
        self.clock.value = 910.
        with self.assertRaisesRegex(run.core.IncompleteRun, 'wall budget exhausted'):
            self.write()
        self.assertFalse(self.path.exists())
    def test_transient_retry_same_operation(self):
        calls = []
        def replace(source, target):
            calls.append(source)
            if len(calls) < 3:
                raise PermissionError(errno.EACCES, 'sharing fixture')
            source.replace(target)
        self.assertEqual(self.write(replace=replace), 3)
        self.assertEqual(len(set(calls)), 1)
        self.assertAlmostEqual(self.clock.value, 10.015)
    def test_persistent_sharing_only5_attempts(self):
        calls = []
        def replace(source, target):
            calls.append(source)
            raise PermissionError(errno.EACCES, 'sharing fixture')
        with self.assertRaises(PermissionError):
            self.write(replace=replace)
        self.assertEqual(len(calls), 5)
        self.assertAlmostEqual(self.clock.value, 10.075)
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])
    def test_retry_cannot_cross_original_deadline(self):
        self.clock.value = 909.999
        with self.assertRaisesRegex(run.core.IncompleteRun, 'cannot admit heartbeat retry'):
            self.write(replace=lambda *_: (_ for _ in ()).throw(PermissionError(errno.EACCES, 'fixture')))
    def test_stop_refuses_before_write(self):
        with self.assertRaisesRegex(run.core.IncompleteRun, 'requested stop'):
            run.bounded_replace_telemetry(self.path, {}, started=10., clock=self.clock, stop_reader=lambda: True)
    def test_nontransient_error_not_retried(self):
        replace = mock.Mock(side_effect=OSError(errno.ENOSPC, 'fixture'))
        with self.assertRaises(OSError):
            self.write(replace=replace)
        replace.assert_called_once()
    def test_new_fixed_scope(self):
        expected = ROOT / run.OUT_REL / 'runtime'
        self.assertEqual(run.confined_output(expected), expected)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Only fresh'):
            run.confined_output(ROOT / 'bvh_output/official_diffsheg/e9_solver_closed_loop_v1/runtime')
    def test_encoded_export_cap_not_just_arrays(self):
        monitor = run.core.BudgetMonitor(clock=self.clock, started=10., caps={**run.CAPS, 'raw_export_bytes': 3},
            resource_reader=resources)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Raw export budget'):
            run.publish_json(self.path, {'x': 1}, monitor)
        self.assertFalse(self.path.exists())
    def test_export_publication_exclusive(self):
        monitor = run.core.BudgetMonitor(clock=self.clock, started=10., caps=run.CAPS, resource_reader=resources)
        run.publish_json(self.path, {'x': 1}, monitor)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'already exists'):
            run.publish_json(self.path, {'x': 2}, monitor)
        self.assertEqual(run.read_json(self.path), {'x': 1})
    def test_json_duplicate_refused(self):
        self.path.write_text('{"x":1,"x":2}', encoding='utf-8')
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Duplicate'):
            run.read_json(self.path)
    def test_json_nonfinite_refused(self):
        self.path.write_text('{"x":NaN}', encoding='utf-8')
        with self.assertRaisesRegex(run.core.IncompleteRun, 'Nonfinite'):
            run.read_json(self.path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
