"""CPU-only injected regression checks for complete quality-first scheduling."""
from __future__ import annotations

import copy
import contextlib
import errno
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import run_e9_batch4_quality_first_v1 as run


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
    with np.load(ROOT / 'logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/expanded6_e9_archive_v1.npz', allow_pickle=False) as data:
        return {'archived_e9': np.stack([data['seed%d' % seed][:4] for seed in run.SEEDS])}


def archive(saved):
    return {'seed%d' % seed: saved['archived_e9'][si] for si, seed in enumerate(run.SEEDS)}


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
        self.journal = run.Batch4Journal(self.directory / 'milestones', self.monitor, fixture_only=True)
        self.backend = Backend(self.saved, self.monitor, self.clock)
    def tearDown(self):
        self.temp.cleanup()
    def execute(self):
        return run.run_comparison(self.saved, archive(self.saved), self.backend, self.monitor, self.journal, clock=self.clock)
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
        expected += [(50, seed + wi, wi) for seed in run.SEEDS for wi in range(16)]
        expected += [(25, 144123, 0)]
        expected += [(25, seed + wi, wi) for seed in run.SEEDS for wi in range(16)]
        self.assertEqual(self.backend.samples, expected)
    def test_both_conditions_have_own_history(self):
        value = self.execute()
        rows = run.inspect_milestones(self.journal.output)
        self.assertEqual(len(rows), 66)
        for index, row in enumerate(rows):
            wi, prefix = self.backend.prepares[index]
            if row['kind'] == 'warmup' or wi == 0:
                self.assertIsNone(prefix)
                self.assertIsNone(row['prefix_raw_sha256'])
            else:
                si = run.SEEDS.index(row['seed_base'])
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
        rows = run.inspect_milestones(self.journal.output)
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
            run.inspect_milestones(self.journal.output)
    def test_commit_disposes_all_lookahead(self):
        values = self.saved['archived_e9'].copy()
        baseline = run.commit_windows(values)
        values[:, :, :, 30:] = 12345
        self.assertTrue(run.core.same_float32_bytes(baseline, run.commit_windows(values)))
        self.assertEqual(baseline.shape, (2, 4, 180, 192))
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
        journal = run.Batch4Journal(cls.source / 'milestones', monitor, fixture_only=True)
        saved = bank()
        backend = Backend(saved, monitor, cls.clock)
        result = run.run_comparison(saved, archive(saved), backend, monitor, journal, clock=cls.clock)
        cls.protocol = cls.source / 'protocol.json'
        cls.protocol.write_text('{}', encoding='utf-8')
        protocol_sha = run.core.file_hash(cls.protocol)
        nonce, worker_pid, seq = 'cpu-fixture-nonce', 4321, 123
        run.core.write_new_json(cls.source/'execution_started.json', dict(schema=run.SCHEMA,
            protocol_sha256=protocol_sha, resource_caps=run.CAPS, started_monotonic=10.,
            optimizer_updates=0, training_authorized=False))
        with (cls.source/'normalized_outputs.npz').open('xb') as stream:
            np.savez(stream, **result['normalized_outputs'])
        run.core.write_new_json(cls.source/'timing.json', result['timing'])
        model_hash = result['model_hash_before']
        phases = {key: .25 for key in ('initial_identity_validation','bank_load','backend_initialization',
            'sampling_and_durable_observation','final_identity_validation','final_exports','backend_readonly_cleanup')}
        run.core.write_new_json(cls.source/'worker_report.json', dict(status='WORKER_COMPLETE_REQUIRES_REVIEW',
            field_calls=9900, replay_accepted=True, state_unchanged=True, gradients_absent=True,
            model_hash_before=model_hash, model_hash_after=model_hash, model_updates=0,
            optimizer_constructed=False, optimizer_updates=0, training_authorized=False,
            protocol_sha256=protocol_sha, resources=monitor.receipt(), completed_windows=66, completed_chains=4,
            nonce=nonce, worker_pid=worker_pid, worker_phase_seconds=phases))
        run.core.write_new_json(cls.source/'resources.json', monitor.receipt())
        run.core.write_new_json(cls.source/'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=worker_pid, status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[run.CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq))
        run.core.write_new_json(cls.source/'heartbeat.json', dict(schema_version=1, nonce=nonce,
            pid=worker_pid, seq=seq, case_id=run.CASE_ID, cpu_gradient_storage_bytes=0, optimizer_updates=0))
        cls.receipt = dict(schema_version=1,status='WORKER_COMPLETE_REQUIRES_REVIEW', completed=True,
            cleanup_verified=True, optimizer_updates=0, training_authorized=False, automatic_retries=0,
            budget_extension=False, exit_code=0, stop_reason=None, nonce=nonce, pid=1234,
            telemetry_pid=worker_pid, heartbeat_seq=seq, started_monotonic=10., elapsed_seconds=200.,
            process_tree_peak_rss_bytes=1, peak_reported_cuda_allocated_bytes=0,
            peak_reported_cpu_gradient_storage_bytes=0,
            budget=dict(wall_time_seconds=900, case_wall_time_seconds=900, host_rss_bytes=8<<30,
                cuda_allocated_bytes=2<<30,cpu_gradient_storage_bytes=1,case_ids=[run.CASE_ID],aggregate_started_monotonic=10.),
            finish_sha256=run.core.file_hash(cls.source/'worker_finish.json'))
        run.core.write_new_json(cls.source/'supervisor_receipt.json', cls.receipt)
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
        if receipt is not None:
            (self.directory/'supervisor_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
        return run.terminal_manifest(self.directory, self.directory / 'protocol.json',
            self.receipt if receipt is None else receipt, started=10., clock=self.clock, fixture_only=True)
    def test_success_parent_seals_full_support_and_exports(self):
        value = self.terminal()
        self.assertTrue(value['completed'])
        completion = run.read_json(self.directory / 'runtime_completion.json')
        self.assertEqual(completion['status'], run.COMPLETE)
        self.assertEqual((completion['field_calls'], completion['completed_windows'], completion['completed_chains']), (9900, 66, 4))
        self.assertGreater(len(completion['inventory']), 200)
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

    def test_short_cleanup_spelling_nonempty_or_malformed_never_decodes_arrays(self):
        for key in ('remaining_running','remaining_zombie'):
            for observed in ([1],None):
                with self.subTest(key=key,observed=observed):
                    # Each candidate needs a fresh output scope; the refused
                    # administrative state is tested before any publication.
                    altered = {**self.receipt,key:observed}
                    (self.directory/'supervisor_receipt.json').write_text(json.dumps(altered),encoding='utf-8')
                    with mock.patch.object(run,'_load_npz') as load:
                        with self.assertRaisesRegex(run.core.IncompleteRun,'cleanup absence'):
                            run._validate_support(self.directory,self.directory/'protocol.json',altered,fixture_only=True)
                        load.assert_not_called()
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
        with self.assertRaises(run.core.IncompleteRun):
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

    def test_late_last_pending_cleanup_revokes_complete_names(self):
        original = Path.unlink
        def late_unlink(path, *args, **kwargs):
            original(path,*args,**kwargs)
            if path.name == 'terminal_manifest.json.pending':
                self.clock.value = 910.
        with mock.patch.object(Path,'unlink',late_unlink):
            with self.assertRaisesRegex(run.core.IncompleteRun,'final publication cleanup'):
                self.terminal()
        self.assertFalse((self.directory/'runtime_completion.json').exists())
        self.assertFalse((self.directory/'terminal_manifest.json').exists())

    def mutate_json(self, name, **values):
        path = self.directory/name
        data = run.read_json(path); data.update(values)
        path.write_text(json.dumps(data), encoding='utf-8')

    def test_nonce_mismatch_rejects_before_any_output_array_load(self):
        self.mutate_json('heartbeat.json', nonce='different')
        with mock.patch.object(run, '_load_npz') as load:
            with self.assertRaisesRegex(run.core.IncompleteRun, 'nonce/PID'):
                self.terminal()
            load.assert_not_called()

    def test_finish_worker_pid_mismatch_rejected(self):
        self.mutate_json('worker_report.json', worker_pid=999)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'nonce/PID'):
            self.terminal()

    def test_finish_heartbeat_seq_mismatch_rejected(self):
        self.mutate_json('heartbeat.json', seq=124)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'nonce/PID'):
            self.terminal()

    def test_supervisor_wall_budget_extension_rejected(self):
        changed = copy.deepcopy(self.receipt)
        changed['budget']['wall_time_seconds'] = 901
        with self.assertRaisesRegex(run.core.IncompleteRun, 'budget/start'):
            self.terminal(changed)

    def test_gpu_report_over_limit_rejected(self):
        with self.assertRaisesRegex(run.core.IncompleteRun, 'resource bounds'):
            self.terminal({**self.receipt, 'peak_reported_cuda_allocated_bytes': (2<<30)+1})

    def test_model_gradients_flag_rejected_before_arrays(self):
        self.mutate_json('worker_report.json', gradients_absent=False)
        with mock.patch.object(run, '_load_npz') as load:
            with self.assertRaisesRegex(run.core.IncompleteRun, 'Worker read-only'):
                self.terminal()
            load.assert_not_called()

    def test_orphan_pending_cannot_complete(self):
        (self.directory/'orphan.bin.pending').write_bytes(b'orphan')
        with self.assertRaisesRegex(run.core.IncompleteRun, 'staged runtime'):
            self.terminal()
        self.assertFalse((self.directory/'runtime_completion.json').exists())

    def test_legal_pending_hardlink_alias_admitted(self):
        os.link(self.directory/'timing.json', self.directory/'timing.json.pending')
        value = self.terminal()
        self.assertTrue(value['completed'])
        self.assertEqual(value['pending_hardlink_aliases'], ['timing.json.pending'])

    def test_chain_record_window_binding_tamper_before_arrays(self):
        path = self.directory/'milestones/chain_01_complete.json'
        value = run.read_json(path); value['windows'][0]['sha256'] = '0'*64
        path.write_text(json.dumps(value), encoding='utf-8')
        with mock.patch.object(run, '_load_npz') as load:
            with self.assertRaisesRegex(run.core.IncompleteRun, 'chain bindings'):
                self.terminal()
            load.assert_not_called()

    def test_replay25_started_refused_before_arrays(self):
        self.mutate_json('milestones/replay_gate.json', step25_calls_started=True)
        with mock.patch.object(run, '_load_npz') as load:
            with self.assertRaisesRegex(run.core.IncompleteRun, 'Full50-before25'):
                self.terminal()
            load.assert_not_called()

    def test_final_timing_mismatch_refused(self):
        self.mutate_json('timing.json', timing_scope='changed')
        with self.assertRaisesRegex(run.core.IncompleteRun, 'marker/final timing'):
            self.terminal()

    def test_root_export_encoded_total_cap_refused(self):
        with (self.directory/'unexpected.bin').open('wb') as stream:
            stream.truncate(32<<20)
        with self.assertRaisesRegex(run.core.IncompleteRun, 'export cap'):
            self.terminal()

    def test_raw_receipt_replacement_refused_before_arrays(self):
        self.mutate_json('supervisor_receipt.json', nonce='changed')
        with mock.patch.object(run, '_load_npz') as load:
            with self.assertRaisesRegex(run.core.IncompleteRun, 'Raw supervisor receipt'):
                self.terminal()
            load.assert_not_called()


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

    def test_unready_execute_rejected_before_any_output_write_or_torch(self):
        protocol = self.path.parent/'protocol.json'
        protocol.write_text('{}', encoding='utf-8')
        with mock.patch.object(run, 'validate_protocol', side_effect=run.core.IncompleteRun('unready')):
            with self.assertRaisesRegex(run.core.IncompleteRun, 'unready'):
                run.execute(protocol, ROOT/run.OUT_REL/'runtime')
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ['protocol.json'])

    def test_worker_unready_gate_precedes_journal(self):
        with mock.patch.object(run, 'validate_protocol', side_effect=run.core.IncompleteRun('unready')):
            with self.assertRaisesRegex(run.core.IncompleteRun, 'unready'):
                run.worker(self.path, ROOT/run.OUT_REL/'runtime')
        self.assertEqual(list(self.path.parent.iterdir()), [])
        self.assertNotIn('torch', sys.modules)


class ArrayTensor(np.ndarray):
    def long(self):
        return self.astype(np.int64).view(ArrayTensor)
    def float(self):
        return self.astype(np.float32).view(ArrayTensor)
    def to(self, device):
        return self


class Batch4ShapeChecks(unittest.TestCase):
    def backend(self):
        backend = object.__new__(run.Batch4TorchBackend)
        def zeros(shape, *, dtype, device):
            return np.zeros(shape, dtype=dtype).view(ArrayTensor)
        def full(shape, value, *, dtype, device):
            return np.full(shape, value, dtype=dtype).view(ArrayTensor)
        def one_hot(values, *, num_classes):
            return np.eye(num_classes, dtype=np.int64)[values].view(ArrayTensor)
        backend.torch = SimpleNamespace(float32=np.float32, bool=np.bool_, long=np.int64,
            zeros=zeros, full=full, no_grad=contextlib.nullcontext,
            from_numpy=lambda value: value.view(ArrayTensor),
            nn=SimpleNamespace(functional=SimpleNamespace(one_hot=one_hot)))
        backend.device = 'cpu_fixture_only'
        backend.opt = SimpleNamespace(speaker_dim=5, PE='fixture', batch_size=4)
        backend.mel = np.zeros((4,16,34,128), np.float32).view(ArrayTensor)
        backend.hubert = np.zeros((4,16,34,1024), np.float32).view(ArrayTensor)
        backend.speaker = np.tile(np.arange(4,dtype=np.int32)[:,None,None],(1,16,1)).view(ArrayTensor)
        backend.model = object()
        return backend

    def test_prepare_four_conditions_lengths_speakers(self):
        prepared = self.backend().prepare(0,None)
        self.assertEqual(prepared['condition']['gt'].shape, (4,34,192))
        self.assertEqual(prepared['kwargs']['length'].tolist(), [34]*4)
        self.assertEqual(prepared['kwargs']['audio_emb'].shape, (4,34,128))
        self.assertEqual(prepared['kwargs']['add_cond']['pretrain_aud_feat'].shape, (4,34,1024))
        self.assertEqual(prepared['kwargs']['person_id'].argmax(1).tolist(), [0,1,2,3])
        self.assertFalse(prepared['condition']['outpainting_mask'].any())

    def test_own_prefix_copy_exact_and_mask_only20frames(self):
        prefix = np.arange(4*20*192,dtype=np.float32).reshape(4,20,192)
        prefix.view(np.uint32)[0,0,0] = 0x80000000
        prepared = self.backend().prepare(15,prefix)
        context, mask = prepared['condition']['gt'], prepared['condition']['outpainting_mask']
        self.assertTrue(run.core.same_float32_bytes(context[:,:20],prefix))
        self.assertTrue(mask[:,:20].all()); self.assertFalse(mask[:,20:].any())
        self.assertFalse(context[:,20:].any())
        self.assertNotIn('torch',sys.modules)

    def test_reject_wrong_prefix_shape_dtype_finiteness_and_window(self):
        backend = self.backend()
        bad = np.zeros((4,20,192),np.float32); bad.flat[0] = np.inf
        for wi,prefix in ((0,np.zeros((4,20,192),np.float32)),(1,None),(16,None),(False,None),
                          (1,np.zeros((2,20,192),np.float32)),(1,np.zeros((4,20,192),np.float64)),(1,bad)):
            with self.subTest(wi=wi, prefix=None if prefix is None else prefix.shape):
                with self.assertRaises(run.core.IncompleteRun):
                    backend.prepare(wi,prefix)

    def test_sample25_and50_use_shape4_without_global_mutation(self):
        backend = self.backend(); calls = []
        def sample(model,shape,**kwargs):
            calls.append((shape,backend.diffusion.sample_steps))
            return np.zeros(shape,np.float32)
        backend.diffusion = SimpleNamespace(sample_steps=0,sample_with_inpaint=sample)
        for steps in (50,25):
            self.assertEqual(backend.sample(steps,backend.prepare(0,None)).shape,(4,34,192))
        self.assertEqual(calls,[((4,34,192),50),((4,34,192),25)])
        self.assertEqual(run.core.SHAPE,(2,34,192)); self.assertEqual(run.cold.CAPS['wall_seconds'],120)

    def test_sample_rejects_non_frozen_steps(self):
        for steps in (True,25.,50.,24,51):
            with self.subTest(steps=steps):
                with self.assertRaises(run.core.IncompleteRun):
                    self.backend().sample(steps,{})

    def test_unready_backend_rejected_before_torch_and_bank(self):
        with self.assertRaisesRegex(run.core.IncompleteRun,'not ready'):
            run.Batch4TorchBackend({'execution_ready':False},{},None)
        self.assertNotIn('torch',sys.modules)

    def test_two_conditions_rejected_before_base_loader(self):
        protocol = dict(execution_ready=True,target_preflight=dict(status='FROZEN_TARGET_PREFLIGHT_READY',readonly_inference_authorized=True))
        with self.assertRaisesRegex(run.core.IncompleteRun,'batch4 feature/stat'):
            run.Batch4TorchBackend(protocol, {'mel':np.zeros((2,16,34,128),np.float32)},None)
        self.assertNotIn('torch',sys.modules)

    def test_contract_runtime_constants_and_old_globals_unchanged(self):
        contract = run.contract_module()
        for key in ('SCHEMA','OUT_REL','SHAPE','OUTPUT_SHAPE','CAPS','SEEDS','STEPS','EXPECTED_CALLS','TIMING_SCOPE','HEARTBEAT_WRITE_POLICY'):
            self.assertEqual(getattr(run,key),getattr(contract,key))
        self.assertEqual(run.core.SHAPE,(2,34,192)); self.assertEqual(run.core.EXPECTED_CALLS,29100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
