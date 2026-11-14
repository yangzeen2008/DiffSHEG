"""CPU fixtures for E167 ownership, closed-loop history, replay and budgets.

No Torch, model or checkpoint is loaded. One actual stdlib child demonstrates
the current host's parent watchdog interface; it is explicitly not GPU target
admission. --owned-stop-fixture preserves that receipt in a fresh directory.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('e167_runtime_fixture_module', ROOT / 'assets/run_e9_solver_comparison.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class Clock:
    def __init__(self):
        self.value = 1.
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


def prediction(steps, seed, prefix):
    """Deterministic synthetic dynamics with distinct free/history/lookahead."""
    clips = np.arange(2, dtype=np.float32)[:, None, None] * np.float32(.03)
    frames = np.arange(34, dtype=np.float32)[None, :, None] * np.float32(.0005)
    channels = np.arange(192, dtype=np.float32)[None, None] * np.float32(.0000001)
    values = clips + frames + channels + np.float32((seed % 997) * .001 + steps * .0001)
    if prefix is not None:
        values += prefix[:, -1:].mean(axis=-1, keepdims=True) * np.float32(.1)
        values[:, :20] = prefix
    # Poison lookahead: any mistaken history or commit slice becomes visible.
    values[:, 30:34] += np.float32(1000 + steps)
    return values.astype(np.float32)


def archive_bank():
    archive = np.empty(runtime.OUTPUT_SHAPE, dtype=np.float32)
    for si, seed in enumerate(runtime.SEEDS):
        previous = None
        for wi in range(16):
            prefix = None if previous is None else previous[:, 10:30]
            previous = prediction(50, seed + wi, prefix)
            archive[si, :, wi] = previous
    return dict(archived_e9=archive, target=np.full((2, 16, 34, 192), np.float32(77777)))


class FakeBackend:
    def __init__(self, clock, monitor, *, wrong_count=0, break_prefix=False,
                 bad_shape=False, nan_output=False, double_output=False,
                 state_change=False, changing_repeat=False):
        self.clock, self.monitor = clock, monitor
        self.wrong_count, self.break_prefix = wrong_count, break_prefix
        self.bad_shape, self.nan_output, self.double_output = bad_shape, nan_output, double_output
        self.state_change, self.changing_repeat = state_change, changing_repeat
        self.calls, self.preparations, self.seeds = [], [], []
        self.current_seed = None
        self.prepare_seconds, self.copy_seconds, self.sync_seconds, self.forward_seconds = .002, .005, .0002, .000001
        self.state_reads, self.closed = 0, False
    def prepare(self, wi, prefix):
        self.clock.advance(self.prepare_seconds)
        self.preparations.append((wi, None if prefix is None else prefix.copy()))
        return wi, prefix
    def seed(self, value):
        self.current_seed = value; self.seeds.append(value)
    def synchronize(self):
        self.clock.advance(self.sync_seconds)
    def sample(self, steps, prepared):
        wi, prefix = prepared
        self.calls.append((steps, self.current_seed, wi))
        for _ in range(4 * steps + self.wrong_count):
            self.monitor.before_forward()
            self.clock.advance(self.forward_seconds)
        output = prediction(steps, self.current_seed, prefix)
        if self.break_prefix and prefix is not None:
            output[0, 0, 0] += np.float32(.5)
        if self.bad_shape:
            output = output[:, :33]
        if self.nan_output:
            output[0, 0, 0] = np.nan
        if self.double_output:
            output = output.astype(np.float64)
        if self.changing_repeat and len(self.calls) > 66:
            output[:, 25] += np.float32(.5)
        return output
    def to_numpy(self, pred):
        self.clock.advance(self.copy_seconds)
        return pred
    def state_hash(self):
        self.state_reads += 1
        return 'stateB' if self.state_change and self.state_reads > 1 else 'stateA'
    def assert_readonly(self):
        pass
    def close(self):
        self.closed = True


def setup_run(**backend_flags):
    clock = Clock()
    monitor = runtime.BudgetMonitor(clock=clock, resource_reader=lambda: dict(
        cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=1024))
    return clock, monitor, FakeBackend(clock, monitor, **backend_flags)


def owned_stop_fixture(output):
    """Real parent watchdog stop of this fixture's child, not an arbitrary PID."""
    from utils.rollout_process_supervisor import supervise_worker
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    receipt = supervise_worker([sys.executable, '-B', '-c',
        "import os,time; print('CPU owned sleeping fixture',os.getpid(),flush=True); time.sleep(30)"],
        output, dict(wall_time_seconds=.5, case_wall_time_seconds=1.,
                     host_rss_bytes=128 << 20, cuda_allocated_bytes=1,
                     cpu_gradient_storage_bytes=1, case_ids=['cpu_stop_fixture'],
                     startup_grace_seconds=1., heartbeat_timeout_seconds=1.,
                     poll_seconds=.05, terminate_grace_seconds=.5, kill_wait_seconds=.5), cwd=ROOT)
    runtime.write_new_json(output / 'fixture_scope.json', dict(
        status='CPU_OWNED_WALL_STOP_INTERFACE_CHECK_ONLY', current_host_platform=os.name,
        torch_imported='torch' in sys.modules, model_calls=0, checkpoint_loaded=False,
        gpu_target_admission=False, gpu_resource_stop_proof=False,
        linux_tested=sys.platform.startswith('linux'), windows_tested=os.name == 'nt',
        supervisor_sha256=runtime.file_hash(ROOT / 'utils/rollout_process_supervisor.py'),
        supervisor_receipt_sha256=runtime.file_hash(output / 'supervisor_receipt.json')))
    if (receipt['status'] != 'STOP_INCOMPLETE' or receipt['stop_reason'] != 'AGGREGATE_WALL_DEADLINE'
            or receipt['cleanup_verified'] is not True or receipt.get('remaining_running_pids') != []):
        raise AssertionError('Owned CPU wall-stop fixture did not stop and clean its child: ' + repr(receipt))
    return receipt


class RuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = archive_bank()

    def run_ok(self, **flags):
        clock, monitor, backend = setup_run(**flags)
        result = runtime.run_comparison(self.bank, backend, monitor, clock=clock)
        return result, clock, monitor, backend

    def test_complete_exact_actual_count_and_scope(self):
        result, _, monitor, backend = self.run_ok()
        self.assertEqual(monitor.field_calls, 29100)
        self.assertEqual(len(backend.calls), 194)
        self.assertEqual(len(result['timing']['repetitions']), 12)
        self.assertTrue(result['timing']['replay_accepted'])
        self.assertEqual(sum(r['field_calls'] for r in result['timing']['warmups']), 300)
        self.assertTrue(all(mask.all() for mask in result['completed'].values()))
        self.assertNotIn('scientific_passed', result)

    def test_both_full_replay_chains_before_any_25_including_warmup(self):
        _, _, _, backend = self.run_ok()
        self.assertTrue(all(steps == 50 for steps, _, _ in backend.calls[:33]))
        self.assertEqual(backend.calls[33], (25, 144123, 0))
        self.assertEqual(backend.calls[1:17], [(50, 144123 + wi, wi) for wi in range(16)])
        self.assertEqual(backend.calls[17:33], [(50, 244123 + wi, wi) for wi in range(16)])

    def test_repetition_order_exchanges_condition_for_rep1(self):
        result, _, _, _ = self.run_ok()
        self.assertEqual([(row['repetition'], row['steps']) for row in result['timing']['repetitions']],
            [(0, 50), (0, 50), (0, 25), (0, 25), (1, 25), (1, 25),
             (1, 50), (1, 50), (2, 50), (2, 50), (2, 25), (2, 25)])

    def test_true_own_history_differs_between_conditions_and_no_gt_or_lookahead(self):
        result, _, _, backend = self.run_ok()
        outputs = result['normalized_outputs']
        for steps in (50, 25):
            current = outputs[f'step_{steps}']
            self.assertTrue(np.all(current[:, :, :, 30:34] > 1000))
            for wi in range(1, 16):
                self.assertEqual(current[:, :, wi, :20].tobytes(), current[:, :, wi - 1, 10:30].tobytes())
            self.assertFalse(np.any(current == 77777))
        self.assertFalse(runtime.same_float32_bytes(outputs['step_25'][:, :, 1, :20], outputs['step_50'][:, :, 1, :20]))
        cold = [prefix for wi, prefix in backend.preparations if wi == 0]
        self.assertTrue(all(prefix is None for prefix in cold))

    def test_first30_later10_unique_commit_and_poison_lookahead_excluded(self):
        result, _, _, _ = self.run_ok()
        windows = result['normalized_outputs']['step_25']
        joined = runtime.commit_windows(windows)
        self.assertEqual(joined.shape, (2, 2, 180, 192))
        np.testing.assert_array_equal(joined[:, :, :30], windows[:, :, 0, :30])
        for wi in range(1, 16):
            np.testing.assert_array_equal(joined[:, :, 30 + (wi - 1) * 10:30 + wi * 10], windows[:, :, wi, 20:30])
        self.assertTrue(np.all(joined < 1000))

    def test_seed_stream_reset_same_per_condition_and_repetition(self):
        _, _, _, backend = self.run_ok()
        for steps in (50, 25):
            for base in runtime.SEEDS:
                actual = [seed for step, seed, wi in backend.calls if step == steps and base <= seed < base + 16]
                expected = list(range(base, base + 16)) * 3
                if base == runtime.SEEDS[0]:
                    expected.insert(0, base)
                self.assertEqual(actual, expected)

    def test_synchronized_timing_excludes_prepare_copy_and_pre_sync(self):
        clock, monitor, backend = setup_run()
        backend.prepare_seconds, backend.copy_seconds = .01, .02
        backend.sync_seconds, backend.forward_seconds = .005, .001
        result = runtime.run_comparison(self.bank, backend, monitor, clock=clock)
        for row in result['timing']['repetitions']:
            expected = row['steps'] * 4 * .001 + .005
            np.testing.assert_allclose(row['window_seconds'], expected, rtol=0, atol=1e-10)
            self.assertAlmostEqual(row['sampling_seconds'], sum(row['window_seconds']))
            self.assertAlmostEqual(row['later_windows_seconds'], sum(row['window_seconds'][1:]))

    def test_replay_failure_allows_no_25_calls_and_no_extra_replay_calls(self):
        bank = {'archived_e9': self.bank['archived_e9'].copy()}
        bank['archived_e9'][1, 1, 15, 33, 191] += np.float32(1)
        clock, monitor, backend = setup_run()
        with self.assertRaisesRegex(runtime.IncompleteRun, 'archive replay'):
            runtime.run_comparison(bank, backend, monitor, clock=clock)
        self.assertEqual(monitor.field_calls, 6600)
        self.assertTrue(all(step == 50 for step, _, _ in backend.calls))

    def test_signed_zero_replay_mismatch_not_numeric_array_equality(self):
        a = np.zeros((1,), dtype=np.float32)
        b = a.copy(); b[0] = np.float32(-0.)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(runtime.same_float32_bytes(a, b))

    def test_repeat_same_seed_output_drift_rejects(self):
        clock, monitor, backend = setup_run(changing_repeat=True)
        with self.assertRaisesRegex(runtime.IncompleteRun, 'Repeated same-seed chain'):
            runtime.run_comparison(self.bank, backend, monitor, clock=clock)

    def test_observed_rk4_calls_cannot_be_filled_analytically(self):
        for missing_or_extra in (-1, 1):
            clock, monitor, backend = setup_run(wrong_count=missing_or_extra)
            with self.subTest(missing_or_extra=missing_or_extra):
                with self.assertRaisesRegex(runtime.IncompleteRun, 'Observed field calls'):
                    runtime.run_comparison(self.bank, backend, monitor, clock=clock)

    def test_history_prefix_tamper_rejects(self):
        clock, monitor, backend = setup_run(break_prefix=True)
        with self.assertRaisesRegex(runtime.IncompleteRun, 'prefix was not preserved'):
            runtime.run_comparison(self.bank, backend, monitor, clock=clock)

    def test_nonfinite_wrong_dtype_wrong_shape_rejects(self):
        for flags in ({'nan_output': True}, {'double_output': True}, {'bad_shape': True}):
            clock, monitor, backend = setup_run(**flags)
            with self.subTest(flags=flags):
                with self.assertRaisesRegex(runtime.IncompleteRun, 'Sampler output'):
                    runtime.run_comparison(self.bank, backend, monitor, clock=clock)

    def test_model_buffer_or_parameter_state_change_rejects(self):
        clock, monitor, backend = setup_run(state_change=True)
        with self.assertRaisesRegex(runtime.IncompleteRun, 'parameters or buffers changed'):
            runtime.run_comparison(self.bank, backend, monitor, clock=clock)

    def test_no_30001st_forward_and_partial_support_at_budget_stop(self):
        clock, monitor, backend = setup_run()
        monitor.caps['field_calls'] = 650
        seen = []
        with self.assertRaisesRegex(runtime.IncompleteRun, 'before next evaluation'):
            runtime.run_comparison(self.bank, backend, monitor, clock=clock,
                progress=lambda arrays, mask, timing: seen.append((mask['step_50'].copy(), mask['step_25'].copy())))
        self.assertEqual(monitor.field_calls, 650)
        self.assertTrue(seen)
        self.assertEqual(int(seen[-1][0].sum()), 2)
        self.assertEqual(int(seen[-1][1].sum()), 0)

    def test_wall_stop_on_condition_preparation_is_inclusive(self):
        clock, monitor, backend = setup_run()
        monitor.caps['wall_seconds'] = .01
        backend.prepare_seconds = .02
        with self.assertRaisesRegex(runtime.IncompleteRun, 'Inclusive wall'):
            runtime.run_comparison(self.bank, backend, monitor, clock=clock)
        self.assertLess(monitor.field_calls, 200)

    def test_each_resource_cap_and_invalid_telemetry_fail_closed(self):
        for resource in (
            dict(cuda_allocated_bytes=(2 << 30) + 1, cuda_reserved_bytes=(2 << 30) + 1, host_rss_bytes=1),
            dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=(8 << 30) + 1),
            dict(cuda_allocated_bytes=2, cuda_reserved_bytes=1, host_rss_bytes=1),
            dict(cuda_allocated_bytes=False, cuda_reserved_bytes=0, host_rss_bytes=1),
        ):
            monitor = runtime.BudgetMonitor(resource_reader=lambda resource=resource: resource)
            with self.subTest(resource=resource), self.assertRaises(runtime.IncompleteRun):
                monitor.before_forward()
            self.assertEqual(monitor.field_calls, 0)

    def test_owned_stop_request_refuses_new_forward(self):
        monitor = runtime.BudgetMonitor(stop_reader=lambda: True)
        with self.assertRaisesRegex(runtime.IncompleteRun, 'supervisor requested stop'):
            monitor.before_forward()
        self.assertEqual(monitor.field_calls, 0)

    def test_raw_export_cap_and_existing_artifact_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.npz'
            _, monitor, _ = setup_run()
            monitor.caps['raw_export_bytes'] = 3
            with self.assertRaisesRegex(runtime.IncompleteRun, 'Raw export'):
                runtime.export_npz_new(path, {'one_float': np.zeros(1, dtype=np.float32)}, monitor)
            self.assertFalse(path.exists())
            path.write_bytes(b'previous')
            _, monitor, _ = setup_run()
            with self.assertRaises(FileExistsError):
                runtime.export_npz_new(path, {'one_float': np.zeros(1, dtype=np.float32)}, monitor)
            self.assertEqual(path.read_bytes(), b'previous')

    def test_zero_or_negative_or_nonfinite_duration_rejected(self):
        for duration in (0., -1., float('nan')):
            _, monitor, backend = setup_run()
            stamps = iter((0., duration))
            with self.subTest(duration=duration), self.assertRaisesRegex(runtime.IncompleteRun, 'duration'):
                runtime.run_comparison(self.bank, backend, monitor, clock=lambda: next(stamps))

    def test_unready_execution_gate_precedes_framework_import_or_outputs(self):
        protocol = dict(execution_ready=False, target_preflight=None)
        before_modules = set(sys.modules)
        with mock.patch.object(runtime, 'contract_module', return_value=SimpleContract(protocol)):
            with tempfile.TemporaryDirectory() as folder:
                output = Path(folder) / 'must_not_exist'
                with self.assertRaisesRegex(runtime.IncompleteRun, 'not ready'):
                    runtime.execute(Path(folder) / 'protocol.json', output)
                self.assertFalse(output.exists())
        self.assertFalse(any(name == 'torch' or name.startswith('models.') for name in set(sys.modules) - before_modules))

    def test_default_cli_is_readonly_and_no_torch(self):
        with mock.patch.object(runtime, 'contract_module', return_value=SimpleContract(dict(execution_ready=False))):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                runtime.main(['--protocol', 'synthetic.json'])
            receipt = json.loads(text.getvalue())
        self.assertFalse(receipt['torch_imported'])
        self.assertFalse(receipt['model_modules_imported'])
        self.assertFalse(receipt['output_written'])
        self.assertFalse(receipt['checkpoint_loaded'])

    def test_output_confined_to_frozen_runtime_child_and_refuses_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = dict(output_dir='bvh_output/official_diffsheg/e9_solver_closed_loop_v1')
            expected = root / protocol['output_dir'] / 'runtime'
            self.assertEqual(runtime.confined_output(protocol, expected, root=root), expected)
            for path in (root / 'outside', root / protocol['output_dir'], root.parent / 'foreign'):
                with self.subTest(path=path), self.assertRaises(runtime.IncompleteRun):
                    runtime.confined_output(protocol, path, root=root)

    def test_parent_completion_requires_actual_supervisor_cleanup_before_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for receipt in ({}, dict(status='WORKER_COMPLETE_REQUIRES_REVIEW', completed=True, cleanup_verified=False)):
                with self.subTest(receipt=receipt), self.assertRaises(runtime.IncompleteRun):
                    runtime.publish_completion(root, root / 'protocol.json', receipt, started=time.monotonic())
            self.assertFalse((root / 'runtime_completion.json').exists())

    def test_budget_failure_keeps_first_error_when_partial_export_is_unavailable(self):
        protocol = dict(execution_ready=True, target_preflight=dict(
            status='FROZEN_TARGET_PREFLIGHT_READY', readonly_inference_authorized=True))
        clock, fixture_monitor, backend = setup_run()
        def fail_comparison(bank, actual_backend, monitor, *, progress):
            monitor.caps['raw_export_bytes'] = 1
            progress({'step_50': np.zeros(runtime.OUTPUT_SHAPE, dtype=np.float32),
                      'step_25': np.full(runtime.OUTPUT_SHAPE, np.nan, dtype=np.float32)},
                     {'step_50': np.zeros((2, 16), dtype=bool), 'step_25': np.zeros((2, 16), dtype=bool)},
                     {'replay_accepted': False})
            raise runtime.IncompleteRun('first error: fixture budget stop')
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            protocol_path = output / 'fixture_protocol.json'
            protocol_path.write_text('{}', encoding='utf-8')
            with mock.patch.object(runtime, 'contract_module', return_value=SimpleContract(protocol, self.bank)), \
                    mock.patch.object(runtime, 'confined_output', return_value=output), \
                    mock.patch.object(runtime, 'TorchBackend', return_value=backend), \
                    mock.patch.object(runtime, 'run_comparison', side_effect=fail_comparison), \
                    mock.patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_DIR': str(output),
                        'DIFFSHEG_SUPERVISOR_NONCE': 'fixture_nonce',
                        'DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC': repr(time.monotonic())}):
                with self.assertRaisesRegex(runtime.IncompleteRun, 'first error: fixture budget stop'):
                    runtime.worker(protocol_path, output)
            failure = json.loads((output / 'failure.json').read_text())
            self.assertEqual(failure['error'], 'first error: fixture budget stop')
            self.assertEqual(failure['status'], 'INCOMPLETE_NO_SCIENTIFIC_RESULT')
            partial_failure = json.loads((output / 'partial_export_failure.json').read_text())
            self.assertIn('Raw export budget', partial_failure['error'])
            self.assertFalse((output / 'runtime_completion.json').exists())
            self.assertFalse((output / 'partial_outputs.npz').exists())
            self.assertTrue(backend.closed)

    def test_parent_worker_protocol_raw_bytes_must_match_not_only_json_content(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            protocol_path = output / 'protocol.json'
            protocol_path.write_text('{"fixture":1}', encoding='utf-8')
            before = runtime.file_hash(protocol_path)
            runtime.write_new_json(output / 'worker_report.json', dict(
                status='WORKER_COMPLETE_REQUIRES_REVIEW', field_calls=29100,
                replay_accepted=True, state_unchanged=True, gradients_absent=True,
                model_updates=0, protocol_sha256=before))
            runtime.write_new_json(output / 'execution_started.json', dict(protocol_sha256=before))
            protocol_path.write_text('{ "fixture": 1 }\n', encoding='utf-8')
            receipt = dict(status='WORKER_COMPLETE_REQUIRES_REVIEW', completed=True,
                           cleanup_verified=True, optimizer_updates=0)
            with self.assertRaisesRegex(runtime.IncompleteRun, 'raw frozen protocol identity'):
                runtime.publish_completion(output, protocol_path, receipt, started=time.monotonic())
            self.assertFalse((output / 'runtime_completion.json').exists())

    def test_frozen_stopproof_status_alone_does_not_admit_device_or_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'proof.json'
            proof = dict(status='OWNED_PROCESS_STOP_VERIFIED', environment={'python': 'fixture'},
                         device_identity={'uuid': 'fixture'}, supervisor_source_sha256='0' * 64,
                         receipts=[])
            runtime.write_new_json(path, proof)
            protocol = dict(execution_ready=True, target_preflight=dict(
                status='FROZEN_TARGET_PREFLIGHT_READY', readonly_inference_authorized=True,
                environment=proof['environment'], device_identity=proof['device_identity'],
                owned_process_stop_proof=dict(path='proof.json', sha256=runtime.file_hash(path),
                                              bytes=path.stat().st_size)),
                source_hashes={'utils/rollout_process_supervisor.py': '0' * 64})
            with self.assertRaisesRegex(runtime.IncompleteRun, 'Both independently observed'):
                runtime.verify_target_stop_proof(protocol, root=root)
            proof['environment'] = {'python': 'another_runtime'}
            path.unlink(); runtime.write_new_json(path, proof)
            protocol['target_preflight']['owned_process_stop_proof'].update(
                sha256=runtime.file_hash(path), bytes=path.stat().st_size)
            with self.assertRaisesRegex(runtime.IncompleteRun, 'target/environment/supervisor'):
                runtime.verify_target_stop_proof(protocol, root=root)

    def test_real_owned_cpu_watchdog_stops_and_cleans_its_child(self):
        with tempfile.TemporaryDirectory() as folder:
            receipt = owned_stop_fixture(Path(folder) / 'owned_stop')
            self.assertEqual(receipt['automatic_retries'], 0)
            self.assertFalse(receipt['budget_extension'])
            self.assertGreater(receipt['pid'], 0)
            self.assertEqual(receipt['remaining_running_pids'], [])


class SimpleContract:
    def __init__(self, protocol, bank=None):
        self.protocol, self.bank = protocol, bank
    def validate_protocol(self, *args, **kwargs):
        return self.protocol
    def load_bank(self, *args, **kwargs):
        return self.bank


if __name__ == '__main__':
    if '--owned-stop-fixture' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('--owned-stop-fixture', required=True)
        args = parser.parse_args()
        receipt = owned_stop_fixture(args.owned_stop_fixture)
        print(json.dumps({key: receipt.get(key) for key in ('status', 'stop_reason', 'cleanup_verified', 'pid', 'platform')}, indent=2))
    else:
        unittest.main(verbosity=2)
