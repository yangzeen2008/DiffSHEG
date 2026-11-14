"""E161 CLI/heartbeat failure controls; no research weights or CUDA execution."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import torch

from assets.run_v5_rollout_combination import WorkerHeartbeat, create_guard, initialize_cuda, main, review_worker


class CombinationRunnerChecks(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory).resolve()
        path = root / 'protocol.json'
        path.write_text('{}', encoding='utf-8')
        protocol = {'cases': [{'case_id': 'fixed/cold_start'}, {'case_id': 'fixed/self_history'}],
                    'budget': {'wall_time_seconds': 3600, 'case_wall_time_seconds': 1800}}
        return root, path, protocol

    def test_default_does_not_create_output_or_launch_or_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            with patch('assets.prepare_v5_rollout_combination.validate_protocol',
                       return_value=(protocol, None, None, None)), \
                 patch('utils.rollout_process_supervisor.supervise_worker', side_effect=AssertionError('launch forbidden')), \
                 patch('torch.load', side_effect=AssertionError('weights forbidden')), \
                 patch('torch.cuda.init', side_effect=AssertionError('CUDA forbidden')):
                self.assertEqual(main(['--protocol', str(path), '--root', str(root)]), 0)
            self.assertEqual(list(root.iterdir()), [path])

    def test_digest_mismatch_refuses_before_any_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            with patch('assets.prepare_v5_rollout_combination.validate_protocol',
                       return_value=(protocol, None, None, None)), \
                 patch('assets.prepare_v5_rollout_combination.load_envelope', return_value=protocol), \
                 patch('utils.rollout_process_supervisor.supervise_worker', side_effect=AssertionError('launch forbidden')):
                with self.assertRaisesRegex(ValueError, 'digest differs'):
                    main(['--protocol', str(path), '--root', str(root), '--execute',
                          '--expected-protocol-sha256', 'f' * 64])
            self.assertFalse((root / 'run_v1').exists())

    def test_parent_envelope_and_digest_reads_refuse_oversize_regular_files(self):
        from assets.prepare_v5_rollout_combination import load_envelope
        from assets.run_v5_rollout_combination import file_sha256
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'protocol.json'
            path.write_bytes(b'x' * ((256 << 10) + 1))
            with self.assertRaisesRegex(ValueError, 'Oversized protocol'):
                load_envelope(path)
            with self.assertRaisesRegex(ValueError, 'size limit'):
                file_sha256(path, limit=256 << 10)

    def test_unsupervised_internal_worker_refuses_without_writing(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root, path, _ = self.fixture(directory)
            with patch('assets.run_v5_rollout_combination.worker', side_effect=AssertionError('unsupervised')):
                with self.assertRaisesRegex(ValueError, 'owning supervisor'):
                    main(['--protocol', str(path), '--root', str(root), '--out', str(root),
                          '--_worker', '--expected-protocol-sha256', 'f' * 64])
            self.assertEqual(list(root.iterdir()), [path])

    def test_existing_run_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            output = root / 'existing'; output.mkdir()
            marker = output / 'keep'; marker.write_bytes(b'old evidence')
            with patch('assets.prepare_v5_rollout_combination.validate_protocol',
                       return_value=(protocol, None, None, None)), \
                 patch('assets.prepare_v5_rollout_combination.load_envelope', return_value=protocol):
                with self.assertRaises(FileExistsError):
                    main(['--protocol', str(path), '--root', str(root), '--out', str(output), '--execute'])
            self.assertEqual(marker.read_bytes(), b'old evidence')

    def test_stopped_supervisor_never_enters_independent_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            receipt = {'completed': False, 'exit_code': -9, 'stop_reason': 'hard deadline'}
            with patch('assets.prepare_v5_rollout_combination.validate_protocol',
                       side_effect=AssertionError('Broad parent hashes forbidden')), \
                 patch('assets.prepare_v5_rollout_combination.load_envelope', return_value=protocol), \
                 patch('utils.rollout_process_supervisor.supervise_worker', return_value=receipt) as supervise, \
                 patch('assets.verify_v5_rollout_combination.verify_run', side_effect=AssertionError('review forbidden')):
                self.assertEqual(main(['--protocol', str(path), '--root', str(root), '--execute']), 2)
            command, output, budget = supervise.call_args.args
            self.assertIn('--_worker', command)
            self.assertEqual(budget['case_ids'], ['fixed/cold_start', 'fixed/self_history'])
            self.assertLessEqual(budget['aggregate_started_monotonic'], time.monotonic())
            self.assertEqual(json.loads((output / 'parent_receipt.json').read_text()), receipt)
            self.assertFalse((output / 'independent_review.json').exists())

    def test_model_free_review_exception_is_saved_and_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, _ = self.fixture(directory)
            supervised = root / 'review_supervision'; supervised.mkdir()
            from assets.run_v5_rollout_combination import file_sha256
            with patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_DIR': str(supervised),
                                         'DIFFSHEG_SUPERVISOR_NONCE': 'owned-nonce'}), \
                 patch('assets.verify_v5_rollout_combination.verify_run', side_effect=ValueError('truncated raw gradient')):
                self.assertEqual(review_worker(path, root, root, expected_protocol_sha256=file_sha256(path)), 2)
            review = json.loads((root / 'independent_review.json').read_text())
            self.assertFalse(review['passed'])
            self.assertEqual(review['reason'], 'truncated raw gradient')
            self.assertFalse((supervised / 'worker_finish.json').exists())

    def test_parent_review_reuses_initial_aggregate_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            calls = []
            def supervised(command, output, budget, **kwargs):
                calls.append((command, dict(budget)))
                if '--_review-worker' in command:
                    (output.parent / 'independent_review.json').write_text('{"passed":true}', encoding='utf-8')
                return {'completed': True, 'exit_code': 0, 'cleanup_verified': True}
            with patch('assets.prepare_v5_rollout_combination.validate_protocol',
                       return_value=(protocol, None, None, None)), \
                 patch('assets.prepare_v5_rollout_combination.load_envelope', return_value=protocol), \
                 patch('utils.rollout_process_supervisor.supervise_worker', side_effect=supervised):
                self.assertEqual(main(['--protocol', str(path), '--root', str(root), '--execute']), 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1]['aggregate_started_monotonic'], calls[1][1]['aggregate_started_monotonic'])
            self.assertEqual(calls[1][1]['case_ids'], ['independent_review'])

    def test_final_receipt_save_overrun_cannot_remain_accepted(self):
        from assets.run_v5_rollout_combination import write_json as original_write
        with tempfile.TemporaryDirectory() as directory:
            root, path, protocol = self.fixture(directory)
            clock = [0.]
            def supervised(command, output, budget, **kwargs):
                if '--_review-worker' in command:
                    (output.parent / 'independent_review.json').write_text('{"passed":true}', encoding='utf-8')
                return {'completed': True, 'exit_code': 0, 'cleanup_verified': True}
            def save(file_path, payload):
                original_write(file_path, payload)
                if Path(file_path).name == 'acceptance_receipt.json':
                    clock[0] = 3601.
            with patch('assets.prepare_v5_rollout_combination.load_envelope', return_value=protocol), \
                 patch('utils.rollout_process_supervisor.supervise_worker', side_effect=supervised), \
                 patch('assets.run_v5_rollout_combination.time.monotonic', side_effect=lambda: clock[0]), \
                 patch('assets.run_v5_rollout_combination.write_json', side_effect=save):
                self.assertEqual(main(['--protocol', str(path), '--root', str(root), '--execute']), 2)
            acceptance = json.loads((root / 'run_v1/acceptance_receipt.json').read_text())
            self.assertFalse(acceptance['accepted'])
            self.assertIn('deadline', acceptance['reason'])

    def test_cuda_initialization_order_and_insufficient_memory_refusal(self):
        events = []
        with ExitStack() as stack:
            stack.enter_context(patch('torch.cuda.is_available', return_value=True))
            stack.enter_context(patch('torch.cuda.init', side_effect=lambda: events.append('init')))
            stack.enter_context(patch('torch.cuda.set_device', side_effect=lambda device: events.append('device')))
            stack.enter_context(patch('torch.cuda.reset_peak_memory_stats', side_effect=lambda device: events.append('peak')))
            stack.enter_context(patch('torch.cuda.mem_get_info', side_effect=lambda device: (1, 48 << 30)))
            fraction = stack.enter_context(patch('torch.cuda.set_per_process_memory_fraction'))
            with self.assertRaisesRegex(RuntimeError, 'Insufficient free CUDA'):
                initialize_cuda({'min_cuda_free_bytes': 34 << 30, 'cuda_allocated_bytes': 32 << 30})
            self.assertEqual(events, ['init', 'device', 'peak'])
            fraction.assert_not_called()

    def test_heartbeat_is_bound_and_finish_preserves_final_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            with patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_DIR': str(output),
                                         'DIFFSHEG_SUPERVISOR_NONCE': 'owned-nonce'}):
                heartbeat = WorkerHeartbeat(output, 'fixed/cold_start', interval=10.)
                heartbeat.start()
                first = json.loads((output / 'heartbeat.json').read_text())
                self.assertEqual(first['seq'], 1)
                self.assertEqual(first['nonce'], 'owned-nonce')
                heartbeat.set_case('fixed/self_history', 'saving')
                heartbeat.finish(['fixed/cold_start', 'fixed/self_history'])
                heartbeat.close()
                last = json.loads((output / 'heartbeat.json').read_text())
                finish = json.loads((output / 'worker_finish.json').read_text())
                self.assertEqual(last['seq'], finish['heartbeat_seq'])
                self.assertEqual(last['case_id'], 'fixed/self_history')
                self.assertFalse(heartbeat.thread.is_alive())

    def test_telemetry_failure_is_not_replaced_by_zero_or_success(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            with patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_DIR': str(output),
                                         'DIFFSHEG_SUPERVISOR_NONCE': 'owned-nonce'}):
                heartbeat = WorkerHeartbeat(output, 'fixed/cold_start', interval=.01)
                heartbeat.start()
                heartbeat.telemetry = lambda: (_ for _ in ()).throw(OSError('telemetry broken'))
                heartbeat.thread.join(timeout=2.)
                with self.assertRaisesRegex(RuntimeError, 'telemetry broken'):
                    heartbeat.finish(['fixed/cold_start', 'fixed/self_history'])
                self.assertFalse((output / 'worker_finish.json').exists())

    def test_permanent_atomic_rename_failure_is_bounded_and_never_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            with patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_DIR': str(output),
                                         'DIFFSHEG_SUPERVISOR_NONCE': 'owned-nonce'}):
                heartbeat = WorkerHeartbeat(output, 'fixed/cold_start')
                started = time.monotonic()
                with patch('assets.run_v5_rollout_combination.os.replace', side_effect=PermissionError('held file')):
                    with self.assertRaisesRegex(PermissionError, 'held file'):
                        heartbeat.start()
                self.assertLess(time.monotonic() - started, .5)
                self.assertFalse((output / 'worker_finish.json').exists())

    def guard(self):
        from types import SimpleNamespace
        heartbeat = SimpleNamespace(check=lambda: None, lock=threading.Lock(), stage='test')
        budget = {'wall_time_seconds': 100., 'aggregate_wall_time_seconds': 200.,
                  'host_rss_bytes': 32 << 30, 'cuda_allocated_bytes': 32 << 30,
                  'cpu_gradient_storage_bytes': 8 << 30, 'max_field_calls': 2}
        now = time.monotonic()
        return create_guard(budget, 'cpu', heartbeat, case_started=now, aggregate_started=now)

    def test_field_cap_stops_before_incrementing_the_next_forward(self):
        from utils.rollout_stage0_runtime import ResourceStop
        guard = self.guard()
        guard.before_forward(); guard.before_forward()
        with self.assertRaisesRegex(ResourceStop, 'Field-call cap'):
            guard.before_forward()
        self.assertEqual(guard.calls, 2)

    def test_aggregate_and_cpu_storage_caps_are_enforced(self):
        from utils.rollout_stage0_runtime import ResourceStop
        guard = self.guard()
        guard.gradient_bytes = (8 << 30) + 1
        with self.assertRaisesRegex(ResourceStop, 'gradient storage'):
            guard.check()
        guard.gradient_bytes = 0
        guard.budget['aggregate_wall_time_seconds'] = -1.
        with self.assertRaisesRegex(ResourceStop, 'Aggregate wall'):
            guard.check()


if __name__ == '__main__':
    unittest.main()
