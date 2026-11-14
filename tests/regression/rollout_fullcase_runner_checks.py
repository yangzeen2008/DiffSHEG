"""E157 CPU-only full-case and parent failure-path checks; no research weights."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets.run_v5_rollout_fullcase import (COUNTS, create_guard, evaluate_and_save_case,
    file_sha256, main, validate_fullcase_report, validate_worker_completion, worker)
from assets.run_v5_rollout_cost_probe import state_identity
from assets.run_v5_rollout_stage0 import case_features
from models.flow_matching import FlowMatching
from tests.regression.rollout_stage0_executor_checks import fixture, case, SyntheticField
from utils.rollout_stage0 import run_stage0_rollout
from utils.rollout_stage0_optimized_runtime import PhaseJournal, read_phase_journal
from utils.rollout_stage0_runtime import ResourceStop


def synthetic():
    opt, bank, budget = fixture(); budget['max_field_calls'] = 9000
    model = SyntheticField(opt).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for parameter in model.parameters():
        optimizer.state[parameter] = {'step': torch.tensor(1510.),
            'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.ones_like(parameter)}
    sampler = FlowMatching(opt); unit = case('self_history')
    ordinary = run_stage0_rollout(sampler, model, case_features(bank, unit, opt, opt.device),
        shape=(1, 34, 192), branch='self_history', seed=unit['seed'], mode='normal', device=opt.device)
    return opt, bank, budget, model, optimizer, sampler, unit, ordinary['committed'].cpu().numpy().copy()


class FullCaseRunnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def evaluate(self, directory, *, change_reference=None):
        opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
        before = state_identity(model, optimizer, opt.device)
        if change_reference:
            reference = change_reference(reference)
        guard = create_guard(budget, opt.device)
        with PhaseJournal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64) as journal:
            result = evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget,
                guard, reference, Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
        self.assertEqual(before, state_identity(model, optimizer, opt.device))
        return result, guard

    def test_complete_actual_rk4_fullcase_saves_ten_components_45_pairs_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            result, guard = self.evaluate(directory)
            self.assertEqual(guard.calls, 9000); self.assertEqual(result['counts'], COUNTS)
            self.assertEqual(result['reference_max_abs'], 0.)
            self.assertEqual(result['cpu_gradient_storage_bytes'], 160)
            self.assertEqual(result['distinct_coverage_additions'], 0)
            report = json.loads((Path(directory)/result['report']['path']).read_text())
            self.assertEqual(len(report['gradients']['components']), 10)
            self.assertEqual(len(report['gradients']['pairwise']), 45)
            self.assertEqual(report['sampler_counts']['model_forward_calls_total'], 8000)
            for relative, digest in result['artifacts_sha256'].items():
                self.assertEqual(file_sha256(Path(directory)/relative), digest)
            history = np.load(Path(directory)/(result['case']['case_id']+'.history.npy'))
            self.assertEqual(history.shape, (1, 20, 192))
            self.assertEqual(history.dtype, np.float32)
            self.assertEqual(file_sha256(Path(directory)/result['report']['path']), result['report']['sha256'])
            records = read_phase_journal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64,
                                        expected_head_sha256=result['phase_journal_head_sha256'])
            self.assertEqual(len(records), 21)
            self.assertEqual(records[-2]['stage'], 'state_verified')
            self.assertEqual(records[-1]['stage'], 'artifacts_saved')
            self.assertEqual([item['field_calls'] for item in records],
                [0, 0, 0, 0, 1000, 2000, 2000, 2000, 2600, 3400, 4200,
                 5000, 5800, 6600, 7400, 8200, 9000, 9000, 9000, 9000, 9000])
            self.assertTrue(all(value >= 0 for value in result['timing_seconds'].values()))
            self.assertFalse((Path(directory)/'result.json').exists())

    def test_archived_reference_difference_fails_before_saving_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'parity failed'):
                self.evaluate(directory, change_reference=lambda value: value + np.float32(1e-6))
            self.assertFalse(list(Path(directory).rglob('*.npy')))
            self.assertFalse((Path(directory)/'result.json').exists())

    def test_nonfinite_reference_and_used_guard_fail_before_model_execution(self):
        opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
        with tempfile.TemporaryDirectory() as directory:
            with PhaseJournal(Path(directory)/'journal.jsonl', protocol_sha256='a'*64) as journal:
                guard = create_guard(budget, opt.device); guard.calls = 1
                with self.assertRaisesRegex(ValueError, 'fresh 9000-call'):
                    evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget,
                        guard, reference, Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
                guard.calls = 0; reference[0, 0, 0] = np.nan
                with self.assertRaisesRegex(ValueError, 'Finite float32'):
                    evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget,
                        guard, reference, Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
                self.assertEqual(guard.calls, 0)

    def test_phase_journal_failure_cannot_produce_case_report(self):
        opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
        with tempfile.TemporaryDirectory() as directory:
            guard = create_guard(budget, opt.device)
            with PhaseJournal(Path(directory)/'journal.jsonl', protocol_sha256='a'*64) as journal, \
                 patch.object(journal, 'record', side_effect=OSError('disk unavailable')):
                with self.assertRaisesRegex(OSError, 'disk unavailable'):
                    evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget,
                        guard, reference, Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
            self.assertEqual(guard.calls, 0)
            self.assertFalse(list(Path(directory).rglob('*.npy')))

    def test_guard_rejects_9001st_call_before_increment(self):
        budget = {'wall_time_seconds': 1800, 'host_rss_bytes': 32*1024**3,
                  'cuda_allocated_bytes': 0, 'max_field_calls': 9000}
        guard = create_guard(budget, 'cpu', clock=lambda: 0., rss_reader=lambda: 1, peak_reader=lambda: 2)
        for _ in range(9000):
            guard.before_forward()
        with self.assertRaisesRegex(ResourceStop, 'Field-call cap'):
            guard.before_forward()
        self.assertEqual(guard.calls, 9000)

    def test_guard_budget_includes_parent_start_and_process_peak(self):
        budget = {'wall_time_seconds': 1800, 'host_rss_bytes': 1024,
                  'cuda_allocated_bytes': 0, 'max_field_calls': 9000}
        guard = create_guard(budget, 'cpu', started=10., clock=lambda: 1810.,
                             rss_reader=lambda: 1, peak_reader=lambda: 1)
        with self.assertRaisesRegex(ResourceStop, 'Wall time cap'):
            guard.check()
        guard = create_guard(budget, 'cpu', clock=lambda: 0., rss_reader=lambda: 1, peak_reader=lambda: 1025)
        with self.assertRaisesRegex(ResourceStop, 'lifetime host RSS'):
            guard.check()

    def test_default_validates_without_worker_or_subprocess_or_model_load(self):
        with patch('assets.prepare_v5_rollout_fullcase.validate_protocol', return_value=({'case': {}, 'budget': {}}, {}, None, None)), \
             patch('assets.run_v5_rollout_fullcase.worker', side_effect=AssertionError('No worker')), \
             patch('assets.run_v5_rollout_fullcase.subprocess.Popen', side_effect=AssertionError('No process')), \
             patch('torch.load', side_effect=AssertionError('No model weights')):
            self.assertEqual(main(['--protocol', 'synthetic.json']), 0)

    def test_worker_initializes_cuda_before_peak_reset_and_checkpoint_loading(self):
        events, initialized = [], [False]
        def initialize():
            initialized[0] = True; events.append('init')
        def reset(device):
            if not initialized[0]:
                raise RuntimeError('Invalid device argument 0: did you call init?')
            events.append('reset_peak')
        def memory(device):
            self.assertTrue(initialized[0]); events.append('mem_get_info')
            return 40*1024**3, 48*1024**3
        def load(*args, **kwargs):
            events.append('load_checkpoint'); raise StopIteration('Stop before loading weights')
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory); protocol = root/'protocol.json'; protocol.write_text('{}')
            envelope = {'case': {'case_id': 'synthetic/144123/self_history'},
                'budget': {'min_cuda_free_bytes': 34*1024**3, 'cuda_allocated_bytes': 32*1024**3}}
            stack.enter_context(patch('assets.prepare_v5_rollout_fullcase.load_envelope', return_value=envelope))
            stack.enter_context(patch('assets.prepare_v5_rollout_fullcase.validate_protocol',
                return_value=(envelope, {'checkpoint': {'path': 'not-read.tar'}}, root/'unused.npz', root/'unused.npy')))
            stack.enter_context(patch('torch.cuda.is_available', return_value=True))
            stack.enter_context(patch('torch.cuda.init', side_effect=initialize))
            stack.enter_context(patch('torch.cuda.set_device', side_effect=lambda device: events.append('set_device')))
            stack.enter_context(patch('torch.cuda.reset_peak_memory_stats', side_effect=reset))
            stack.enter_context(patch('torch.cuda.mem_get_info', side_effect=memory))
            stack.enter_context(patch('torch.cuda.set_per_process_memory_fraction'))
            stack.enter_context(patch('torch.set_num_threads')); stack.enter_context(patch('torch.use_deterministic_algorithms'))
            for obj, name in ((torch.backends.cudnn, 'benchmark'), (torch.backends.cudnn, 'deterministic'),
                              (torch.backends.cuda.matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32')):
                stack.callback(setattr, obj, name, getattr(obj, name))
            guard = stack.enter_context(patch('assets.run_v5_rollout_fullcase.create_guard')).return_value
            guard.peak_rss = 0
            stack.enter_context(patch('torch.load', side_effect=load))
            with self.assertRaisesRegex(RuntimeError, 'did you call init'):
                torch.cuda.reset_peak_memory_stats(torch.device('cuda:0'))
            with self.assertRaisesRegex(StopIteration, 'before loading weights'):
                worker(protocol, root, root, parent_started=0.)
            self.assertEqual(events, ['init', 'set_device', 'reset_peak', 'mem_get_info', 'load_checkpoint'])
            self.assertFalse((root/'result.json').exists())

    def test_parent_timeout_kills_only_owned_child_and_has_no_completion_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory)/'protocol.json'; protocol.write_text('{}'); output = Path(directory)/'run'
            with patch('assets.prepare_v5_rollout_fullcase.load_envelope', return_value={'budget': {'wall_time_seconds': 1800}}), \
                 patch('assets.run_v5_rollout_fullcase.subprocess.Popen') as popen, \
                 patch('assets.prepare_v5_rollout_fullcase.validate_protocol', side_effect=AssertionError('Lightweight parent')):
                child = popen.return_value; child.wait.side_effect = [subprocess.TimeoutExpired('own-worker', 1800), 0]
                self.assertEqual(main(['--protocol', str(protocol), '--execute', '--out', str(output)]), 2)
                child.kill.assert_called_once_with(); self.assertEqual(child.wait.call_count, 2)
                receipt = json.loads((output/'watchdog_stop.json').read_text())
                self.assertEqual(receipt['status'], 'FULL_CASE_WALL_CAP_STOPPED_INCOMPLETE')
                self.assertFalse((output/'parent_receipt.json').exists())

    def test_parent_zero_exit_without_result_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory)/'protocol.json'; protocol.write_text('{}'); output = Path(directory)/'run'
            with patch('assets.prepare_v5_rollout_fullcase.load_envelope', return_value={'budget': {'wall_time_seconds': 1800}}), \
                 patch('assets.run_v5_rollout_fullcase.subprocess.Popen') as popen:
                popen.return_value.wait.return_value = 0
                self.assertEqual(main(['--protocol', str(protocol), '--execute', '--out', str(output)]), 1)
                self.assertEqual(json.loads((output/'parent_receipt.json').read_text())['status'], 'WORKER_STOPPED_INCOMPLETE')

    def test_stopped_sentinel_cannot_be_sealed_even_after_worker_zero_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory); (output/'stopped.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'stopped run'):
                validate_worker_completion(output, 'a'*64, {})

    def test_runner_import_does_not_import_torch(self):
        result = subprocess.run([sys.executable, '-c',
            'import sys; import assets.run_v5_rollout_fullcase; assert "torch" not in sys.modules'],
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
