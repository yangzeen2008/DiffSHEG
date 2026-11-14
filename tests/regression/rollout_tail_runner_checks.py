"""E158 synthetic CPU execution and serial parent failure paths; no research weights."""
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

from assets.run_v5_rollout_tail import (COUNTS, case_budget, create_guard, evaluate_and_save_case,
    file_sha256, main, run_parent, validate_case_report, validate_worker_completion, worker)
from assets.run_v5_rollout_cost_probe import state_identity
from models.flow_matching import FlowMatching
from tests.regression.rollout_stage0_executor_checks import fixture, case, SyntheticField
from utils.rollout_stage0_optimized_runtime import PhaseJournal, read_phase_journal
from utils.rollout_stage0_runtime import ResourceStop, nested_tensor_hash


def synthetic(mode):
    opt, bank, budget = fixture(); budget['max_field_calls'] = COUNTS[mode]['total']
    model = SyntheticField(opt).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for parameter in model.parameters():
        optimizer.state[parameter] = {'step': torch.tensor(1510.),
            'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.ones_like(parameter)}
    return opt, bank, budget, model, optimizer, FlowMatching(opt), case(mode)


def envelope():
    units = [case(mode) for mode in ('self_history', 'cold_start', 'self_history', 'cold_start', 'self_history')]
    for index, unit in enumerate(units):
        unit['case_id'] = str(index)+'/'+unit['case_id']
    return {'cases': units, 'budget': {'wall_time_seconds': 7200, 'case_wall_time_seconds': 1800,
        'start_next_case_min_remaining_seconds': 1800, 'max_cases': 5, 'max_field_calls': 44200,
        'case_max_field_calls': {'cold_start': 8600, 'self_history': 9000}}}


class TailRunnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_both_modes_counts_journal_state_and_entry_history(self):
        outputs = {}
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                opt, bank, budget, model, optimizer, sampler, unit = synthetic(mode)
                before = state_identity(model, optimizer, opt.device); guard = create_guard(budget, opt.device)
                with PhaseJournal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64) as journal:
                    for name in ('worker_started', 'validated', 'runtime_ready', 'state_loaded'):
                        journal.record(unit['case_id'], name, field_calls=0)
                    result = evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget,
                        guard, Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
                self.assertEqual(before, state_identity(model, optimizer, opt.device))
                self.assertEqual(guard.calls, COUNTS[mode]['total']); self.assertEqual(result['counts'], COUNTS[mode])
                report = json.loads((Path(directory)/result['report']['path']).read_text())
                self.assertEqual(len(report['gradients']['components']), 10)
                self.assertEqual(len(report['gradients']['pairwise']), 45)
                self.assertEqual(result['distinct_coverage_additions'], 1)
                generated = np.load(Path(directory)/(unit['case_id']+'.npy'))
                self.assertEqual(generated.shape, (1, 60 if mode == 'cold_start' else 40, 192))
                outputs[mode] = generated
                history_path = Path(directory)/(unit['case_id']+'.history.npy')
                self.assertEqual(history_path.exists(), mode == 'self_history')
                if mode == 'self_history':
                    outputs['entry'] = np.load(history_path)
                else:
                    self.assertEqual(result['array_value_sha256']['entry_history'], nested_tensor_hash(None))
                records = read_phase_journal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64,
                                            expected_head_sha256=result['phase_journal_head_sha256'])
                self.assertEqual(len(records), 25)
                by_stage = {row['stage']: row for row in records}
                self.assertEqual(by_stage['ownership_finished']['details']['additional_field_calls'], 0)
                self.assertEqual(by_stage['history_probe_finished']['field_calls']-by_stage['ownership_finished']['field_calls'], 600)
                base = 800 if mode == 'cold_start' else 1000
                expected = [0]*8 + [base, base*2, base*2, base*2, base*2+600]
                expected += [base*2+600+800*(i+1) for i in range(8)]
                expected += [COUNTS[mode]['total']]*4
                self.assertEqual([row['field_calls'] for row in records], expected)
                self.assertFalse((Path(directory)/'result.json').exists())
        np.testing.assert_array_equal(outputs['entry'], outputs['cold_start'][:, 10:30])
        np.testing.assert_array_equal(outputs['self_history'][:, :30], outputs['cold_start'][:, 30:60])

    def test_guard_rejects_extra_call_and_exhausted_case_budget(self):
        for mode in COUNTS:
            budget = {'wall_time_seconds': 1800, 'host_rss_bytes': 1024,
                      'cuda_allocated_bytes': 0, 'max_field_calls': COUNTS[mode]['total']}
            guard = create_guard(budget, 'cpu', started=0., clock=lambda: 0., rss_reader=lambda: 1, peak_reader=lambda: 1)
            guard.calls = budget['max_field_calls']
            with self.assertRaisesRegex(ResourceStop, 'Field-call cap'):
                guard.before_forward()
            guard = create_guard(budget, 'cpu', started=0., clock=lambda: 1800., rss_reader=lambda: 1, peak_reader=lambda: 1)
            with self.assertRaisesRegex(ResourceStop, 'Wall time cap'):
                guard.check()

    def test_used_guard_fails_before_evaluator_and_saving(self):
        opt, bank, budget, model, optimizer, sampler, unit = synthetic('cold_start')
        with tempfile.TemporaryDirectory() as directory:
            guard = create_guard(budget, opt.device); guard.calls = 1
            with PhaseJournal(Path(directory)/'journal.jsonl', protocol_sha256='a'*64) as journal, \
                 patch('assets.evaluate_v5_rollout_stage0_optimized.evaluate_verified_case', side_effect=AssertionError('No evaluator')):
                with self.assertRaisesRegex(ValueError, 'fresh complete frozen'):
                    evaluate_and_save_case(model, optimizer, sampler, opt, bank, unit, budget, guard,
                        Path(directory), epoch=10, journal=journal, expected_adam_step=1510)
            self.assertFalse(list(Path(directory).rglob('*.npy')))

    def parent_context(self, stack, directory, *, clock=None):
        root = Path(directory); protocol = root/'protocol.json'; protocol.write_text('{}')
        unit = envelope()
        stack.enter_context(patch('assets.prepare_v5_rollout_tail.load_envelope', return_value=unit))
        stack.enter_context(patch('assets.prepare_v5_rollout_tail.validate_protocol', return_value=(unit, {}, root/'inputs.npz')))
        if clock is not None:
            stack.enter_context(patch('assets.run_v5_rollout_tail.time.monotonic', side_effect=clock))
        return root, protocol, root/'run', unit

    def test_default_and_import_are_model_free(self):
        with patch('assets.prepare_v5_rollout_tail.validate_protocol', return_value=(envelope(), {}, None)), \
             patch('assets.run_v5_rollout_tail.worker', side_effect=AssertionError('No worker')), \
             patch('assets.run_v5_rollout_tail.subprocess.Popen', side_effect=AssertionError('No process')), \
             patch('torch.load', side_effect=AssertionError('No weights')):
            self.assertEqual(main(['--protocol', 'synthetic.json']), 0)
        result = subprocess.run([sys.executable, '-c',
            'import sys; import assets.run_v5_rollout_tail; assert "torch" not in sys.modules'],
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parent_less_than_1800_remaining_does_not_start(self):
        values = iter([0., 5401., 5401.])
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root, protocol, output, _ = self.parent_context(stack, directory, clock=lambda: next(values))
            popen = stack.enter_context(patch('assets.run_v5_rollout_tail.subprocess.Popen'))
            self.assertEqual(run_parent(protocol, root, output), 2); popen.assert_not_called()
            receipt = json.loads((output/'parent_receipt.json').read_text())
            self.assertEqual(receipt['child_processes_started'], 0)
            self.assertEqual(receipt['stage0_cases_completed'], 0)
            self.assertFalse((output/'result.json').exists())

    def test_parent_timeout_kills_only_owned_child_and_stops_all_later(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root, protocol, output, _ = self.parent_context(stack, directory)
            popen = stack.enter_context(patch('assets.run_v5_rollout_tail.subprocess.Popen'))
            child = popen.return_value; child.wait.side_effect = [subprocess.TimeoutExpired('owned', 1800), 0]
            self.assertEqual(run_parent(protocol, root, output), 2)
            popen.assert_called_once(); child.kill.assert_called_once_with()
            self.assertEqual(child.wait.call_count, 2)
            self.assertTrue((output/'cases/01/watchdog_stop.json').exists())
            self.assertFalse((output/'cases/02').exists()); self.assertFalse((output/'result.json').exists())
            self.assertNotIn('start_new_session', popen.call_args.kwargs)

    def test_parent_child_failure_or_missing_result_never_starts_second(self):
        for exit_code in (1, 0):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                root, protocol, output, _ = self.parent_context(stack, directory)
                popen = stack.enter_context(patch('assets.run_v5_rollout_tail.subprocess.Popen'))
                popen.return_value.wait.return_value = exit_code
                self.assertEqual(run_parent(protocol, root, output), 1)
                popen.assert_called_once(); self.assertFalse((output/'cases/02').exists())
                self.assertFalse((output/'result.json').exists())

    def test_parent_independent_numerical_failure_stops_next_case(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root, protocol, output, unit = self.parent_context(stack, directory)
            def launch(*args, **kwargs):
                target = output/'cases/01'; (target/'result.json').write_text('{}')
                from unittest.mock import Mock
                child = Mock(); child.wait.return_value = 0
                return child
            popen = stack.enter_context(patch('assets.run_v5_rollout_tail.subprocess.Popen', side_effect=launch))
            stack.enter_context(patch('assets.run_v5_rollout_tail.validate_worker_completion',
                return_value={'phase_journal_head_sha256': 'a'*64}))
            review = stack.enter_context(patch('assets.verify_v5_rollout_tail._review_case_validated',
                return_value={'status': 'FAIL_NOT_VERIFIED'}))
            self.assertEqual(run_parent(protocol, root, output), 1)
            popen.assert_called_once(); review.assert_called_once()
            self.assertTrue((output/'cases/01/parent_receipt.json').exists())
            self.assertTrue((output/'cases/01/case_review.json').exists())
            self.assertFalse((output/'cases/02').exists()); self.assertFalse((output/'result.json').exists())

    def test_parent_serial_five_case_aggregate_and_sealed_hashes(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root, protocol, output, unit = self.parent_context(stack, directory)
            events, results = [], {}
            def launch(command, **kwargs):
                index = int(command[command.index('--_case-index')+1]); events.append(('start', index))
                self.assertEqual(events[:-1], [(kind, i) for i in range(index) for kind in ('start', 'wait', 'review')])
                target = Path(command[command.index('--out')+1]); result = {'phase_journal_head_sha256': 'a'*64,
                    'report': {'path': 'report.json'}, 'artifacts_sha256': {'motion.npy': 'b'*64},
                    'counts': COUNTS[unit['cases'][index]['mode']]}
                results[index] = result
                for name in ('result.json', 'phase_journal.jsonl', 'report.json', 'motion.npy'):
                    (target/name).write_text('{}')
                from unittest.mock import Mock
                child = Mock(); child.wait.side_effect = lambda **unused: events.append(('wait', index)) or 0
                return child
            def review(*args, **kwargs):
                events.append(('review', args[4])); return {'status': 'PASS_COMPLETE_TAIL_CASE_DIAGNOSTICS_ONLY'}
            stack.enter_context(patch('assets.run_v5_rollout_tail.subprocess.Popen', side_effect=launch))
            stack.enter_context(patch('assets.run_v5_rollout_tail.validate_worker_completion',
                side_effect=lambda directory, digest, case, index: results[index]))
            stack.enter_context(patch('assets.verify_v5_rollout_tail._review_case_validated', side_effect=review))
            self.assertEqual(run_parent(protocol, root, output), 0)
            result = json.loads((output/'result.json').read_text())
            receipt = json.loads((output/'parent_receipt.json').read_text())
            self.assertEqual(result['counts']['total'], 44200)
            self.assertEqual(result['counts']['per_case'], [9000, 8600, 9000, 8600, 9000])
            self.assertEqual(result['stage0_cases_completed'], 5)
            self.assertEqual(receipt['child_processes_started'], 5)
            self.assertEqual(receipt['result_sha256'], file_sha256(output/'result.json'))
            for row in result['cases']:
                for name in ('result', 'parent_receipt', 'case_review', 'phase_journal', 'report'):
                    self.assertEqual(row[name]['sha256'], file_sha256(output/row[name]['path']))

    def test_cuda_initialized_before_peak_reset_and_checkpoint_loading(self):
        events = []
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory); protocol = root/'protocol.json'; protocol.write_text('{}')
            unit = envelope(); unit['budget'].update(min_cuda_free_bytes=34*2**30, cuda_allocated_bytes=32*2**30)
            stack.enter_context(patch('assets.prepare_v5_rollout_tail.load_envelope', return_value=unit))
            stack.enter_context(patch('assets.prepare_v5_rollout_tail.validate_protocol',
                return_value=(unit, {'checkpoint': {'path': 'unused.tar'}}, root/'unused.npz')))
            stack.enter_context(patch('torch.cuda.is_available', return_value=True))
            for name in ('init', 'set_device', 'reset_peak_memory_stats'):
                stack.enter_context(patch('torch.cuda.'+name, side_effect=lambda *args, name=name: events.append(name)))
            stack.enter_context(patch('torch.cuda.mem_get_info', return_value=(40*2**30, 48*2**30)))
            stack.enter_context(patch('torch.cuda.set_per_process_memory_fraction'))
            stack.enter_context(patch('torch.set_num_threads')); stack.enter_context(patch('torch.use_deterministic_algorithms'))
            for obj, name in ((torch.backends.cudnn, 'benchmark'), (torch.backends.cudnn, 'deterministic'),
                              (torch.backends.cuda.matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32')):
                stack.callback(setattr, obj, name, getattr(obj, name))
            stack.enter_context(patch('assets.run_v5_rollout_tail.create_guard')).return_value.peak_rss = 0
            stack.enter_context(patch('torch.load', side_effect=RuntimeError('Stop before weights')))
            with self.assertRaisesRegex(RuntimeError, 'before weights'):
                worker(protocol, root, root, case_index=0, parent_started=0., case_started=0.)
            self.assertEqual(events, ['init', 'set_device', 'reset_peak_memory_stats'])


if __name__ == '__main__':
    unittest.main()
