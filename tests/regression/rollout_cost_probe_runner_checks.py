"""CPU-only bounded probe checks. No study weights, CUDA or optimizer update."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch

from assets.run_v5_rollout_cost_probe import (create_guard, evaluate_probe, main, save_probe_arrays,
                                              state_identity, validate_adam, worker)
from assets.run_v5_rollout_stage0 import case_features
from models.flow_matching import FlowMatching
from tests.regression.rollout_stage0_executor_checks import fixture, case, SyntheticField
from utils.rollout_stage0 import run_stage0_rollout
from utils.rollout_stage0_optimized_runtime import PhaseJournal, read_phase_journal
from utils.rollout_stage0_runtime import ResourceStop


def synthetic():
    opt, bank, budget = fixture()
    budget['max_field_calls'] = 2200
    model = SyntheticField(opt).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for parameter in model.parameters():
        optimizer.state[parameter] = {'step': torch.tensor(1510.),
            'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.ones_like(parameter)}
    sampler = FlowMatching(opt)
    unit = case('self_history')
    reference = run_stage0_rollout(sampler, model, case_features(bank, unit, opt, opt.device),
        shape=(1, 34, 192), branch='self_history', seed=unit['seed'], mode='normal', device=opt.device)
    return opt, bank, budget, model, optimizer, sampler, unit, reference['committed'].cpu().numpy().copy()


class CostProbeRunnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def run_synthetic(self, directory, *, reference_override=None):
        opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
        before = state_identity(model, optimizer, opt.device)
        if reference_override is not None:
            reference = reference_override(reference)
        guard = create_guard(budget, opt.device)
        with PhaseJournal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64) as journal:
            result = evaluate_probe(model, optimizer, sampler, opt, bank, unit, budget, guard, reference,
                                    journal=journal, expected_adam_step=1510)
        self.assertEqual(before, state_identity(model, optimizer, opt.device))
        return result, guard

    def test_full_self_history_2200_calls_exact_masks_state_and_array_save(self):
        with tempfile.TemporaryDirectory() as directory:
            (report, generated, history, jacobians), guard = self.run_synthetic(directory)
            self.assertEqual(guard.calls, 2200)
            self.assertEqual(report['counts'], {'checkpoint_forward': 1000, 'optimized_before': 0,
                'legacy_by_chunk': [600, 400, 200, 0], 'legacy_total': 1200, 'optimized_after': 0,
                'raw_local_jacobian_capture': 0, 'total': 2200})
            self.assertEqual(report['reference_max_abs'], 0)
            self.assertEqual(report['state_before'], report['state_after'])
            self.assertEqual(report['probes']['optimized_before'], report['probes']['optimized_after'])
            expected = np.zeros((4, 1, 34, 192), np.float32); expected[:, :, 20:30] = 1
            np.testing.assert_array_equal(jacobians['legacy_local'], expected)
            np.testing.assert_array_equal(jacobians['optimized_local'], expected)
            routes = np.zeros((4, 4, 1, 10, 192), np.float32)
            for index in range(4):
                routes[index, index] = 1
            np.testing.assert_array_equal(jacobians['optimized_routes'], routes)
            records = read_phase_journal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64,
                                        expected_head_sha256=report['phase_journal_head_sha256'])
            self.assertEqual([item['field_calls'] for item in records],
                             [0, 1000, 1000, 1600, 2000, 2200, 2200, 2200, 2200, 2200, 2200, 2200])
            artifacts, raw = save_probe_arrays(directory, report, generated, history, jacobians)
            self.assertEqual(set(artifacts), {'committed', 'entry_history'})
            self.assertEqual(raw['path'], 'raw_jacobians.npz')
            np.testing.assert_array_equal(np.load(Path(directory)/'entry_history.npy'), history)
            self.assertFalse((Path(directory)/'result.json').exists())
            with self.assertRaises(FileExistsError):
                save_probe_arrays(directory, report, generated, history, jacobians)

    def test_wrong_saved_reference_fails_without_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'parity failed'):
                self.run_synthetic(directory, reference_override=lambda reference: reference + .02)
            self.assertFalse((Path(directory)/'result.json').exists())
            records = read_phase_journal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64)
            self.assertNotIn('state_verified', [record['stage'] for record in records])

    def test_state_mutation_fails_before_arrays_can_be_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
            real_identity = state_identity
            calls = []
            def altered(*args):
                value = real_identity(*args)
                calls.append(1)
                if len(calls) == 2:
                    value['adam'] = 'b'*64
                return value
            with PhaseJournal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64) as journal, \
                 patch('assets.run_v5_rollout_cost_probe.state_identity', side_effect=altered):
                with self.assertRaisesRegex(RuntimeError, 'identity failed'):
                    evaluate_probe(model, optimizer, sampler, opt, bank, unit, budget,
                        create_guard(budget, opt.device), reference, journal=journal, expected_adam_step=1510)
            self.assertFalse(list(Path(directory).glob('*.npy')))
            self.assertFalse((Path(directory)/'result.json').exists())

    def test_complete_adam_exact_integer_step_and_no_existing_grad_required(self):
        opt, _, _, model, optimizer, _, _, _ = synthetic()
        parameter = next(model.parameters())
        optimizer.state[parameter]['step'] = torch.tensor(1510.5)
        with self.assertRaisesRegex(ValueError, 'step'):
            validate_adam(model, optimizer, expected_adam_step=1510)
        optimizer.state[parameter]['step'] = torch.tensor(1510.)
        state = optimizer.state.pop(parameter)
        with self.assertRaisesRegex(ValueError, 'Complete Adam'):
            validate_adam(model, optimizer, expected_adam_step=1510)
        optimizer.state[parameter] = state
        parameter.grad = torch.zeros_like(parameter)
        with self.assertRaisesRegex(ValueError, 'Existing parameter gradients'):
            validate_adam(model, optimizer, expected_adam_step=1510)

    def test_guard_rejects_2201st_call_before_increment_and_lifetime_peak(self):
        budget = {'wall_time_seconds': 600, 'host_rss_bytes': 32*1024**3,
                  'cuda_allocated_bytes': 0, 'max_field_calls': 2200}
        guard = create_guard(budget, 'cpu', clock=lambda: 0., rss_reader=lambda: 1, peak_reader=lambda: 2)
        for _ in range(2200):
            guard.before_forward()
        with self.assertRaisesRegex(ResourceStop, 'Field-call cap'):
            guard.before_forward()
        self.assertEqual(guard.calls, 2200)
        guard = create_guard(budget, 'cpu', clock=lambda: 0., rss_reader=lambda: 1,
                             peak_reader=lambda: 33*1024**3)
        with self.assertRaisesRegex(ResourceStop, 'lifetime host RSS'):
            guard.check()

    def test_guard_includes_parent_startup_in_cooperative_deadline(self):
        budget = {'wall_time_seconds': 600, 'host_rss_bytes': 1024,
                  'cuda_allocated_bytes': 0, 'max_field_calls': 2200}
        guard = create_guard(budget, 'cpu', started=10., clock=lambda: 610.,
                             rss_reader=lambda: 1, peak_reader=lambda: 1)
        with self.assertRaisesRegex(ResourceStop, 'Wall time cap'):
            guard.check()
        self.assertEqual(guard.calls, 0)

    def test_phase_journal_failure_prevents_graph_and_completion(self):
        opt, bank, budget, model, optimizer, sampler, unit, reference = synthetic()
        with tempfile.TemporaryDirectory() as directory:
            guard = create_guard(budget, opt.device)
            with PhaseJournal(Path(directory)/'phase_journal.jsonl', protocol_sha256='a'*64) as journal, \
                 patch.object(journal, 'record', side_effect=OSError('disk unavailable')):
                with self.assertRaisesRegex(OSError, 'disk unavailable'):
                    evaluate_probe(model, optimizer, sampler, opt, bank, unit, budget, guard, reference,
                                   journal=journal, expected_adam_step=1510)
            self.assertEqual(guard.calls, 0)
            self.assertFalse((Path(directory)/'result.json').exists())

    def test_bad_state_or_array_identity_saves_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            bad_report = {'state_unchanged': False, 'optimizer_updates': 0, 'training_authorized': False}
            with self.assertRaisesRegex(ValueError, 'Verified zero-update'):
                save_probe_arrays(directory, bad_report, np.zeros((1, 40, 192)), None, {})
            self.assertFalse(list(Path(directory).iterdir()))

    def test_default_validates_without_worker_or_subprocess(self):
        protocol = {'case': {}, 'budget': {}}
        with patch('assets.prepare_v5_rollout_cost_probe.validate_protocol', return_value=(protocol, {}, None, None)), \
             patch('assets.run_v5_rollout_cost_probe.worker', side_effect=AssertionError('Must not execute')), \
             patch('assets.run_v5_rollout_cost_probe.subprocess.Popen', side_effect=AssertionError('Must not spawn')):
            self.assertEqual(main(['--protocol', 'synthetic.json']), 0)

    def test_worker_initializes_cuda_before_peak_reset_and_checkpoint_loading(self):
        # Public CUDA APIs are mocked: this exercises the worker startup order
        # without initializing CUDA or reading any research model weights.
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
            events.append('load_checkpoint')
            raise StopIteration('Stop before loading weights')
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory); protocol = root/'protocol.json'; protocol.write_text('{}')
            envelope = {'case': {'case_id': 'synthetic/144123/self_history'},
                'budget': {'min_cuda_free_bytes': 34*1024**3, 'cuda_allocated_bytes': 32*1024**3}}
            stack.enter_context(patch('assets.prepare_v5_rollout_cost_probe.load_envelope', return_value=envelope))
            stack.enter_context(patch('assets.prepare_v5_rollout_cost_probe.validate_protocol',
                return_value=(envelope, {'checkpoint': {'path': 'not-read.tar'}}, root/'unused.npz', root/'unused.npy')))
            stack.enter_context(patch('torch.cuda.is_available', return_value=True))
            stack.enter_context(patch('torch.cuda.init', side_effect=initialize))
            stack.enter_context(patch('torch.cuda.set_device', side_effect=lambda device: events.append('set_device')))
            stack.enter_context(patch('torch.cuda.reset_peak_memory_stats', side_effect=reset))
            stack.enter_context(patch('torch.cuda.mem_get_info', side_effect=memory))
            stack.enter_context(patch('torch.cuda.set_per_process_memory_fraction'))
            stack.enter_context(patch('torch.set_num_threads'))
            stack.enter_context(patch('torch.use_deterministic_algorithms'))
            for obj, name in ((torch.backends.cudnn, 'benchmark'), (torch.backends.cudnn, 'deterministic'),
                              (torch.backends.cuda.matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32')):
                stack.callback(setattr, obj, name, getattr(obj, name))
            guard = stack.enter_context(patch('assets.run_v5_rollout_cost_probe.create_guard')).return_value
            guard.peak_rss = 0
            stack.enter_context(patch('torch.load', side_effect=load))
            # This negative control reproduces the failed v1 order; the worker
            # must avoid it by initializing before the exact same reset API.
            with self.assertRaisesRegex(RuntimeError, 'did you call init'):
                torch.cuda.reset_peak_memory_stats(torch.device('cuda:0'))
            with self.assertRaisesRegex(StopIteration, 'before loading weights'):
                worker(protocol, root, root, parent_started=0.)
            self.assertEqual(events, ['init', 'set_device', 'reset_peak', 'mem_get_info', 'load_checkpoint'])
            self.assertFalse((root/'result.json').exists())

    def test_parent_timeout_kills_only_own_child_and_is_never_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory)/'protocol.json'; protocol.write_text('{}')
            output = Path(directory)/'run'
            with patch('assets.prepare_v5_rollout_cost_probe.load_envelope', return_value={'budget': {'wall_time_seconds': 600}}), \
                 patch('assets.run_v5_rollout_cost_probe.subprocess.Popen') as popen, \
                 patch('assets.prepare_v5_rollout_cost_probe.validate_protocol', side_effect=AssertionError('Parent must remain lightweight')):
                child = popen.return_value
                child.wait.side_effect = [subprocess.TimeoutExpired('own-probe', 600), 0]
                self.assertEqual(main(['--protocol', str(protocol), '--execute', '--out', str(output)]), 2)
                child.kill.assert_called_once_with()
                self.assertEqual(child.wait.call_count, 2)
                report = json.loads((output/'watchdog_stop.json').read_text())
                self.assertEqual(report['status'], 'LOCAL_PROBE_WALL_CAP_STOPPED_INCOMPLETE')
                self.assertEqual(report['optimizer_updates'], 0)
                self.assertFalse((output/'parent_receipt.json').exists())

    def test_parent_zero_exit_without_result_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory)/'protocol.json'; protocol.write_text('{}')
            output = Path(directory)/'run'
            with patch('assets.prepare_v5_rollout_cost_probe.load_envelope', return_value={'budget': {'wall_time_seconds': 600}}), \
                 patch('assets.run_v5_rollout_cost_probe.subprocess.Popen') as popen:
                popen.return_value.wait.return_value = 0
                self.assertEqual(main(['--protocol', str(protocol), '--execute', '--out', str(output)]), 1)
                report = json.loads((output/'parent_receipt.json').read_text())
                self.assertEqual(report['status'], 'WORKER_STOPPED_INCOMPLETE')


if __name__ == '__main__':
    unittest.main()
