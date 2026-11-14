"""Synthetic end-to-end stage-0 CPU checks; no saved weights or GPU."""
import json
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets.run_v5_rollout_stage0 import cfm_diagnostic_losses, evaluate_case, save_case, main
from models.flow_matching import FlowMatching
from utils.rollout_stage0_runtime import ResourceGuard, execution_state_hash, nested_tensor_hash, isolated_model_state

ROOT = Path(__file__).resolve().parents[2]


class SyntheticField(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.encoder_aud = torch.nn.Parameter(torch.tensor(.015))
        self.encoder_exp = torch.nn.Parameter(torch.tensor(.08))
        self.encoder_ges = torch.nn.Parameter(torch.tensor(.12))
        self.history_gain = torch.nn.Parameter(torch.tensor(.17))
        self.bn = torch.nn.BatchNorm1d(192, affine=False)
        self.dropout = torch.nn.Dropout(.2)

    def forward(self, state, timesteps, audio_emb, y, **unused):
        state = self.dropout(self.bn(state.transpose(1, 2)).transpose(1, 2))
        history = torch.where(y['outpainting_mask'], y['gt'], 0).sum(1, keepdim=True) / 20
        gesture = self.encoder_ges * state[..., :141]
        face = self.encoder_exp * state[..., 141:]
        return torch.cat((gesture, face), -1) + self.history_gain * history + self.encoder_aud * audio_emb[..., :1]

    def generate_src_mask(self, length, lengths):
        return torch.arange(length, device=lengths.device)[None] < lengths[:, None]


def fixture():
    # Only configuration text is read; all tensors and network weights are synthetic.
    config = json.loads((ROOT / 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/local_config.json').read_text())
    opt = SimpleNamespace(**config)
    opt.device = torch.device('cpu'); opt.mean_pose_path = ''
    rng = np.random.default_rng(37)
    gt = rng.normal(0, .1, (2, 74, 192)).astype(np.float32)
    bank = {
        'target': np.stack([gt[:, index*10:index*10+34] for index in range(5)], axis=1),
        'gt_normalized': gt,
        'mel': rng.normal(size=(2, 5, 34, 128)).astype(np.float32),
        'hubert': np.zeros((2, 5, 34, 1024), np.float32),
        'speaker': np.ones((2, 5, 1), np.int32),
        'sem': np.full((2, 5, 34), .4, np.float32),
        'aa_mean': np.zeros(141, np.float32), 'aa_std': np.full(141, .1, np.float32),
        'face_mean': np.zeros(51, np.float32), 'face_std': np.full(51, .1, np.float32),
    }
    budget = dict(wall_time_seconds=120, host_rss_bytes=8*1024**3,
                  cuda_allocated_bytes=0, cpu_gradient_storage_bytes=10**6)
    return opt, bank, budget


def case(mode):
    return dict(case_id='synthetic/144123/'+mode, source_index=0, seed=144123, mode=mode,
                window_indices=[0, 1, 2, 3] if mode == 'cold_start' else [1, 2, 3, 4],
                warmup_window_indices=[] if mode == 'cold_start' else [0],
                score_relative_frames=[0, 60] if mode == 'cold_start' else [30, 70])


class ExecutorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_both_modes_actual_50_step_and_original_trainer_all_ten_gradients(self):
        for mode in ('cold_start', 'self_history'):
            with self.subTest(mode=mode):
                opt, bank, budget = fixture()
                model = SyntheticField(opt).eval()
                sampler = FlowMatching(opt)
                before = nested_tensor_hash(model.state_dict())
                execution = execution_state_hash(model, opt.device)
                report, generated = evaluate_case(model, sampler, opt, bank, case(mode), budget,
                                                  ResourceGuard(budget, opt.device), epoch=10)
                self.assertEqual(generated.shape, (1, 60 if mode == 'cold_start' else 40, 192))
                self.assertEqual(len(report['gradients']['components']), 10)
                self.assertEqual(len(report['gradients']['pairwise']), 45)
                self.assertTrue(all(value == 0 for value in report['parity_max_abs_by_window']))
                self.assertTrue(all(value > 0 for value in report['later_to_earlier_history_gradient_l1']))
                self.assertEqual(before, nested_tensor_hash(model.state_dict()))
                self.assertEqual(execution, execution_state_hash(model, opt.device))
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertEqual(report['quality_admission'], 'NOT_EVALUATED')
                json.dumps(report, allow_nan=False)

    def test_bound_semantics_change_only_original_auxiliary_reference(self):
        opt, bank, _ = fixture()
        model = SyntheticField(opt).eval()
        sampler = FlowMatching(opt)
        result = []
        for value in (0., 1.):
            bank['sem'].fill(value)
            with isolated_model_state(model, seed=51, training=True, device=opt.device):
                losses, log = cfm_diagnostic_losses(model, sampler, opt, bank, case('cold_start'), epoch=10, device=opt.device)
                result.append(({key: float(item) for key, item in losses.items()}, log))
        self.assertEqual(result[0][0]['cfm_main'], result[1][0]['cfm_main'])
        self.assertGreater(result[1][1]['loss_x0_rec'], result[0][1]['loss_x0_rec'])
        self.assertGreater(result[1][0]['original_total'], result[0][0]['original_total'])
        del bank['sem']
        with self.assertRaisesRegex(ValueError, 'requires bound window semantics'):
            cfm_diagnostic_losses(model, sampler, opt, bank, case('cold_start'), epoch=10, device=opt.device)

    def test_nested_case_paths_are_created_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            unit = case('cold_start')
            generated = np.zeros((1, 60, 192), np.float32)
            save_case(directory, unit, {'ok': True}, generated)
            self.assertTrue((Path(directory) / (unit['case_id'] + '.json')).is_file())
            np.testing.assert_array_equal(np.load(Path(directory) / (unit['case_id'] + '.npy')), generated)
            with self.assertRaises(FileExistsError):
                save_case(directory, unit, {'ok': False}, generated)
            with self.assertRaises(ValueError):
                save_case(directory, {'case_id': '../escape'}, {}, generated)

    def test_default_cli_is_validation_only(self):
        with patch('assets.prepare_v5_rollout_stage0.validate_protocol', return_value=({'cases': [{}]*8, 'budget': {}}, None)), \
             patch('assets.run_v5_rollout_stage0.worker', side_effect=AssertionError('No execution')), \
             patch('assets.run_v5_rollout_stage0.subprocess.Popen', side_effect=AssertionError('No subprocess')):
            self.assertEqual(main(['--protocol', 'synthetic.json']), 0)

    def test_parent_watchdog_stops_only_the_child_it_created(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch('assets.prepare_v5_rollout_stage0.validate_protocol', return_value=({'cases': [{}]*8, 'budget': {'wall_time_seconds': 3}}, None)), \
             patch('assets.run_v5_rollout_stage0.subprocess.Popen') as popen:
            child = popen.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired('own-stage0-worker', 3), 0]
            output = Path(directory) / 'run'
            self.assertEqual(main(['--protocol', 'synthetic.json', '--execute', '--out', str(output)]), 2)
            child.kill.assert_called_once_with()
            self.assertEqual(child.wait.call_count, 2)
            report = json.loads((output / 'watchdog_stop.json').read_text())
            self.assertEqual(report['status'], 'STAGE0_WALL_CAP_STOPPED_INCOMPLETE')
            self.assertFalse(report['training_authorized'])


if __name__ == '__main__':
    unittest.main()
