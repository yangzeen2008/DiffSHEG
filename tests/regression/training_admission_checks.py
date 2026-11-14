"""Long-training admission guards; run with python -m tests.run_checks."""

import random
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.training_safety import weighted_prediction_mse, isolated_validation_rng
from utils.rotation_contract import write_axis_angle_stats_manifest
from datasets.beat import BeatDataset
from utils.cache_versions import MOTION_MANIFEST_NAME


class TrainingSafetyTests(unittest.TestCase):
    def trainer(self):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.encoder = nn.Linear(1, 1, bias=False)
        nn.init.ones_(trainer.encoder.weight)
        trainer.opt_encoder = torch.optim.SGD(trainer.encoder.parameters(), lr=.1)
        def backward():
            trainer.final_loss = trainer.encoder.weight.square().mean()
            return {'final_loss': trainer.final_loss.item()}
        trainer.backward_G = backward
        return trainer

    def test_nonfinite_loss_cannot_change_parameters(self):
        trainer = self.trainer()
        trainer.final_loss = trainer.encoder.weight.sum() * float('nan')
        trainer.backward_G = lambda: {}
        with self.assertRaises(FloatingPointError):
            trainer.update()
        torch.testing.assert_close(trainer.encoder.weight, torch.ones_like(trainer.encoder.weight))
        self.assertFalse(trainer.opt_encoder.state)

    def test_finite_loss_with_nonfinite_gradient_cannot_step(self):
        class BadGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.sum()
            @staticmethod
            def backward(ctx, gradient):
                return torch.full((1,1), float('nan'))
        trainer = self.trainer()
        trainer.final_loss = BadGradient.apply(trainer.encoder.weight)
        trainer.backward_G = lambda: {}
        with self.assertRaises(RuntimeError):
            trainer.update()
        torch.testing.assert_close(trainer.encoder.weight, torch.ones_like(trainer.encoder.weight))

    def test_accumulation_and_single_batch_update_agree(self):
        trainer, direct = self.trainer(), self.trainer()
        trainer.update(loss_divisor=2, step_optimizer=False)
        trainer.update(loss_divisor=2, step_optimizer=True)
        direct.update()
        torch.testing.assert_close(trainer.encoder.weight, direct.encoder.weight)
        self.assertLess(trainer.encoder.weight.item(), 1.)
        for divisor in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                trainer.update(loss_divisor=divisor)

    def test_invalid_validation_never_writes_any_checkpoint(self):
        trainer = self.trainer()
        trainer.save = lambda *args: self.fail('Checkpoint must not be written')
        for metrics in ((None, float('nan'), .8), (None, .1, float('inf')),
                        (None, -.1, .8), (None, .1, 2.), (None, None, .8)):
            with self.assertRaises((ValueError, FloatingPointError)):
                trainer._save_epoch_checkpoints(0, 1, metrics, (99999,99999,0))

    def test_expression_weight_is_continuous_and_gesture_scale_is_fixed(self):
        target = torch.zeros(2,4,192)
        prediction = torch.ones_like(target)
        default = weighted_prediction_mse(prediction,target,141,1.)
        torch.testing.assert_close(default, (prediction-target).square().mean(-1))
        close = weighted_prediction_mse(prediction,target,141,1.+1e-6)
        self.assertLess((close-default).abs().max().item(),1e-6)
        prediction[...,141:] = 0
        torch.testing.assert_close(weighted_prediction_mse(prediction,target,141,.5),
                                   weighted_prediction_mse(prediction,target,141,2.))
        for weight in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                weighted_prediction_mse(prediction,target,141,weight)

    def test_validation_rng_is_repeatable_and_restores_training_streams(self):
        def draw():
            return random.random(), float(np.random.rand()), float(torch.rand(()))
        def seed():
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
        seed(); expected = draw(); seed()
        with isolated_validation_rng(17, 'cpu'):
            first = draw()
        self.assertEqual(draw(), expected)
        with isolated_validation_rng(17, 'cpu'):
            self.assertEqual(draw(), first)
        seed()
        with self.assertRaises(ValueError):
            with isolated_validation_rng(18, 'cpu'):
                draw()
                raise ValueError('interrupted validation')
        self.assertEqual(draw(), expected)

    def test_invalid_statistics_cannot_get_a_valid_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            for bad in (np.array([0.,float('nan'),0.]), np.zeros(4)):
                np.save(Path(directory)/'axis_angle_mean.npy',bad)
                np.save(Path(directory)/'axis_angle_std.npy',np.ones(3))
                with self.assertRaises(ValueError):
                    write_axis_angle_stats_manifest(directory)

    def test_inference_rejects_wrong_prefix_before_loading_weights(self):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.device = torch.device('cpu')
        trainer.opt = SimpleNamespace(mode='test_custom_audio', flow_matching=False, fm_prefix_frames=20)
        with patch('torch.load',return_value={'config': {'fm_prefix_frames':24}}):
            with self.assertRaisesRegex(RuntimeError,'fm_prefix_frames'):
                trainer.load('unused')

    def test_adoption_cannot_relabel_a_different_timeline_as_current(self):
        dataset = BeatDataset.__new__(BeatDataset)
        dataset.n_samples = 1
        dataset.axis_angle_stats_id = 'new-valid-stats'
        dataset.temporal_manifest = {'manifest_id': 'current-timeline'}
        dataset.temporal_alignment_valid = True
        dataset.loader_type, dataset.pose_length, dataset.ori_stride = 'train', 34, 10
        dataset.pose_rep = 'bvh_rot'
        dataset.opt = SimpleNamespace(mode='train', adopt_motion_cache=True, allow_legacy_motion_cache=False)
        payload = dataset._motion_manifest_payload(1)
        payload.update(cache_id='existing', temporal_manifest_id='different-timeline')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/MOTION_MANIFEST_NAME
            before = json.dumps(payload)
            path.write_text(before)
            with self.assertRaisesRegex(RuntimeError,'cannot be repaired by adoption'):
                dataset._validate_motion_manifest(directory)
            self.assertEqual(path.read_text(),before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
