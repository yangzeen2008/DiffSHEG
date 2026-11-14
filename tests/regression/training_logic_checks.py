"""Rotation/prefix/checkpoint regressions; run with python -m tests.run_checks."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from datasets import rotation_converter as rot
from datasets.beat import BeatDataset
from models.transformer import UniDiffuser
from preprocess_beat import compute_stats, copy_stats_to_val_test
from utils.motion_metrics import rotation_pck_mse
from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.cache_versions import (
    AXIS_ANGLE_STATS_MANIFEST, MOTION_MANIFEST_NAME, TRAINING_LOGIC_VERSION,
)
from utils.rotation_contract import (
    validate_axis_angle_stats, validate_training_logic_checkpoint,
    write_axis_angle_stats_manifest,
)


class PrincipalRotationTests(unittest.TestCase):
    def test_candidate_switch_has_two_degree_not_358_degree_step(self):
        aa = torch.zeros(2, 3, dtype=torch.float64)
        aa[:, 0] = torch.deg2rad(torch.tensor([-89., -91.], dtype=torch.float64))
        reconstructed = rot.matrix_to_axis_angle(rot.axis_angle_to_matrix(aa))
        torch.testing.assert_close(reconstructed, aa)
        self.assertAlmostEqual(torch.rad2deg((reconstructed[1]-reconstructed[0]).norm()).item(), 2.)

    def test_negative_quaternion_is_equivalent_including_identity(self):
        q = torch.tensor([[1., 0., 0., 0.], [.5, -.866025403784, 0., 0.]], dtype=torch.float64)
        torch.testing.assert_close(rot.quaternion_to_axis_angle(q), rot.quaternion_to_axis_angle(-q))
        self.assertTrue(torch.isfinite(rot.quaternion_to_axis_angle(-q)).all())

    def test_log_norm_never_exceeds_pi_and_preserves_rotations(self):
        generator = torch.Generator().manual_seed(17)
        aa = torch.randn(2000, 3, generator=generator, dtype=torch.float64) * 4
        matrices = rot.axis_angle_to_matrix(aa)
        result = rot.matrix_to_axis_angle(matrices)
        self.assertLessEqual(result.norm(dim=-1).max().item(), np.pi + 1e-10)
        torch.testing.assert_close(rot.axis_angle_to_matrix(result), matrices)
        self.assertTrue((rot.matrix_to_quaternion(matrices)[:, 0] >= 0).all())

    def test_gradient_finite_near_identity_candidate_switch_and_pi(self):
        aa = torch.zeros(5, 3, dtype=torch.float64)
        aa[:, 0] = torch.deg2rad(torch.tensor([0., -89., -91., 179.99, -179.99]))
        aa.requires_grad_()
        result = rot.matrix_to_axis_angle(rot.axis_angle_to_matrix(aa))
        result.square().sum().backward()
        self.assertTrue(torch.isfinite(aa.grad).all())

    def test_pi_branch_remains_but_relative_step_is_short(self):
        aa = torch.zeros(2, 3, dtype=torch.float64)
        aa[:, 0] = torch.deg2rad(torch.tensor([179., 181.], dtype=torch.float64))
        matrices = rot.axis_angle_to_matrix(aa)
        relative = matrices[0].T @ matrices[1]
        self.assertAlmostEqual(torch.rad2deg(rot.matrix_to_axis_angle(relative).norm()).item(), 2.)
        # Canonicalization does not promise globally continuous AA coordinates.
        self.assertGreater((rot.matrix_to_axis_angle(matrices)[1] - rot.matrix_to_axis_angle(matrices)[0]).norm().item(), 6.)

    def test_geodesic_metric_reports_120_not_240_degrees(self):
        prediction = torch.zeros(1, 1, 3)
        prediction[..., 0] = 2 * torch.pi / 3
        _, mse, errors = rotation_pck_mse(
            prediction, torch.zeros_like(prediction), rot_6d=False,
            split_pos=3, mean_axis_angle=np.zeros(3), std_axis_angle=np.ones(3),
        )
        self.assertAlmostEqual(torch.rad2deg(errors).item(), 120., places=4)
        self.assertAlmostEqual(mse, (2*np.pi/3)**2, places=5)


class PrefixExpressionTests(unittest.TestCase):
    def make_model(self, condition_mode='x0'):
        model = UniDiffuser.__new__(UniDiffuser)
        nn.Module.__init__(model)
        model.opt = SimpleNamespace(
            expAddHubert=False, addHubert=False, addWav2Vec2=False, split_pos=3,
            fm_prefix_condition=True, fm_expression_condition=condition_mode,
            visualize_unify_x0_step=None,
            expression_only=False, expCondition_gesture_only=False, gesture_only=False,
        )
        model.latent_dim = 8
        model.time_embed = nn.Identity()
        model.generate_src_mask = lambda t, length: torch.ones(1, t)

        class Audio(nn.Module):
            def forward(self, x, *args):
                return torch.zeros(1, 4, 1)

        class Expression(nn.Module):
            def __init__(self):
                super().__init__()
                self.field = nn.Parameter(torch.zeros(1, 4, 2))

            def forward(self, x, *args, **kwargs):
                return self.field

        class Gesture(nn.Module):
            def forward(self, x, timesteps, audio, *args, **kwargs):
                self.condition = audio[..., -2:]
                return torch.zeros_like(x)

        model.encoder_aud = Audio()
        model.encoder_exp = Expression()
        model.encoder_ges = Gesture()
        return model

    def run_condition(self, model, mask):
        model(torch.ones(1, 4, 5), torch.tensor([500.]),
              audio_emb=torch.zeros(1, 4, 1), length=torch.tensor([4]),
              y={'gt': torch.full((1, 4, 5), 3.), 'outpainting_mask': mask})
        return model.encoder_ges.condition

    def test_known_expression_is_exact_and_independent_of_predicted_field(self):
        model = self.make_model()
        mask = torch.zeros(1, 4, 5, dtype=torch.bool)
        mask[:, :2] = True
        before = self.run_condition(model, mask).clone()
        with torch.no_grad():
            model.encoder_exp.field[:, :2] = 100.
        after = self.run_condition(model, mask)
        torch.testing.assert_close(after, before)
        torch.testing.assert_close(after[:, :2], torch.full((1, 2, 2), 3.))
        torch.testing.assert_close(after[:, 2:], torch.ones(1, 2, 2))
        self.assertFalse(after.requires_grad)

    def test_unconditional_future_uses_prediction_not_hidden_gt(self):
        model = self.make_model()
        mask = torch.zeros(1, 4, 5, dtype=torch.bool)
        with torch.no_grad():
            model.encoder_exp.field.fill_(4.)
        torch.testing.assert_close(self.run_condition(model, mask), -torch.ones(1, 4, 2))

    def test_legacy_velocity_mode_not_mixed_with_clean_expression(self):
        model = self.make_model('velocity')
        mask = torch.ones(1, 4, 5, dtype=torch.bool)
        torch.testing.assert_close(self.run_condition(model, mask), torch.zeros(1, 4, 2))


class RotationContractTests(unittest.TestCase):
    def write_stats(self, directory):
        np.save(Path(directory) / 'axis_angle_mean.npy', np.zeros(141))
        np.save(Path(directory) / 'axis_angle_std.npy', np.ones(141))
        write_axis_angle_stats_manifest(directory)

    def test_missing_old_stats_and_tampered_stats_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                validate_axis_angle_stats(directory)
            self.write_stats(directory)
            self.assertEqual(len(validate_axis_angle_stats(directory)), 64)
            np.save(Path(directory) / 'axis_angle_mean.npy', np.ones(141))
            with self.assertRaises(RuntimeError):
                validate_axis_angle_stats(directory)

    def test_preprocessor_computes_correct_stats_before_signing_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bvh_rot').mkdir()
            (root / 'facial52').mkdir()
            (root / 'bvh_rot' / 'sample.bvh').write_text('-89 0 0\n-91 0 0\n')
            (root / 'facial52' / 'sample.json').write_text(json.dumps({
                'frames': [{'weights': [0., 0.]}, {'weights': [1., 1.]}],
            }))
            compute_stats(directory, directory)
            self.assertEqual(len(validate_axis_angle_stats(directory)), 64)
            self.assertAlmostEqual(np.load(root / 'axis_angle_mean.npy')[0], -np.pi/2, places=6)

    def test_stats_copy_updates_existing_split_and_contract_together(self):
        with tempfile.TemporaryDirectory() as directory:
            train, val, test = [Path(directory) / split for split in ('train', 'val', 'test')]
            for split in (train, val, test):
                split.mkdir()
                self.write_stats(split)
            np.save(train / 'axis_angle_mean.npy', np.ones(141))
            write_axis_angle_stats_manifest(train)
            copy_stats_to_val_test(str(train), str(val), str(test))
            self.assertEqual(validate_axis_angle_stats(train), validate_axis_angle_stats(val))
            self.assertEqual(validate_axis_angle_stats(train), validate_axis_angle_stats(test))

    def test_legacy_training_cannot_adopt_or_bypass_rotation_contract(self):
        dataset = BeatDataset.__new__(BeatDataset)
        dataset.n_samples = 1
        dataset.axis_angle_stats_id = 'new-stats'
        dataset.temporal_manifest = {}
        dataset.temporal_alignment_valid = True
        dataset._motion_manifest_payload = lambda count: {'cache_version': 4}
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / MOTION_MANIFEST_NAME).write_text(json.dumps({'cache_version': 3}))
            for adopt in (False, True):
                dataset.opt = SimpleNamespace(mode='train', allow_legacy_motion_cache=True, adopt_motion_cache=adopt)
                with self.assertRaisesRegex(RuntimeError, 'Rotation cache'):
                    dataset._validate_motion_manifest(directory)

    def test_training_checkpoint_contract_is_required(self):
        for config in (None, {}, {'training_logic_version': 1}):
            with self.assertRaises(RuntimeError):
                validate_training_logic_checkpoint(config)
        validate_training_logic_checkpoint({'training_logic_version': TRAINING_LOGIC_VERSION})

    def test_trainer_rejects_legacy_before_loading_weights(self):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt = SimpleNamespace(mode='train', allow_legacy_checkpoint=True)
        trainer.device = torch.device('cpu')
        with patch('torch.load', return_value={'config': {}}):
            with self.assertRaisesRegex(RuntimeError, 'predates'):
                trainer.load('unused.tar')


class CheckpointConsistencyTests(unittest.TestCase):
    def make_trainer(self, directory):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt = SimpleNamespace(
            model_dir=directory, latest_every_e=1, num_epochs=5, save_every_e=1,
            mode='train', resume=True, flow_matching=False, PE='learnable', is_train=True,
        )
        trainer.device = torch.device('cpu')
        trainer.encoder = nn.Linear(2, 2)
        trainer.opt_encoder = torch.optim.Adam(trainer.encoder.parameters())
        return trainer

    def test_resume_scores_prevent_worse_model_overwriting_best(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.make_trainer(directory)
            best = trainer._save_epoch_checkpoints(0, 10, (None, .2, .9), (99999, 99999, 0))
            self.assertEqual(best, (99999, .2, .9))
            snapshots = {}
            for name in ('latest.tar', 'mse_best.tar', 'pck_best.tar', 'ckpt_e000.tar'):
                path = Path(directory) / name
                checkpoint = torch.load(path, map_location='cpu')
                self.assertEqual((checkpoint['best_mse'], checkpoint['best_pck']), (.2, .9))
                self.assertEqual(checkpoint['config']['training_logic_version'], TRAINING_LOGIC_VERSION)
                snapshots[name] = path.read_bytes()
            epoch, iteration, *restored = trainer.load(Path(directory) / 'latest.tar')
            self.assertEqual((epoch, iteration), (0, 10))
            trainer._save_epoch_checkpoints(1, 20, (None, .3, .8), restored)
            for name in ('mse_best.tar', 'pck_best.tar'):
                self.assertEqual((Path(directory) / name).read_bytes(), snapshots[name])

    def test_no_validation_keeps_best_and_nonzero_rank_never_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.make_trainer(directory)
            best = (99999, .2, .9)
            self.assertEqual(trainer._save_epoch_checkpoints(0, 10, None, best, rank=1), best)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertEqual(trainer._save_epoch_checkpoints(0, 10, None, best), best)
            self.assertFalse((Path(directory) / 'mse_best.tar').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
