"""Motion repair regression checks; run with python -m tests.run_checks."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import datasets.rotation_converter as rot_cvt
from datasets import data_tools
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
from assets.analyze_full_validation_transitions import summarize_expressions
from models.flow_matching import FlowMatching
from models.transformer import UniDiffuser
from options.train_options import TrainCompOptions
from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from smooth_adaptive import smooth_euler_rotation
from utils.motion_metrics import (
    linear_pck_mse, require_valid_rotation_6d, rotation_pck_mse, select_axis_angle_stats,
)
from utils.window_stitching import (
    audio_windows_are_consecutive,
    make_prefix_inpaint,
    resolve_overlap_len,
)
from utils.rotation_repair import repair_axis_angle_motion
from utils.temporal_training import (
    gesture_joint_names,
    temporal_frame_weights,
    temporal_joint_weights,
    topk_temporal_tail_loss,
    weighted_vector_mse,
)
from utils.prefix_conditioning import (
    anchor_known_prefix,
    known_frame_mask,
    make_training_prefix_condition,
    prediction_frame_mask,
    validate_prefix_configuration,
)
from utils.test_selection import IndexedDatasetView, parse_test_window_ranges, safe_result_tag


class FlowTransitionTests(unittest.TestCase):
    def test_release_blend_matches_known_velocity(self):
        flow = FlowMatching(SimpleNamespace(
            fm_sample_steps=1,
            fm_solver='euler',
            fm_transition_blend=3,
        ))
        gt = torch.zeros(1, 8, 2)
        gt[:, 0] = 0.0
        gt[:, 1] = 1.0
        gt[:, 2] = 2.0
        sample = torch.full_like(gt, 100.0)
        sample[:, :3] = gt[:, :3]
        mask = torch.zeros_like(gt, dtype=torch.bool)
        mask[:, :3] = True

        blended = flow._blend_inpaint_release(sample, gt, mask)

        torch.testing.assert_close(blended[:, :3], gt[:, :3])
        torch.testing.assert_close(blended[:, 3], torch.full((1, 2), 3.0))
        torch.testing.assert_close(blended[:, 5], sample[:, 5])
        self.assertTrue((blended[:, 3:6] >= 3.0).all())
        self.assertTrue((blended[:, 3:6] <= 100.0).all())

    def test_release_blend_preserves_linear_continuation(self):
        flow = FlowMatching(SimpleNamespace(
            fm_sample_steps=1,
            fm_solver='euler',
            fm_transition_blend=4,
        ))
        gt = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1)
        sample = gt.clone()
        mask = torch.zeros_like(gt, dtype=torch.bool)
        mask[:, :3] = True

        blended = flow._blend_inpaint_release(sample, gt, mask)

        torch.testing.assert_close(blended, sample)

    def test_axis_angle_release_uses_short_so3_path_across_pi(self):
        flow = FlowMatching(SimpleNamespace(
            fm_sample_steps=1,
            fm_solver='euler',
            fm_transition_blend=7,
        ))
        flow.set_axis_angle_stats(
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            gesture_dim=3,
        )

        sample = torch.zeros(1, 12, 4)
        gt = torch.zeros_like(sample)
        known_degrees = (169.0, 174.0, 179.0)
        for frame, angle in enumerate(known_degrees):
            value = np.deg2rad(angle)
            sample[0, frame, 0] = value
            gt[0, frame, 0] = value
            sample[0, frame, 3] = float(frame)
            gt[0, frame, 3] = float(frame)

        # The physical target is only ten degrees beyond the extrapolated
        # first frame, but its principal axis-angle vector has the opposite
        # sign. Euclidean Hermite interpolation would rotate almost 360 deg.
        sample[0, 3:10, 0] = torch.linspace(
            np.deg2rad(-176.0), np.deg2rad(-171.0), 7
        )
        sample[0, 10:, 0] = torch.tensor([
            np.deg2rad(-166.0), np.deg2rad(-161.0)
        ])
        sample[0, 3:, 3] = 100.0
        mask = torch.zeros_like(sample, dtype=torch.bool)
        mask[:, :3] = True

        blended = flow._blend_inpaint_release(sample, gt, mask)

        torch.testing.assert_close(blended[:, :3], gt[:, :3])
        rotations = rot_cvt.axis_angle_to_matrix(blended[0, 3:10, :3])
        relative = rotations[:-1].transpose(-1, -2) @ rotations[1:]
        steps = torch.linalg.vector_norm(
            rot_cvt.matrix_to_axis_angle(relative), dim=-1
        )
        endpoint = torch.linalg.vector_norm(
            rot_cvt.matrix_to_axis_angle(
                rotations[0].transpose(-1, -2) @ rotations[-1]
            )
        )
        self.assertLessEqual(steps.sum().item(), endpoint.item() + 1e-5)
        self.assertLess(np.rad2deg(steps.max().item()), 5.0)
        self.assertTrue((blended[0, 3:10, 3] >= 3.0).all())
        self.assertTrue((blended[0, 3:10, 3] <= 100.0).all())

    def test_full_free_release_covers_every_unconstrained_frame(self):
        flow = FlowMatching(SimpleNamespace(
            fm_sample_steps=1,
            fm_solver='euler',
            fm_transition_blend=3,
            fm_release_mode='full_free',
        ))
        gt = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1)
        sample = torch.full_like(gt, 100.0)
        sample[:, :3] = gt[:, :3]
        mask = torch.zeros_like(gt, dtype=torch.bool)
        mask[:, :3] = True

        blended = flow._blend_inpaint_release(sample, gt, mask)

        torch.testing.assert_close(blended[:, :3], gt[:, :3])
        self.assertEqual(flow.release_mode, 'full_free')
        self.assertAlmostEqual(blended[0, -1, 0].item(), 100.0, places=5)
        self.assertTrue((blended[0, 3:, 0] >= 3.0).all())
        self.assertTrue((blended[0, 3:, 0] <= 100.0).all())

    def test_explicit_prefix_condition_reaches_the_vector_field(self):
        flow = FlowMatching(SimpleNamespace(
            fm_sample_steps=1,
            fm_solver='euler',
            fm_transition_blend=0,
            fm_prefix_condition=True,
        ))

        class CaptureModel:
            def __init__(self):
                self.context = None

            def __call__(self, x, timesteps, **kwargs):
                self.context = kwargs.get('y')
                return torch.zeros_like(x)

        model = CaptureModel()
        gt = torch.zeros(1, 4, 2)
        mask = torch.zeros_like(gt, dtype=torch.bool)
        mask[:, :2] = True
        flow.sample_with_inpaint(
            model,
            gt.shape,
            model_kwargs={},
            inpaint_dict={'gt': gt, 'outpainting_mask': mask},
            progress=False,
            device='cpu',
        )
        self.assertIs(model.context['gt'], gt)
        self.assertIs(model.context['outpainting_mask'], mask)


class PrefixConditioningArchitectureTests(unittest.TestCase):
    @staticmethod
    def _small_opt():
        parser = TrainCompOptions()
        parser.initialize()
        opt = parser.parser.parse_args([
            '--dataset_name', 'beat',
            '--n_poses', '34',
            '--unidiffuser', 'True',
            '--addHubert', 'False',
            '--encode_hubert', 'False',
            '--flow_matching',
            '--fm_prefix_condition',
            '--fm_prefix_loss_free_only',
            '--num_layers', '1',
            '--latent_dim', '32',
            '--no_fgd',
        ])
        opt.dim_pose = 141
        opt.expression_dim = 51
        opt.split_pos = 141
        opt.net_dim_pose = 192
        opt.style_dim = 30
        opt.word_f = 128
        opt.emotion_f = 8
        opt.device = torch.device('cpu')
        opt.is_train = True
        opt.sem_rep = None
        # Historical fixtures exercise the pre-v5 objective. v5 has dedicated tests.
        opt.fm_joint_expression_temporal = False
        opt.beat_cache_name = 'beat_4english_15_141_sync_v2'
        return opt

    def test_unidiffuser_splits_and_embeds_clean_prefix_context(self):
        opt = self._small_opt()

        model = UniDiffuser(
            opt=opt,
            input_feats=192,
            audio_dim=128,
            aud_latent_dim=16,
            style_dim=30,
            num_frames=34,
            num_layers=1,
            latent_dim=32,
            pe_type=opt.PE,
        )
        x = torch.randn(1, 34, 192)
        prefix_mask = torch.zeros_like(x, dtype=torch.bool)
        prefix_mask[:, :24] = True
        output = model(
            x,
            timesteps=torch.tensor([500.0]),
            audio_emb=torch.randn(1, 34, 128),
            length=torch.tensor([34]),
            person_id=torch.zeros(1, 30),
            y={'gt': x, 'outpainting_mask': prefix_mask},
            pe_type=opt.PE,
        )
        self.assertEqual(output.shape, x.shape)

    def test_empty_inpaint_runs_real_trainer_forward_and_backward(self):
        opt = self._small_opt()
        opt.fm_prefix_unconditional_prob = 0.0
        opt.fm_prefix_context_noise_std = 0.0
        model = UniDiffuser(
            opt=opt,
            input_feats=192,
            audio_dim=128,
            aud_latent_dim=16,
            style_dim=30,
            num_frames=34,
            num_layers=1,
            latent_dim=32,
            pe_type=opt.PE,
        )
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt = opt
        trainer.device = torch.device('cpu')
        trainer.encoder = model
        trainer.diffusion = FlowMatching(opt)
        trainer.sampler = None
        trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
        trainer.epoch = 0
        trainer.in_sem = None
        trainer.axis_angle_mean = torch.zeros(141)
        trainer.axis_angle_std = torch.ones(141)

        trainer.forward(
            [
                torch.randn(2, 34, 128),
                torch.randn(2, 34, 192) * 0.1,
                torch.zeros(2, 30),
            ],
            inpaint_dict={},
        )
        logs = trainer.backward_G()
        trainer.final_loss.backward()

        known = known_frame_mask(trainer.fm_prefix_condition)
        self.assertTrue(known[:, :24].all())
        self.assertFalse(known[:, 24:].any())
        self.assertTrue(np.isfinite(logs['final_loss']))
        self.assertTrue(any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ))

    def test_no_prefix_samples_keep_full_supervision(self):
        motion = torch.zeros(2, 6, 3)
        condition = make_training_prefix_condition(
            motion,
            prefix_frames=4,
            unconditional_probability=1.0,
        )
        mask = prediction_frame_mask(
            torch.ones(2, 6), condition, free_only=True
        )
        self.assertFalse(known_frame_mask(condition).any())
        torch.testing.assert_close(mask, torch.ones_like(mask))

    def test_mixed_prefix_loss_weights_samples_not_frame_counts(self):
        values = torch.tensor([
            [0.0, 0.0, 1.0, 1.0],
            [3.0, 3.0, 3.0, 3.0],
        ])
        weights = torch.tensor([
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ])
        loss = DDPMTrainer_beat._masked_batch_mean(values, weights)
        self.assertEqual(loss.item(), 2.0)

    def test_future_derivative_mask_excludes_padded_endpoint(self):
        from utils.prefix_conditioning import future_derivative_mask

        valid = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
        mask = future_derivative_mask(valid, None, order=2)
        torch.testing.assert_close(mask, torch.tensor([[1.0, 0.0, 0.0]]))

    def test_temporal_anchor_blocks_known_prefix_gradients(self):
        prediction = torch.randn(1, 5, 2, requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.zeros_like(prediction, dtype=torch.bool)
        mask[:, :3] = True
        anchored = anchor_known_prefix(
            prediction,
            target,
            {'gt': target, 'outpainting_mask': mask},
        )
        anchored.sum().backward()
        torch.testing.assert_close(
            prediction.grad[:, :3], torch.zeros_like(prediction.grad[:, :3])
        )
        torch.testing.assert_close(
            prediction.grad[:, 3:], torch.ones_like(prediction.grad[:, 3:])
        )

    def test_prefix_configuration_matches_sequential_boundary(self):
        validate_prefix_configuration(
            enabled=True,
            n_poses=34,
            stride=10,
            prefix_frames=24,
            free_only=True,
            unconditional_probability=0.2,
            context_noise_std=0.02,
            eval_unconditional_samples=64,
            training=True,
            no_fgd=True,
        )

    def test_prefix_configuration_accepts_uncommitted_lookahead(self):
        validate_prefix_configuration(
            enabled=True,
            n_poses=34,
            stride=10,
            prefix_frames=20,
            free_only=True,
            unconditional_probability=0.2,
            context_noise_std=0.02,
            eval_unconditional_samples=64,
            training=True,
            no_fgd=True,
            lookahead_frames=4,
        )

    def test_lookahead_requires_explicit_prefix_conditioning(self):
        with self.assertRaisesRegex(ValueError, "requires --fm_prefix_condition"):
            validate_prefix_configuration(
                enabled=False,
                n_poses=34,
                stride=10,
                prefix_frames=24,
                free_only=False,
                unconditional_probability=0.0,
                context_noise_std=0.0,
                eval_unconditional_samples=0,
                training=False,
                no_fgd=True,
                lookahead_frames=4,
            )

    def test_prefix_configuration_rejects_silent_contract_drift(self):
        with self.assertRaisesRegex(ValueError, "n_poses - stride"):
            validate_prefix_configuration(
                enabled=True,
                n_poses=34,
                stride=10,
                prefix_frames=23,
                free_only=True,
                unconditional_probability=0.2,
                context_noise_std=0.02,
                eval_unconditional_samples=64,
                training=True,
                no_fgd=True,
            )


class WindowStitchingTests(unittest.TestCase):
    def test_auto_overlap_matches_training_stride(self):
        self.assertEqual(
            resolve_overlap_len(34, 10, 0, auto_overlap=True, sequential=True),
            24,
        )
        self.assertEqual(
            resolve_overlap_len(34, 10, 0, auto_overlap=True, sequential=False),
            0,
        )
        self.assertEqual(
            resolve_overlap_len(
                34,
                10,
                0,
                auto_overlap=True,
                sequential=True,
                lookahead_frames=4,
            ),
            20,
        )

    def test_consecutive_audio_windows_are_detected(self):
        source = torch.arange(50000, dtype=torch.float32)
        previous = source[:36266]
        current = source[10666:10666 + 36266]
        unrelated = -current
        self.assertTrue(audio_windows_are_consecutive(
            previous,
            current,
            pose_stride=10,
            pose_fps=15,
            audio_fps=16000,
        ))
        self.assertFalse(audio_windows_are_consecutive(
            previous,
            unrelated,
            pose_stride=10,
            pose_fps=15,
            audio_fps=16000,
        ))

    def test_prefix_inpaint_reuses_previous_tail_exactly(self):
        template = torch.zeros(1, 34, 3)
        previous = torch.arange(34 * 3, dtype=torch.float32).reshape(1, 34, 3)
        request = make_prefix_inpaint(template, previous, 24)
        torch.testing.assert_close(request['gt'][:, :24], previous[:, -24:])
        self.assertTrue(request['outpainting_mask'][:, :24].all())
        self.assertFalse(request['outpainting_mask'][:, 24:].any())

    def test_prefix_inpaint_excludes_uncommitted_lookahead(self):
        template = torch.zeros(1, 34, 1)
        previous = torch.arange(34, dtype=torch.float32).reshape(1, 34, 1)
        request = make_prefix_inpaint(
            template, previous, 20, lookahead_frames=4
        )
        torch.testing.assert_close(
            request['gt'][:, :20], previous[:, 10:30]
        )
        self.assertTrue(request['outpainting_mask'][:, :20].all())
        self.assertFalse(request['outpainting_mask'][:, 20:].any())

    def test_bounded_test_ranges_preserve_segment_order(self):
        indices = parse_test_window_ranges("12:3,2:2")
        self.assertEqual(indices, [12, 13, 14, 2, 3])
        view = IndexedDatasetView(list(range(20)), indices)
        self.assertEqual([view[i] for i in range(len(view))], indices)

    def test_test_range_validation_and_safe_tag(self):
        with self.assertRaises(ValueError):
            parse_test_window_ranges("5:0")
        with self.assertRaises(ValueError):
            parse_test_window_ranges("5:2,6:2")
        self.assertEqual(safe_result_tag(" long 3 / diverse "), "long_3_diverse")


class RotationSmoothingTests(unittest.TestCase):
    def test_quaternion_smoothing_does_not_average_wrap_to_zero(self):
        values = np.array([
            [170.0, 0.0, 0.0],
            [175.0, 0.0, 0.0],
            [179.0, 0.0, 0.0],
            [-179.0, 0.0, 0.0],
            [-175.0, 0.0, 0.0],
        ])
        smoothed = smooth_euler_rotation(values, 'XYZ', sigma=1.0)
        self.assertGreater(abs(smoothed[2, 0]), 150.0)
        self.assertLess(np.abs(np.diff(smoothed[:, 0])).max(), 20.0)


class RotationSafetyRepairTests(unittest.TestCase):
    def test_speed_limit_preserves_prefix_and_caps_free_rotation(self):
        motion = torch.zeros(1, 6, 3)
        motion[0, 3:, 0] = np.deg2rad(100.0)
        repaired = repair_axis_angle_motion(
            motion,
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            gesture_dim=3,
            max_speed_degrees=25.0,
            joint_indices=(0,),
            start_frames=(3,),
        )
        torch.testing.assert_close(repaired[:, :3], motion[:, :3])
        rotations = rot_cvt.axis_angle_to_matrix(repaired[0].reshape(-1, 1, 3))[:, 0]
        relative = rotations[:-1].transpose(-1, -2) @ rotations[1:]
        speed = torch.rad2deg(torch.linalg.vector_norm(
            rot_cvt.matrix_to_axis_angle(relative), dim=-1
        ))
        self.assertLessEqual(speed.max().item(), 25.0001)

    def test_local_so3_smoothing_reduces_alternating_jitter(self):
        motion = torch.zeros(1, 7, 3)
        motion[0, :, 0] = torch.deg2rad(torch.tensor([0., 8., -8., 8., -8., 8., 0.]))
        repaired = repair_axis_angle_motion(
            motion,
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            gesture_dim=3,
            smoothing_strength=0.35,
            joint_indices=(0,),
        )
        raw_acceleration = torch.diff(torch.diff(motion[0, :, 0]))
        repaired_acceleration = torch.diff(torch.diff(repaired[0, :, 0]))
        self.assertLess(
            torch.linalg.vector_norm(repaired_acceleration).item(),
            torch.linalg.vector_norm(raw_acceleration).item(),
        )


class TemporalTrainingTests(unittest.TestCase):
    def test_canonical_layout_matches_original_diffsheg_mapping(self):
        original = data_tools.joints_list['beat_joints']
        target = data_tools.joints_list['spine_neck_141']
        channels = []
        for name, width in target.items():
            channels.extend(range(original[name][1] - width, original[name][1]))
        self.assertEqual(tuple(channels), CANONICAL_SPINE_NECK_141_CHANNELS)

    def test_sync_layout_weights_forearms_without_hardcoded_channels(self):
        names = gesture_joint_names('beat_4english_15_141_sync_v1', 47)
        weights = temporal_joint_weights(
            'beat_4english_15_141_sync_v1',
            47,
            arm_weight=4.0,
            forearm_weight=6.0,
            device='cpu',
            dtype=torch.float32,
        )
        self.assertEqual(weights[names.index('RArm')].item(), 4.0)
        self.assertEqual(weights[names.index('LArm1')].item(), 6.0)
        self.assertEqual(weights[names.index('Spine')].item(), 1.0)

    def test_boundary_and_free_tail_receive_extra_weight(self):
        weights = temporal_frame_weights(
            33,
            free_tail_frames=10,
            free_tail_weight=2.0,
            boundary_prefix_frames=24,
            boundary_radius=1,
            boundary_weight=4.0,
            device='cpu',
            dtype=torch.float32,
        )
        self.assertEqual(weights[0].item(), 1.0)
        self.assertEqual(weights[22].item(), 4.0)
        self.assertEqual(weights[23].item(), 8.0)
        self.assertEqual(weights[-1].item(), 2.0)

    def test_higher_derivatives_share_the_same_motion_boundary(self):
        acceleration_weights = temporal_frame_weights(
            32,
            free_tail_frames=10,
            free_tail_weight=2.0,
            boundary_prefix_frames=24,
            boundary_radius=0,
            boundary_weight=4.0,
            derivative_order=2,
            device='cpu',
            dtype=torch.float32,
        )
        jerk_weights = temporal_frame_weights(
            31,
            free_tail_frames=10,
            free_tail_weight=2.0,
            boundary_prefix_frames=24,
            boundary_radius=0,
            boundary_weight=4.0,
            derivative_order=3,
            device='cpu',
            dtype=torch.float32,
        )
        self.assertEqual(acceleration_weights[22].item(), 8.0)
        self.assertEqual(jerk_weights[21].item(), 8.0)

    def test_tail_loss_exposes_sparse_forearm_error(self):
        target = torch.zeros(1, 10, 2, 3)
        prediction = target.clone()
        prediction[0, -1, 1, 0] = 10.0
        mean_loss = weighted_vector_mse(
            prediction, target, torch.ones(2)
        ).mean()
        tail_loss = topk_temporal_tail_loss(
            prediction, target, (1,), fraction=0.1
        )
        self.assertGreater(tail_loss.item(), mean_loss.item() * 5.0)

    def test_tail_loss_ignores_padded_frames(self):
        target = torch.zeros(1, 4, 1, 3)
        prediction = target.clone()
        prediction[0, -1, 0, 0] = 100.0
        loss = topk_temporal_tail_loss(
            prediction,
            target,
            (0,),
            fraction=0.5,
            frame_mask=torch.tensor([[True, True, True, False]]),
        )
        self.assertEqual(loss.item(), 0.0)


class MotionMetricTests(unittest.TestCase):
    def test_strict_6d_accepts_valid_rotations_and_ignores_face_channels(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                angles = torch.linspace(0, torch.pi - 1e-6, 34, dtype=dtype)
                directions = torch.nn.functional.normalize(
                    torch.randn(1, 34, 47, 3, dtype=dtype, generator=torch.Generator().manual_seed(144123)),
                    dim=-1,
                )
                gesture = rot_cvt.axis_angle_to_rotation_6d(angles[:, None, None] * directions)
                face = torch.full((1, 34, 51), float('nan'), dtype=dtype)
                motion = torch.cat((gesture.reshape(1, 34, 282), face), dim=-1)
                require_valid_rotation_6d(motion, split_pos=282, label='prediction')

    def test_strict_6d_rejects_invalid_joint_frames_with_indices(self):
        identity = torch.tensor([1., 0., 0., 0., 1., 0.])
        cases = ([0., 0., 0., 0., 0., 0.], [1., 0., 0., 2., 0., 0.], [1., 0., 0., -2., 0., 0.],
                 [1., 0., 0., 1., 1e-16, 0.], [1., 0., 0., float('nan'), 1., 0.],
                 [1., 0., 0., float('inf'), 1., 0.], [1e30, 0., 0., 0., 1e30, 0.])
        for case in cases:
            with self.subTest(case=case):
                motion = identity.repeat(2, 3, 2, 1)
                motion[0, 1, 1] = torch.tensor(case)
                motion[1, 2, 0] = torch.tensor(case)
                with self.assertRaisesRegex(ValueError, r'target: .*2/12 .*batch=0, frame=1, joint=1'):
                    require_valid_rotation_6d(motion.reshape(2, 3, 12), split_pos=12, label='target')

    def test_strict_6d_rejects_incomplete_joint_layout(self):
        for split in (0, 5, 12):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, 'complete 6D joints'):
                require_valid_rotation_6d(torch.ones(1, 2, 6), split_pos=split, label='prediction')

    def test_facial_coefficients_are_excluded(self):
        mean = np.zeros(6, dtype=np.float32)
        std = np.ones(6, dtype=np.float32)
        target = torch.zeros(2, 4, 9)
        prediction = target.clone()
        prediction[..., 6:] = 1000.0

        pck, mse, _ = rotation_pck_mse(
            prediction,
            target,
            threshold=0.5,
            rot_6d=False,
            split_pos=6,
            mean_axis_angle=mean,
            std_axis_angle=std,
        )
        self.assertEqual(pck, 1.0)
        self.assertAlmostEqual(mse, 0.0, places=7)

    def test_6d_and_axis_angle_identity_have_zero_error(self):
        mean = np.zeros(6, dtype=np.float32)
        std = np.ones(6, dtype=np.float32)
        axis_angle = torch.zeros(1, 3, 2, 3)
        rotation_6d = rot_cvt.axis_angle_to_rotation_6d(axis_angle).reshape(1, 3, 12)
        pck, mse, _ = rotation_pck_mse(
            rotation_6d,
            rotation_6d.clone(),
            threshold=0.5,
            rot_6d=True,
            split_pos=12,
            mean_axis_angle=mean,
            std_axis_angle=std,
        )
        self.assertEqual(pck, 1.0)
        self.assertAlmostEqual(mse, 0.0, places=7)

    def test_expression_metrics_are_coefficient_wise(self):
        target = torch.zeros(1, 2, 51)
        prediction = target.clone()
        prediction[..., 0] = 1.0
        pck, mse, errors = linear_pck_mse(prediction, target, threshold=0.5)
        self.assertEqual(errors.shape, target.shape)
        self.assertAlmostEqual(pck, 50 / 51)
        self.assertAlmostEqual(mse, 1 / 51)

    def test_expression_report_separates_tiny_and_significant_range_errors(self):
        target = np.zeros((44, 51), dtype=np.float32)
        prediction = target.copy()
        prediction[:, 0] = -0.005
        prediction[:, 1] = -0.02
        boundary = [{
            "chain_index": 0,
            "frame": 34,
            "output_window_index": 1,
        }]

        report = summarize_expressions(
            [prediction], [target], boundary, boundary
        )

        self.assertGreater(report["range"]["raw_out_of_0_1_rate"], 0.0)
        self.assertGreater(report["range"]["significant_out_of_0_1_rate"], 0.0)
        self.assertLess(
            report["range"]["significant_out_of_0_1_rate"],
            report["range"]["raw_out_of_0_1_rate"],
        )
        self.assertEqual(report["boundary"]["abnormal_rate"], 0.0)

    def test_remove_hand_selects_training_indices(self):
        mean = np.arange(141)
        std = mean + 1
        selected_mean, selected_std = select_axis_angle_stats(mean, std, 33)
        expected = np.array(list(range(21)) + list(range(75, 87)))
        np.testing.assert_array_equal(selected_mean, expected)
        np.testing.assert_array_equal(selected_std, expected + 1)


if __name__ == '__main__':
    unittest.main()
