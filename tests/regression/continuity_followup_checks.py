"""Training/inference consistency and actual custom-audio entry regressions."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.flow_matching import FlowMatching
from tests.regression import motion_repair_checks as baseline_checks
from models.transformer import UniDiffuser
from trainers.ddpm_beat_trainer import DDPMTrainer_beat, get_hubert_from_16k_speech_long
from utils.prefix_conditioning import anchor_known_prefix
from utils.rotation_contract import validate_checkpoint_statistics
from utils.window_stitching import (
    inference_window_starts, make_inference_windows, make_prefix_inpaint,
    inference_commit_end,
)


class AugmentedContextTests(unittest.TestCase):
    def test_augmented_prefix_is_the_same_flow_endpoint_as_inference(self):
        flow = FlowMatching(SimpleNamespace(fm_prefix_condition=True))
        clean = torch.ones(2, 6, 3)
        condition_gt = torch.full_like(clean, 99.)
        mask = torch.zeros_like(clean, dtype=torch.bool)
        mask[0, :4] = True
        endpoint = torch.where(mask, condition_gt, clean)
        captured = {}

        def model(x, timesteps, **kwargs):
            captured['x'] = x
            return -endpoint

        with patch('torch.randn_like', return_value=torch.zeros_like(clean)), patch(
            'torch.rand', return_value=torch.full((2,), .5)
        ):
            result = flow.training_losses(model, clean, None, {
                'y': {'gt': condition_gt, 'outpainting_mask': mask},
            })
        torch.testing.assert_close(captured['x'], endpoint * .5)
        torch.testing.assert_close(result['target'], -endpoint)
        torch.testing.assert_close(result['pred_x0'], endpoint)
        torch.testing.assert_close(result['target_x0'][:, 4:], clean[:, 4:])
        torch.testing.assert_close(result['target_x0'][1], clean[1])
        self.assertEqual(result['loss'].sum().item(), 0.)

    def test_temporal_anchor_uses_supplied_noisy_context_not_clean_gt(self):
        prediction = torch.zeros(1, 4, 2, requires_grad=True)
        target = torch.ones_like(prediction)
        mask = torch.zeros_like(prediction, dtype=torch.bool)
        mask[:, :2] = True
        result = anchor_known_prefix(prediction, target, {
            'gt': torch.full_like(prediction, 3.), 'outpainting_mask': mask,
        })
        torch.testing.assert_close(result[:, :2], torch.full((1, 2, 2), 3.))
        result.sum().backward()
        self.assertEqual(prediction.grad[:, :2].sum().item(), 0.)

    def test_real_joint_model_three_optimizer_steps_with_noisy_prefix(self):
        self.check_real_joint_model_smoke('cpu')

    def check_real_joint_model_smoke(self, device):
        """Reusable bounded check; CUDA is opt-in, never automatic in unit tests."""
        device = torch.device(device)
        torch.manual_seed(1234)
        opt = baseline_checks.PrefixConditioningArchitectureTests._small_opt()
        opt.device = device
        opt.fm_prefix_frames = 20
        opt.fm_future_lookahead_frames = 4
        opt.fm_prefix_unconditional_prob = 0.2
        opt.fm_prefix_context_noise_std = .02
        opt.add_vel_loss = True
        opt.vel_loss_start = -1
        opt.jerk_loss_weight = 10.
        model = UniDiffuser(opt=opt, input_feats=192, audio_dim=128,
                            aud_latent_dim=16, style_dim=30, num_frames=34,
                            num_layers=1, latent_dim=32, pe_type=opt.PE).to(device)
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt, trainer.device, trainer.encoder = opt, device, model
        trainer.diffusion = FlowMatching(opt)
        trainer.mse_criterion = nn.MSELoss(reduction='none')
        trainer.epoch, trainer.in_sem = 1, None
        trainer.axis_angle_mean = torch.zeros(141, device=device)
        trainer.axis_angle_std = torch.ones(141, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
        losses = []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            trainer.forward([torch.randn(2,34,128), torch.randn(2,34,192)*.1,
                             torch.zeros(2,30)], inpaint_dict={})
            logs = trainer.backward_G()
            losses.append(float(logs['final_loss']))
            self.assertTrue(np.isfinite(logs['final_loss']))
            trainer.final_loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        return {'device': str(device), 'steps': 3, 'losses': losses,
                'finite_losses_gradients_parameters': True}


class LongFormWindowTests(unittest.TestCase):
    def test_all_tail_lengths_cover_timeline_without_lookahead_leak(self):
        for lookahead, step in ((4, 10), (0, 10), (0, 34)):
            for length in list(range(1, 103)) + [220, 221, 1000]:
                source = torch.arange(length).float().reshape(1, length, 1)
                windows = make_inference_windows(source, 34, step, lookahead)
                pieces, previous = [], None
                overlap = 34 - step - lookahead
                for index, window in enumerate(windows):
                    self.assertEqual(window.shape[1], 34)
                    condition = make_prefix_inpaint(window, previous, overlap, lookahead_frames=lookahead)
                    if condition:
                        torch.testing.assert_close(condition['gt'][:, :overlap], window[:, :overlap])
                    output = window.clone()
                    if lookahead:
                        output[:, -lookahead:] = -10000 # must never be exported or reused
                    end = inference_commit_end(34, step, lookahead, final=index == len(windows)-1)
                    pieces.append(output[:, :end])
                    previous = output
                stitched = torch.cat(pieces, dim=1)[:, :length]
                torch.testing.assert_close(stitched, source)

    def test_modalities_share_fixed_windows_and_bad_contracts_fail(self):
        values = torch.arange(35.).reshape(1, 35, 1)
        windows = make_inference_windows({'mel': values, 'hubert': values + 2}, 34, 10, 4)
        self.assertEqual(len(windows), 2)
        for window in windows:
            torch.testing.assert_close(window['hubert'], window['mel'] + 2)
        for arguments in ((0, 34, 10, 4), (10, 34, 0, 4), (10, 34, 31, 4)):
            with self.assertRaises(ValueError):
                inference_window_starts(*arguments)
        with self.assertRaises(ValueError):
            make_inference_windows({'a': values, 'b': values[:, :2]}, 34, 10, 4)

    def test_short_hubert_audio_gets_one_context_frame(self):
        class Hubert(nn.Module):
            def forward(self, speech):
                self.last_length = speech.shape[-1]
                return SimpleNamespace(last_hidden_state=torch.zeros(1, 1, 1024))
        hubert = Hubert()
        def processor(speech, **kwargs):
            return SimpleNamespace(input_values=speech.unsqueeze(0))
        output = get_hubert_from_16k_speech_long(hubert, processor, torch.zeros(1, 80), device='cpu')
        self.assertEqual(output.shape, (1, 1024))
        self.assertEqual(hubert.last_length, 400)


class InferenceBindingTests(unittest.TestCase):
    def test_new_legacy_and_mismatched_statistics_never_mix(self):
        validate_checkpoint_statistics({'axis_angle_stats_id': 'same'}, 'same')
        validate_checkpoint_statistics({}, None) # legacy diagnostic path
        for saved, current in (({}, 'new'), ({'axis_angle_stats_id': 'new'}, None),
                               ({'axis_angle_stats_id': 'a'}, 'b')):
            with self.assertRaises(RuntimeError):
                validate_checkpoint_statistics(saved, current)

    def test_inference_loader_checks_binding_before_weight_loading(self):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.device = torch.device('cpu')
        trainer.opt = SimpleNamespace(mode='test_custom_audio', axis_angle_stats_id='new')
        with patch('torch.load', return_value={'config': {}}):
            with self.assertRaisesRegex(RuntimeError, 'statistics mismatch'):
                trainer.load('unused')


class CustomAudioEntryTests(unittest.TestCase):
    def test_real_entry_multiple_audio_short_tail_and_normalization(self):
        """Run the actual orchestration with fake sampling, no files/models/GPU."""
        import trainers.ddpm_beat_trainer as module
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        opt = baseline_checks.PrefixConditioningArchitectureTests._small_opt()
        opt.mode = 'test_custom_audio'
        opt.model_dir = 'unused'
        opt.ckpt = 'unused.tar'
        opt.axis_angle = True
        opt.overlap_len = 20
        opt.fm_future_lookahead_frames = 4
        opt.stride = 10
        opt.speaker_dim = 30
        opt.fix_very_first = False
        opt.output_gt = False
        opt.debug = False
        opt.custom_audio_recipe = 'historical_full_clip'
        opt.custom_bvh_template = 'explicit-fixture-template.bvh'
        trainer.opt, trainer.device = opt, torch.device('cpu')
        # Identity validation has its own real positive/negative runtime tests.
        trainer.custom_input_contract = {'contract_id': 'fixture', 'speaker_ids': [2, 4, 6, 8]}
        trainer.encoder = nn.Identity()
        trainer.to = lambda device: None
        trainer.load = lambda path: (0, 0, 0, 0, 0)
        trainer.diffusion = SimpleNamespace(sample_steps=1, nfe_per_step=4, solver='rk4')
        captures, calls, visualized = {}, [], []
        def generate(audio, person, dimensions, conditions, inpaint):
            self.assertEqual(audio.shape[0], person.shape[0])
            self.assertEqual(audio.shape[1], 34)
            calls.append(audio.shape)
            return torch.full((1, 34, dimensions), .1)
        trainer.generate_batch = generate
        trainer.result2target_vis = lambda array, *args, **kwargs: visualized.append(array)
        trainer.write_face_json = lambda *args: None
        dataset = SimpleNamespace(
            mean_pose_axis_angle=np.zeros(141), std_pose_axis_angle=np.full(141, .001),
            axis_angle_std_for_cache=np.full(141, .01), mean_pose=np.zeros(141), std_pose=np.ones(141),
        )
        def load_audio(path, **kwargs):
            # Less than one frame and a 35-frame non-aligned tail.
            return np.ones(80 if path.endswith('short.wav') else 37400, dtype=np.float32), 16000
        def mel(y, **kwargs):
            return np.zeros((128, len(y)*15//16000 + 1), dtype=np.float32)
        with contextlib.ExitStack() as stack:
            from unittest.mock import mock_open
            stack.enter_context(patch('builtins.open', mock_open()))
            stack.enter_context(patch('utils.deployment_contract.hash_file', return_value='0' * 64))
            stack.enter_context(patch.object(module.os.path, 'isdir', return_value=True))
            stack.enter_context(patch.object(module.os, 'listdir', return_value=['short.wav', 'long.wav']))
            stack.enter_context(patch.object(module.os, 'makedirs'))
            stack.enter_context(patch.object(module.np, 'save', side_effect=lambda path, array: captures.update({path: array.copy()})))
            stack.enter_context(patch.object(module.librosa, 'load', side_effect=load_audio))
            stack.enter_context(patch.object(module.librosa, 'resample', side_effect=lambda values, **kwargs: values))
            stack.enter_context(patch.object(module.librosa.feature, 'melspectrogram', side_effect=mel))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            trainer.test_custom_aud('unused_audio_folder', dataset)
        self.assertEqual(len(calls), 12) # 4 styles * (1 short window + 2 long windows)
        for path, array in captures.items():
            self.assertEqual(array.shape[1], 1 if path.endswith('short.npy') else 35)
        self.assertEqual(len(visualized), 8)
        # Raw .001 would shrink output tenfold; the actual export uses .01.
        self.assertGreater(np.abs(visualized[0]).max(), .05)


class DiagnosticPrefixRngTests(unittest.TestCase):
    def test_ground_truth_prefix_does_not_advance_sampler_rng(self):
        from utils.prefix_conditioning import make_ground_truth_prefix_condition
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            motion = torch.ones(1,34,192,device=device)
            cpu_before = torch.random.get_rng_state().clone()
            cuda_before = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
            condition = make_ground_truth_prefix_condition(motion,20)
            self.assertTrue(torch.equal(cpu_before,torch.random.get_rng_state()))
            if cuda_before is not None:
                self.assertTrue(torch.equal(cuda_before,torch.cuda.get_rng_state()))
            self.assertTrue(condition['outpainting_mask'][:,:20].all())
            self.assertFalse(condition['outpainting_mask'][:,20:].any())
            self.assertTrue(torch.equal(condition['gt'],motion))


if __name__ == '__main__':
    unittest.main(verbosity=2)
