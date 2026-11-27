"""Standalone eval cannot train or overwrite checkpoints; CPU fixtures only."""

import ast
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import io
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.evaluation_runtime import preserved_evaluation_state, require_existing_lmdb


class TinyBeatDataset(torch.utils.data.Dataset):
    def __init__(self, count=5):
        self.count = count
        self.mean_pose_axis_angle = np.zeros(3, dtype=np.float32)
        self.std_pose_axis_angle = np.ones(3, dtype=np.float32)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        values = torch.full((6, 3), index * .05, dtype=torch.float32)
        return {'facial': values, 'aud_feat': values.clone(),
                'id': torch.tensor([1]), 'sem': torch.ones(6)}


class EvaluationEntryTests(unittest.TestCase):
    def test_standalone_strict_6d_scores_valid_data_and_rejects_degenerate_inputs(self):
        import eval_metrics

        class SixDimensionalDataset(TinyBeatDataset):
            def __init__(self, count):
                super().__init__(count)
                self.mean_pose_axis_angle = np.zeros(141, dtype=np.float32)
                self.std_pose_axis_angle = np.ones(141, dtype=np.float32)

            def __getitem__(self, index):
                batch = super().__getitem__(index)
                batch['pose_6d'] = torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(6, 47)
                batch['facial'] = torch.zeros(6, 51)
                batch['pretrain_aud_feat'] = torch.zeros(6, 1024)
                return batch

        encoder = nn.Linear(1, 1)
        checkpoint = {'encoder': encoder.state_dict()}
        valid = SixDimensionalDataset(1)[0]['pose_6d'].unsqueeze(0)
        invalid = valid.clone()
        invalid[0, 2, 6:12] = 0
        args = ['eval_metrics.py', '--dataset_name', 'beat', '--rot_6d', '--no_fgd',
                '--batch_size', '1', '--gpu_id', '-1']

        for strict, bad_side in ((True, None), (True, 'prediction'), (True, 'target'), (False, 'prediction')):
            with self.subTest(strict=strict, bad_side=bad_side), ExitStack() as stack:
                data = SixDimensionalDataset(1)
                if bad_side == 'target':
                    batch = data[0]
                    batch['pose_6d'] = invalid[0]
                    stack.enter_context(patch.object(SixDimensionalDataset, '__getitem__', return_value=batch))
                gesture = invalid if bad_side == 'prediction' else valid
                outputs = torch.cat((gesture, torch.zeros(1, 6, 51)), dim=-1)
                trainer = SimpleNamespace(generate_batch=lambda *a: outputs,
                                          one_hot=lambda p_id, n: torch.ones(1, n))
                stack.enter_context(patch('sys.argv', args + (['--strict_6d_metrics'] if strict else [])))
                stack.enter_context(patch('runner.build_models', return_value=encoder))
                stack.enter_context(patch('torch.load', return_value=checkpoint))
                stack.enter_context(patch('datasets.beat.BeatDataset', return_value=data))
                stack.enter_context(patch('trainers.DDPMTrainer_beat', return_value=trainer))
                printed = stack.enter_context(redirect_stdout(io.StringIO()))
                stack.enter_context(redirect_stderr(io.StringIO()))
                if strict and bad_side:
                    with self.assertRaisesRegex(ValueError, rf'batch 0 {bad_side}: .*1/282 .*frame=2, joint=1'):
                        eval_metrics.main()
                    self.assertNotIn('RESULTS:', printed.getvalue())
                else:
                    eval_metrics.main()
                    self.assertIn('PCK:       1.000000', printed.getvalue())

    def trainer(self, directory, **overrides):
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        options = dict(
            mode='eval', model_dir=directory, ckpt='selected.tar',
            is_train=True, distributed=False, workers=0, batch_size=2,
            flow_matching=False, PE='learnable', split_pos=3,
            rot_6d=False, axis_angle=False, expression_only=True,
            gesture_only=False, gesCondition_expression_only=False,
            textExpEmoCondition_gesture_only=False, expCondition_gesture_only=None,
            facial_rep='face', audio_rep='audio', speaker_id=True, speaker_dim=2,
            addTextCond=False, addEmoCond=False, expAddHubert=False, addHubert=False,
            remove_audio=False, remove_style=False, use_single_style=False,
            debug=False, no_fgd=True, max_eval_samples=-1, validation_seed=17,
            net_dim_pose=3, fm_prefix_condition=False, fm_prefix_frames=2,
            stride=2, fm_eval_unconditional_samples=0,
        )
        options.update(overrides)
        trainer.opt = SimpleNamespace(**options)
        trainer.device = torch.device('cpu')
        trainer.encoder = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Dropout(.4))
        trainer.encoder.train()
        trainer.encoder[1].eval()  # Preserve mixed mode, not just the root bit.
        trainer.eval_model = nn.Sequential(nn.BatchNorm1d(3), nn.Dropout(.2))
        trainer.eval_model.train()
        trainer.mse_criterion = nn.MSELoss(reduction='none')
        trainer.calls = []

        def generate(audio, identity, channels, add_cond, inpaint):
            trainer.calls.append((audio.shape[0], bool(inpaint)))
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(not module.training for module in trainer.encoder.modules()))
            trainer.encoder(audio.reshape(-1, 3))
            random.random(); np.random.rand(); torch.rand(())
            output = audio + .1
            if inpaint:
                # The committed two frames have the original .1 error;
                # excluded history/lookahead deliberately have large errors.
                output[:, :2] += 10
                output[:, 4:] += 20
            return output

        trainer.generate_batch = generate
        torch.save({'encoder': trainer.encoder.state_dict(), 'config': {}, 'ep': 4},
                   Path(directory) / 'selected.tar')
        (Path(directory) / 'latest.tar').write_bytes(b'keep-existing-latest')
        trainer.train = Mock(side_effect=AssertionError('eval entered training'))
        trainer.update = Mock(side_effect=AssertionError('eval updated parameters'))
        trainer.save = Mock(side_effect=AssertionError('eval saved weights'))
        trainer._save_epoch_checkpoints = Mock(side_effect=AssertionError('eval selected weights'))
        return trainer

    def score(self, trainer, dataset):
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch('trainers.ddpm_beat_trainer.tqdm', lambda items: items))
            stack.enter_context(patch('trainers.ddpm_beat_trainer.wandb.log',
                                      side_effect=AssertionError('eval logged a training run')))
            stack.enter_context(patch('trainers.ddpm_beat_trainer.optim.Adam',
                                      side_effect=AssertionError('eval created Adam')))
            return trainer.evaluate(dataset)

    def test_full_pass_loads_selected_weights_without_optimizer_or_file_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory)
            before = {item.name: item.read_bytes() for item in Path(directory).iterdir()}
            modes = [m.training for m in trainer.encoder.modules()]
            face_modes = [m.training for m in trainer.eval_model.modules()]
            state = copy.deepcopy(trainer.encoder.state_dict())
            with torch.no_grad():
                trainer.encoder[0].weight.add_(2)
            for parameter in trainer.encoder.parameters():
                parameter.grad = torch.full_like(parameter, .7)
            gradients = [p.grad.clone() for p in trainer.encoder.parameters()]
            metrics = self.score(trainer, TinyBeatDataset())
            self.assertEqual(trainer.calls, [(2, False), (2, False), (1, False)])
            self.assertEqual(metrics['samples'], 5)
            self.assertAlmostEqual(metrics['MSE'], .01, places=6)
            self.assertEqual(metrics['PCK'], 1.)
            self.assertEqual(metrics['optimizer_updates'], 0)
            self.assertEqual(metrics['quality_admission'], 'NOT_EVALUATED')
            self.assertFalse(hasattr(trainer, 'opt_encoder'))
            self.assertEqual({p.name: p.read_bytes() for p in Path(directory).iterdir()}, before)
            self.assertEqual([m.training for m in trainer.encoder.modules()], modes)
            self.assertEqual([m.training for m in trainer.eval_model.modules()], face_modes)
            for name, value in state.items():
                torch.testing.assert_close(trainer.encoder.state_dict()[name], value, rtol=0, atol=0)
            for parameter, grad in zip(trainer.encoder.parameters(), gradients):
                torch.testing.assert_close(parameter.grad, grad, rtol=0, atol=0)
            trainer.train.assert_not_called(); trainer.update.assert_not_called()
            trainer.save.assert_not_called(); trainer._save_epoch_checkpoints.assert_not_called()

    def test_rng_restored_and_results_repeatable(self):
        def seed():
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
        def draw():
            return random.random(), float(np.random.rand()), float(torch.rand(()))
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory)
            seed(); expected = draw(); seed()
            first = self.score(trainer, TinyBeatDataset())
            self.assertEqual(draw(), expected)
            second = self.score(trainer, TinyBeatDataset())
            self.assertEqual(first, second)

    def test_exception_restores_rng_buffers_and_mixed_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory)
            before = copy.deepcopy(trainer.encoder.state_dict())
            modes = [m.training for m in trainer.encoder.modules()]
            def fail(*args):
                trainer.encoder[1].running_mean.add_(3)
                random.random(); np.random.rand(); torch.rand(())
                raise RuntimeError('injected sampling failure')
            trainer.generate_batch = fail
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            with self.assertRaisesRegex(RuntimeError, 'injected sampling'):
                self.score(trainer, TinyBeatDataset())
            actual = (random.random(), float(np.random.rand()), float(torch.rand(())))
            self.assertEqual(actual, expected)
            self.assertEqual([m.training for m in trainer.encoder.modules()], modes)
            for name, value in before.items():
                torch.testing.assert_close(trainer.encoder.state_dict()[name], value, rtol=0, atol=0)

    def test_explicit_debug_and_sample_limit_keep_existing_batch_semantics(self):
        for options, samples, calls in (({'debug': True}, 2, 1),
                                         ({'max_eval_samples': 3}, 4, 2)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                trainer = self.trainer(directory, **options)
                result = self.score(trainer, TinyBeatDataset())
                self.assertEqual(result['samples'], samples)
                self.assertEqual(len(trainer.calls), calls)
                self.assertEqual(trainer.opt.debug, options.get('debug', False))

    def test_prefix_scores_only_committed_future_and_keeps_first_window_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory, fm_prefix_condition=True,
                                   fm_eval_unconditional_samples=3)
            result = self.score(trainer, TinyBeatDataset())
            self.assertAlmostEqual(result['MSE'], .01, places=6)
            self.assertAlmostEqual(result['first_window_MSE'], .01, places=6)
            self.assertEqual(result['first_window_samples'], 3)
            self.assertEqual(result['protocol'], 'teacher_forced_prefix')

    def test_empty_or_distributed_eval_fails_before_loading(self):
        for options, count, error in (({}, 0, RuntimeError),
                                       ({'distributed': True}, 5, NotImplementedError)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                trainer = self.trainer(directory, **options)
                with patch.object(trainer, 'load', side_effect=AssertionError('must not load')):
                    with self.assertRaises(error):
                        self.score(trainer, TinyBeatDataset(count))

    def test_unchanged_buffers_keep_version_counters(self):
        model = nn.BatchNorm1d(3)
        versions = [b._version for b in model.buffers()]
        with preserved_evaluation_state(model), torch.no_grad():
            model(torch.ones(2, 3))
        self.assertEqual([b._version for b in model.buffers()], versions)

    def test_missing_cache_rejected_without_creating_any_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'missing-cache'
            with self.assertRaisesRegex(FileNotFoundError, 'Prepare the cache separately'):
                require_existing_lmdb(cache)
            self.assertEqual(list(Path(directory).iterdir()), [])
            cache.mkdir()
            (cache / 'data.mdb').write_bytes(b'existing-cache-placeholder')
            before = (cache / 'data.mdb').read_bytes()
            require_existing_lmdb(cache)
            self.assertEqual((cache / 'data.mdb').read_bytes(), before)

    def test_runner_eval_branch_dispatches_without_training_or_option_rewrites(self):
        source = (Path(__file__).resolve().parents[2] / 'runner.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        branch = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.If) and ast.unparse(node.test) == "opt.mode == 'eval'"
                      and any(isinstance(stmt, ast.Assign) and
                              any(isinstance(t, ast.Name) and t.id == 'val_dataset' for t in stmt.targets)
                              for stmt in node.body))
        module = ast.Module(body=branch.body, type_ignores=[])
        opt = SimpleNamespace(mode='eval', dataset_name='beat', fm_sample_steps=50,
                              ckpt='selected.tar', debug=False, num_epochs=9, resume=False)
        before = vars(opt).copy()
        dataset = object()
        factory = Mock(return_value=dataset)
        runner = Mock()
        runner.evaluate.return_value = {'MSE': .01}
        namespace = dict(opt=opt, runner=runner,
                         __import__=lambda *args, **kwargs: SimpleNamespace(BeatDataset=factory))
        with redirect_stdout(io.StringIO()):
            exec(compile(module, 'runner_eval_branch', 'exec'), namespace)
        factory.assert_called_once_with(opt, 'val', build_cache=False)
        runner.evaluate.assert_called_once_with(dataset)
        runner.train.assert_not_called()
        self.assertEqual(vars(opt), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
