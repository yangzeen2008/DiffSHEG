"""Run the real custom entry with tiny fixtures; no learned model or test data."""
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from utils.audio_conditioning import get_audio_conditioning_spec
from utils import deployment_contract as dc
from utils.custom_audio_runtime import load_custom_audio_statistics, validate_custom_audio_request
from utils.rotation_contract import write_axis_angle_stats_manifest


class CustomAudioRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stats = self.root / 'train_stats'
        (self.stats / 'bvh_rot').mkdir(parents=True)
        (self.stats / 'facial52').mkdir()
        for name, value in [('axis_angle_mean', np.zeros(141)), ('axis_angle_std', np.ones(141)),
                            ('bvh_rot/bvh_mean', np.zeros(141)), ('bvh_rot/bvh_std', np.ones(141)),
                            ('facial52/json_mean', np.zeros(51)), ('facial52/json_std', np.ones(51))]:
            np.save(self.stats / (name + '.npy'), value.astype(np.float32))
        write_axis_angle_stats_manifest(self.stats)
        self.checkpoint = self.root / 'fixture.tar'
        self.checkpoint.write_bytes(b'hash-only tiny checkpoint')
        self.hubert = self.root / 'local_snapshot'; self.hubert.mkdir()
        for name in ('pytorch_model.bin', 'config.json', 'preprocessor_config.json'):
            (self.hubert / name).write_bytes(b'fixture, never loaded')
        self.opt = SimpleNamespace(
            mean_pose_path=str(self.stats), pose_rep='bvh_rot', facial_rep='facial52',
            deployment_contract=str(dc.legacy_sidecar_path(self.checkpoint)),
            custom_hubert_path=str(self.hubert), custom_audio_recipe='legacy_windowed',
            custom_speaker_ids=[2], custom_bvh_template=None, n_poses=34,
            model_dir=str(self.root), ckpt='fixture.tar', dataset_name='beat',
            mode='test_custom_audio', name='fixture_run', rename=None, use_aud_feat=None,
            use_single_style=False, expAddHubert=False, addHubert=False, ddim=False,
            fix_very_first=False, overlap_len=20, usePredExpr=False, output_gt=False,
            unidiffuser=True, net_dim_pose=192, speaker_dim=30, stride=10,
            fm_future_lookahead_frames=4, debug=False, flow_matching=False,
            split_pos=141, rot_6d=False, axis_angle=True, dim_pose=141,
        )
        self.statistics = load_custom_audio_statistics(self.opt)
        self.opt.facial_stats_id = dc.facial_stats_identity(self.stats / 'facial52')['facial_stats_id']
        sha = dc.hash_file(self.checkpoint)
        self.audit = self.root / 'speaker_evidence.json'
        evidence = {'status': 'PASS', 'evidence': {'fixture': {
            'checkpoint_sha256': sha, 'modules': {key: {
                'step': 1, 'second_moment_sum_by_column': [0., 1.] + [0.] * 28,
                'nonzero_second_moment_speaker_ids': [2],
            } for key in dc.PID_MODULES}}}}
        self.audit.write_text(json.dumps(evidence))
        protocol = dc.audio_protocol_from_local_directory(
            self.hubert, conditioning_spec=get_audio_conditioning_spec().to_metadata())
        contract = dc.make_deployment_contract(
            facial_stats=dc.facial_stats_identity(self.stats / 'facial52'),
            speaker_coverage=dc.speaker_coverage_from_optimizer_audit(
                self.audit, checkpoint_sha256=sha, model_key='fixture'),
            axis_angle_stats_id=self.opt.axis_angle_stats_id, audio_protocol=protocol,
        )
        dc.write_legacy_deployment_sidecar(self.checkpoint, contract)

    def test_real_preflight_checks_all_bound_inputs_without_deserialization(self):
        with patch('torch.load', side_effect=AssertionError('Must not deserialize')):
            receipt = validate_custom_audio_request(self.opt, self.checkpoint)
        self.assertEqual(receipt['speaker_ids'], [2])
        self.assertEqual(receipt['quality_admission'], 'NOT_EVALUATED')
        self.opt.custom_speaker_ids = [6]
        with self.assertRaisesRegex(ValueError, 'speaker IDs'):
            validate_custom_audio_request(self.opt, self.checkpoint)

    def test_changed_local_model_and_stats_are_rejected(self):
        (self.hubert / 'config.json').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Audio recipe'):
            validate_custom_audio_request(self.opt, self.checkpoint)
        (self.hubert / 'config.json').write_bytes(b'fixture, never loaded')
        np.save(self.stats / 'facial52/json_mean.npy', np.ones(51, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'Facial statistics'):
            validate_custom_audio_request(self.opt, self.checkpoint)

    def test_missing_contract_stops_real_trainer_entry_before_model_load(self):
        from trainers.ddpm_beat_trainer import DDPMTrainer_beat
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt = self.opt
        trainer.to, trainer.load = Mock(), Mock()
        self.opt.deployment_contract = None
        with self.assertRaisesRegex(ValueError, 'deployment_contract'):
            trainer.test_custom_aud('unused.wav', self.statistics)
        trainer.to.assert_not_called(); trainer.load.assert_not_called()

    def test_checkpoint_face_mismatch_precedes_weight_application(self):
        from trainers.ddpm_beat_trainer import DDPMTrainer_beat
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt, trainer.device = self.opt, torch.device('cpu')
        state = {'config': {'axis_angle_stats_id': self.opt.axis_angle_stats_id,
                            'facial_stats_id': '0' * 64}}
        with patch('torch.load', return_value=state), self.assertRaisesRegex(RuntimeError, 'facial statistics'):
            trainer.load(str(self.checkpoint))

    def test_actual_checkpoint_save_marks_best_as_diagnostic(self):
        from trainers.ddpm_beat_trainer import DDPMTrainer_beat
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt = self.opt
        trainer.encoder = torch.nn.Linear(1, 1)
        trainer.opt_encoder = torch.optim.SGD(trainer.encoder.parameters(), lr=.01)
        path = self.root / 'mse_best.tar'
        trainer.save(str(path), 0, 0, None, .2, .9, 99999, .2, .9)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        self.assertEqual(saved['selection']['deployment_status'], 'NOT_EVALUATED')
        self.assertEqual(saved['config']['facial_stats_id'], self.opt.facial_stats_id)

    def test_real_custom_entry_preserves_one_frame_and_multiframe_tail_without_test_bvh(self):
        from trainers.ddpm_beat_trainer import DDPMTrainer_beat
        from tests.regression.audio_conditioning_checks import MockProcessor, MockEncoder
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt, trainer.device = self.opt, torch.device('cpu')
        trainer.to = Mock(); trainer.load = Mock(return_value=(0, 0, 0, 0, 0))
        trainer.encoder = SimpleNamespace(eval=Mock())
        self.opt.addHubert = True
        trainer.face_mean, trainer.face_std = np.zeros(51), np.ones(51)
        trainer.facial_list = list(dc.FACIAL_CHANNELS)
        trainer.result2target_vis = Mock(side_effect=AssertionError('No implicit BVH template'))
        trainer.generate_batch = Mock(side_effect=lambda audio, pid, dim, cond, history:
                                      torch.zeros((1, 34, 192), dtype=torch.float32))
        old_cwd = Path.cwd()
        try:
            os.chdir(self.root)
            for frames, samples in ((1, 1000), (45, 48000)):
                audio = self.root / f'audio_{frames}.npy'
                np.save(audio, np.zeros(samples, dtype=np.float32))
                with patch('trainers.ddpm_beat_trainer.get_dist_info', return_value=(0, 1)), \
                        patch('utils.hubert.load_hubert_components', return_value=(MockProcessor(), MockEncoder())), \
                        redirect_stdout(io.StringIO()):
                    result = Path(trainer.test_custom_aud(str(audio), self.statistics))
                face = result.parent / 'expression/face_json' / f'audio_{frames}.json'
                document = json.loads(face.read_text())
                self.assertEqual(len(document['frames']), frames)
                self.assertTrue(all(len(row['weights']) == 51 for row in document['frames']))
                self.assertEqual(np.load(result / 'axis_angle' / f'audio_{frames}.npy').shape, (1, frames, 141))
                metadata = json.loads((result / f'audio_{frames}.conditioning.json').read_text())
                self.assertEqual(metadata['real_frame_count'], frames)
                self.assertEqual(metadata['quality_admission'], 'NOT_EVALUATED')
                self.assertEqual(trainer.generate_batch.call_args.args[3]['pretrain_aud_feat'].shape, (1, 34, 2))
            trainer.result2target_vis.assert_not_called()
        finally:
            os.chdir(old_cwd)

    def test_runner_preflight_precedes_model_construction(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / 'runner.py').read_text(encoding='utf-8'))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main_worker')
        calls = [(n.func.id, n.lineno) for n in ast.walk(main)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertLess(next(line for name, line in calls if name == 'validate_custom_audio_request'),
                        next(line for name, line in calls if name == 'build_models'))


if __name__ == '__main__':
    unittest.main()
