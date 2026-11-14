"""CPU synthetic source and timeline checks; never load model/checkpoint data."""
import copy
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[2]/'assets/prepare_v5_rollout_stage0.py'
spec = importlib.util.spec_from_file_location('stage0_preparation', MODULE_PATH)
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)


class RolloutStage0ProtocolTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(154)
        joined = (rng.randn(2, 184, 192)*.01).astype(np.float32)
        self.bank = {'target_joined': joined, 'target': np.stack([joined[:, i*10:i*10+34] for i in range(16)], axis=1),
            'mel': np.zeros((2, 16, 34, 128), dtype=np.float32),
            'hubert': np.zeros((2, 16, 34, 1024), dtype=np.float32),
            'speaker': np.repeat(np.array([1, 3], dtype=np.int32)[:, None, None], 16, axis=1),
            'raw_gt_axis_angle': joined[..., :141].astype(np.float64),
            'raw_gt_face': joined[..., 141:].astype(np.float64),
            'aa_mean': np.zeros(141, np.float32), 'aa_std': np.ones(141, np.float32),
            'face_mean': np.zeros(51, np.float32), 'face_std': np.ones(51, np.float32)}
        self.protocol = {'experiment': 'E-149', 'seed_bases': list(p.SEEDS), 'sources': [
            {'clip': clip, 'speaker': speaker, 'split': 'fit', 'source_start_frame15': 100,
             'start': base, 'window_indices': list(range(base+10, base+26))}
            for clip, speaker, base in zip(p.CLIPS, (1, 3), (12145, 28766))]}

    def test_only_five_windows_and74_gt_are_packed(self):
        packed, result = p.validate_source_bank(self.protocol, self.bank)
        self.assertEqual(packed['target'].shape, (2, 5, 34, 192))
        self.assertEqual(packed['gt_normalized'].shape, (2, 74, 192))
        self.assertTrue(np.array_equal(packed['gt_normalized'], self.bank['target_joined'][:, :74]))
        self.assertEqual(result['status'], 'INPUT_INTEGRITY_ONLY')
        self.assertNotIn('audio', packed)

    def test_cases_cover_exact_fixed_sources_seeds_and_modes(self):
        cases = p.selected_cases()
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({x['case_id'] for x in cases}), 8)
        for case in cases:
            if case['mode'] == 'cold_start':
                self.assertEqual(case['warmup_window_indices'], [])
                self.assertEqual(case['window_indices'], [0, 1, 2, 3])
                self.assertEqual(case['score_relative_frames'], [0, 60])
            else:
                self.assertEqual(case['warmup_window_indices'], [0])
                self.assertEqual(case['window_indices'], [1, 2, 3, 4])
                self.assertEqual(case['score_relative_frames'], [30, 70])
                self.assertEqual(case['entry_history_relative_frames'], [10, 30])

    def test_missing_clip_seed_or_reserved_split_rejects(self):
        for mutate in (lambda x: x['sources'][0].update(clip='unopened'),
                       lambda x: x.update(seed_bases=[1, 2]),
                       lambda x: x['sources'][0].update(split='reserved')):
            proto = copy.deepcopy(self.protocol); mutate(proto)
            with self.assertRaises(ValueError): p.validate_source_bank(proto, self.bank)

    def test_source_origin_gap_or_speaker_drift_rejects(self):
        for mutate in (lambda x: x['sources'][0].update(source_start_frame15=90),
                       lambda x: x['sources'][0]['window_indices'].__setitem__(1, 999),
                       lambda x: x['sources'][1].update(speaker=1)):
            proto = copy.deepcopy(self.protocol); mutate(proto)
            with self.assertRaises(ValueError): p.validate_source_bank(proto, self.bank)
        self.bank['speaker'][0, 4] = 3
        with self.assertRaisesRegex(ValueError, 'Speaker varies'): p.validate_source_bank(self.protocol, self.bank)

    def test_overlap_nonfinite_and_wrong_shape_reject(self):
        for key, mutation in (
            ('target', lambda x: x.__setitem__((0, 0, 10, 0), 1.)),
            ('mel', lambda x: x.__setitem__((0, 0, 0, 0), np.nan)),
        ):
            bank = dict(self.bank); bank[key] = self.bank[key].copy(); mutation(bank[key])
            with self.assertRaises(ValueError): p.validate_source_bank(self.protocol, bank)
        bank = dict(self.bank); bank['hubert'] = bank['hubert'][:, :5]
        with self.assertRaises(ValueError): p.validate_source_bank(self.protocol, bank)

    def test_raw_physical_gt_and_face_must_match(self):
        for key in ('raw_gt_axis_angle', 'raw_gt_face'):
            bank = dict(self.bank); bank[key] = self.bank[key].copy(); bank[key][0, 10, 0] += .1
            with self.assertRaises(ValueError): p.validate_source_bank(self.protocol, bank)

    def test_source_paths_are_portable_and_confined(self):
        self.assertEqual(p.portable('data\\train\\stats.npy'), 'data/train/stats.npy')
        for path in ('F:/private/model.tar', '../outside', '/absolute'):
            with self.assertRaises(ValueError): p.portable(path)

    def test_budget_is_absolute_and_no_update(self):
        self.assertEqual(p.BUDGET['cuda_allocated_bytes'], 32*2**30)
        self.assertEqual(p.BUDGET['min_cuda_free_bytes'], 34*2**30)
        self.assertEqual(p.BUDGET['cpu_gradient_storage_bytes'], 8*2**30)
        self.assertEqual(p.BUDGET['host_rss_bytes'], 32*2**30)
        self.assertEqual(p.BUDGET['wall_time_seconds'], 3600)
        self.assertEqual(p.BUDGET['training_updates'], 0)

    def test_freeze_preserves_existing_directory_before_any_read(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(p, 'build_plan') as build:
            with self.assertRaisesRegex(ValueError, 'Preserve existing'):
                p.freeze(output=directory)
            build.assert_not_called()

    def test_no_model_loader_or_torch_import_in_preparation(self):
        import ast
        tree = ast.parse(MODULE_PATH.read_text(encoding='utf-8'))
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [n.module if isinstance(n, ast.ImportFrom) else alias.name
                 for n in imports for alias in (n.names if isinstance(n, ast.Import) else [None])]
        self.assertFalse(any(name and (name == 'torch' or name.startswith(('models', 'trainers'))) for name in names))

    def make_semantic_row(self):
        packed, _ = p.validate_source_bank(self.protocol, self.bank)
        row = [None, packed['target'][0, 0, :, :141], None, packed['mel'][0, 0],
               packed['target'][0, 0, :, 141:], None, None,
               np.full(34, .1, dtype=np.float64), packed['speaker'][0, 0]]
        return packed, row

    def test_semantics_require_same_target_condition_and_finite_scores(self):
        packed, row = self.make_semantic_row()
        sem = p.validate_semantic_row(row, packed, 0, 0)
        self.assertEqual(sem.dtype, np.float32)
        for index in (1, 3, 4, 8):
            changed = copy.deepcopy(row); changed[index].flat[0] += 1
            with self.assertRaisesRegex(ValueError, 'differs from open E149'):
                p.validate_semantic_row(changed, packed, 0, 0)
        for values in (np.full(34, np.nan), np.full(34, 2.), np.zeros(33)):
            changed = copy.deepcopy(row); changed[7] = values
            with self.assertRaises(ValueError): p.validate_semantic_row(changed, packed, 0, 0)

    def test_semantic_loader_reads_exactly_ten_bound_train_rows(self):
        import pickle
        packed, _ = p.validate_source_bank(self.protocol, self.bank)
        touched = []
        row_map = {}
        for ci, base in enumerate((12155, 28776)):
            for wi in range(5):
                row = [None, packed['target'][ci, wi, :, :141], None, packed['mel'][ci, wi],
                       packed['target'][ci, wi, :, 141:], None, None,
                       np.full(34, .1, dtype=np.float64), packed['speaker'][ci, wi]]
                row_map[f'{base+wi:05d}'.encode('ascii')] = pickle.dumps(row)
        transaction = mock.MagicMock()
        transaction.get.side_effect = lambda key: (touched.append(key), row_map[key])[1]
        env = mock.MagicMock(); env.begin.return_value.__enter__.return_value = transaction
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cache = root/'train/bvh_rot_cache_len34_stride10'; cache.mkdir(parents=True)
            (cache/'motion_manifest.json').write_text(json.dumps({'split': 'train', 'sample_count': 38468,
                'pose_length': 34, 'stride': 10, 'cache_id': 'same', 'axis_angle_stats_id': 'same-stats'}))
            cfg = {'sem_rep': 'sem', 'train_data_path': 'train/',
                   'motion_cache_ids': {'train': 'same'}, 'axis_angle_stats_id': 'same-stats'}
            with mock.patch('lmdb.open', return_value=env) as opening:
                sem, provenance = p.load_open_semantics(root, cfg, packed, self.protocol)
            opening.assert_called_once_with(str(cache), readonly=True, lock=False, readahead=False)
            self.assertEqual(touched, list(row_map))
            self.assertEqual(sem.shape, (2, 5, 34))
            self.assertEqual(len(provenance['rows']), 10)
            env.close.assert_called_once()

    def make_frozen_fixture(self, root):
        """A complete portable synthetic bundle; no source dataset is accessed."""
        packed, _ = p.validate_source_bank(self.protocol, self.bank)
        packed['sem'] = np.full((2, 5, 34), .1, dtype=np.float32)
        bundle = root/'bundle'; bundle.mkdir()
        checkpoint = root/p.CHECKPOINT; checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'synthetic checkpoint bytes, not loadable')
        digest = p.sha(checkpoint)
        stats = bundle/'statistics'; (stats/'facial52').mkdir(parents=True)
        for key, rel in (('aa_mean', 'axis_angle_mean.npy'), ('aa_std', 'axis_angle_std.npy'),
                         ('face_mean', 'facial52/json_mean.npy'), ('face_std', 'facial52/json_std.npy')):
            np.save(stats/rel, packed[key])
        manifest = {'axis_angle_convention': 'synthetic_fixture', 'files': {
            name: p.sha(stats/name) for name in ('axis_angle_mean.npy', 'axis_angle_std.npy')}}
        (stats/'axis_angle_stats_manifest.json').write_text(json.dumps(manifest))
        stats_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        (bundle/'local_config.json').write_text(json.dumps({'axis_angle_stats_id': stats_id,
            'sem_rep': 'sem', 'train_data_path': 'train/', 'motion_cache_ids': {'train': 'synthetic-train'}}))
        np.savez_compressed(bundle/'inputs.npz', **packed)
        sources = {}
        for name in p.REQUIRED_NEW_SOURCES:
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# synthetic source\n'); sources[name] = p.sha(path)
        protocol = {'schema_version': 1, 'experiment': 'E-154',
            'status': 'FROZEN_BEFORE_ANY_STAGE0_MODEL_EXECUTION', 'budget': copy.deepcopy(p.BUDGET),
            'cases': p.selected_cases(), 'seed_bases': list(p.SEEDS),
            'gradient_components': list(p.GRADIENT_COMPONENTS),
            'runtime_contract': {'parameter_updates': 0, 'optimizer_step_calls': 0,
                'rollout_model_mode': 'eval', 'cfm_model_mode': 'train_restore_buffers',
                'quality_admission': 'NOT_EVALUATED'},
            'frame_contract': {'fps': 15, 'window_frames': 34, 'stride': 10, 'known_frames': 20,
                'lookahead_frames': 4, 'next_history_slice': [10, 30], 'cold_first_commit': [0, 30],
                'continuation_commit': [20, 30], 'unit_last_window_uses_regular_commit': True,
                'amplitude_block_frames': 10, 'target_relative_frames': [0, 74], 'unknown_future_gt_in_conditions': False},
            'checkpoint': {'path': p.CHECKPOINT, 'sha256': digest, 'complete_adam_required': True, 'expected_adam_step': 1510},
            'sources': [{'clip': clip, 'speaker_id': speaker, 'speaker_zero_based': speaker-1,
                         'source_start_frame15': 100, 'physical_window_starts_frame15': [100, 110, 120, 130, 140],
                         'cache_window_indices': list(range(start, start+5))}
                        for clip, speaker, start in zip(p.CLIPS, (2, 4), (12155, 28776))],
            'source_sha256': sources, 'inputs_path': 'inputs.npz', 'inputs_sha256': p.sha(bundle/'inputs.npz'),
            'semantic_source': {'sem_rep': 'sem', 'cache_id': 'synthetic-train',
                'cache_path': 'train/bvh_rot_cache_len34_stride10',
                'manifest_path': 'train/bvh_rot_cache_len34_stride10/motion_manifest.json',
                'manifest_sha256': '1'*64,
                'target_mel_speaker_match_E149': True, 'overlap_exact': True,
                'rows': [{'source_index': ci, 'window_index': wi, 'cache_index': base+wi,
                          'row_sha256': '0'*64,
                          'sem_float32_sha256': hashlib.sha256(packed['sem'][ci, wi].tobytes()).hexdigest()}
                         for ci, base in enumerate((12155, 28776)) for wi in range(5)]},
            'provenance_sha256': {'train/bvh_rot_cache_len34_stride10/motion_manifest.json': '1'*64},
            'local_config_bundle_path': 'local_config.json', 'local_config': {'sha256': p.sha(bundle/'local_config.json')},
            'statistics': {'axis_angle_stats_id': stats_id, 'aa_std_floor': .01, 'face_std_floor': None,
                           'bundled_files': {path.relative_to(bundle).as_posix(): p.sha(path) for path in stats.rglob('*') if path.is_file()}},
            'input_shapes': {key: list(value.shape) for key, value in packed.items()},
            'input_dtypes': {key: str(value.dtype) for key, value in packed.items()}}
        self.save_protocol_fixture(bundle, protocol)
        return bundle, protocol, digest

    @staticmethod
    def save_protocol_fixture(bundle, protocol):
        (bundle/'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
        (bundle/'protocol.sha256').write_text(p.sha(bundle/'protocol.json')+'  protocol.json\n')

    def test_frozen_bundle_validate_only_succeeds_and_detects_code_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); bundle, protocol, digest = self.make_frozen_fixture(root)
            with mock.patch.object(p, 'E9_SHA256', digest):
                actual, inputs = p.validate_protocol(bundle/'protocol.json', root=root)
                self.assertEqual(actual, protocol)
                self.assertEqual(inputs, bundle/'inputs.npz')
                (root/p.REQUIRED_NEW_SOURCES[0]).write_text('# changed\n')
                with self.assertRaisesRegex(ValueError, 'Runtime source changed'):
                    p.validate_protocol(bundle/'protocol.json', root=root)

    def test_frozen_semantics_reject_even_with_recomputed_document_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); bundle, original, digest = self.make_frozen_fixture(root)
            with mock.patch.object(p, 'E9_SHA256', digest):
                for mutate in (lambda x: x['cases'].pop(),
                               lambda x: x['budget'].update(rk4_steps=8),
                               lambda x: x['frame_contract'].update(next_history_slice=[14, 34]),
                               lambda x: x['semantic_source']['rows'].pop(),
                               lambda x: x['semantic_source'].update(sem_rep=None),
                               lambda x: x['runtime_contract'].update(cfm_model_mode='eval'),
                               lambda x: x['runtime_contract'].update(parameter_updates=1)):
                    altered = copy.deepcopy(original); mutate(altered); self.save_protocol_fixture(bundle, altered)
                    with self.assertRaises(ValueError): p.validate_protocol(bundle/'protocol.json', root=root)

    def test_packed_inputs_corruption_and_checkpoint_drift_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); bundle, protocol, digest = self.make_frozen_fixture(root)
            with mock.patch.object(p, 'E9_SHA256', digest):
                saved = (bundle/'inputs.npz').read_bytes()
                (bundle/'inputs.npz').write_bytes(saved+b'changed')
                with self.assertRaisesRegex(ValueError, 'Packed inputs SHA256 mismatch'):
                    p.validate_protocol(bundle/'protocol.json', root=root)
                (bundle/'inputs.npz').write_bytes(saved)
                (root/p.CHECKPOINT).write_bytes(b'other checkpoint')
                with self.assertRaisesRegex(ValueError, 'Checkpoint bytes differ'):
                    p.validate_protocol(bundle/'protocol.json', root=root)


if __name__ == '__main__': unittest.main()
