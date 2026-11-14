"""New real opened-data adapter checks, with no model/metric/training calls."""
from pathlib import Path
import builtins
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import c010_arm_opened_bank_adapter as adapter
from utils import c010_arm_screen_gate as gate


class OpenedAdapterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = ROOT/sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith('logs/') else ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3'
        cls.generation = cls.package/'generation'
        cls.manifest = json.loads((cls.generation/'manifest_v1.json').read_text('utf8'))
        cls.scoring = json.loads((cls.package/'scoring/manifest_v1.json').read_text('utf8'))
        cls.plan = gate.load_protocol()

    def test_fixed_source_order_and_seed_counts(self):
        rows = self.plan['data']['train']+self.plan['data']['development']
        self.assertEqual([r['clip'] for r in rows], [r['clip'] for r in self.manifest['chains']])
        self.assertEqual(len(self.scoring['cases']), 20)
        self.assertEqual(len([r for r in self.scoring['cases'] if r['role'] == 'exposed_development_screen']), 16)
        self.assertEqual(len({i for row in rows for i in row['window_indices']}), 48)

    def test_generation_loader_never_opens_scoring_or_original_bank(self):
        # Imports are complete before this guard. Permit only one generation
        # manifest and feature files; any GT/stat/BVH/cache open fails the test.
        allowed = {(self.generation/'manifest_v1.json').resolve()} | {
            (self.generation/r['features']['path']).resolve() for r in self.manifest['chains']}
        opened = set()
        original = builtins.open
        path_open = Path.open
        def check(file, mode='r'):
            if isinstance(file, (str, bytes, Path)):
                value = Path(file).resolve()
                self.assertIn(value, allowed)
                self.assertNotIn('w', mode)
                opened.add(value)
        def guarded(file, mode='r', *args, **kwargs):
            check(file, mode)
            return original(file, mode, *args, **kwargs)
        def guarded_path(path, mode='r', *args, **kwargs):
            check(path, mode)
            return path_open(path, mode, *args, **kwargs)
        with patch('builtins.open', guarded), patch.object(Path, 'open', guarded_path):
            for row in self.manifest['chains']:
                windows, identity = adapter.load_feature_windows(self.generation, row['clip'], row['noise_seeds'][0])
                self.assertEqual(identity['window_indices'], row['window_indices'])
                self.assertEqual(len(windows), 4)
                for window in windows:
                    self.assertEqual(set(window), {'audio_emb', 'person_id', 'length', 'add_cond', 'pe_type'})
                    self.assertEqual(window['audio_emb'].shape, (1, 34, 128))
                    self.assertEqual(window['add_cond']['pretrain_aud_feat'].shape, (1, 34, 1024))
                    self.assertEqual(window['person_id'].argmax().item(), row['speaker_bank_value'])
                    self.assertEqual(window['length'].dtype, torch.int64)
        self.assertEqual(opened, allowed)
        self.assertFalse(torch.cuda.is_initialized())

    def test_labels_exact_schema_distinct_skeletons_and_60frames(self):
        skeletons = {}
        for row in self.scoring['cases']:
            path = self.package/'scoring'/row['path']
            adapter.bound(path, row)
            label = json.loads(path.read_text('utf8'))
            self.assertEqual(set(label), {'schema', 'origin', 'identity', 'target', 'statistics', 'source'})
            self.assertEqual(label['identity'], row['identity'])
            self.assertEqual(np.asarray(label['target']).shape, (60, 192))
            self.assertEqual(set(label['statistics']), set(adapter.STATS))
            skeletons[row['identity']['clip']] = label['source']
        self.assertEqual(len(skeletons), 12)
        self.assertEqual(len(self.scoring['sources']), 12)
        self.assertTrue(all(r['bvh_header']['motion_rows_read'] == 0 for r in self.scoring['sources']))
        # Reject a one-skeleton-for-everyone implementation without asserting
        # that every clip's bone dimensions must necessarily be unique.
        offsets = {json.dumps(s['nodes'], sort_keys=True) for s in skeletons.values()}
        self.assertGreater(len(offsets), 1)

    def test_wrong_seed_rejected_before_any_feature_read(self):
        row = self.manifest['chains'][4]
        with patch.object(adapter, 'bound', side_effect=AssertionError('must stop before feature read')):
            with self.assertRaisesRegex(gate.EvidenceError, 'source/seed'):
                adapter.load_feature_windows(self.generation, row['clip'], 999999)

    def test_tampered_bytes_rejected(self):
        row = self.manifest['chains'][4]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            adapter.save(folder/'manifest_v1.json', self.manifest)
            original = self.generation/row['features']['path']
            (folder/original.name).write_bytes(original.read_bytes()+b'changed')
            with self.assertRaisesRegex(gate.EvidenceError, 'Bound input changed'):
                adapter.load_feature_windows(folder, row['clip'], row['noise_seeds'][0])

    def test_rehashed_GT_member_still_rejected(self):
        manifest = json.loads(json.dumps(self.manifest))
        row = manifest['chains'][4]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder/row['features']['path']
            with np.load(self.generation/row['features']['path'], allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            arrays['target'] = np.zeros((60, 192), dtype=np.float32)
            np.savez(path, **arrays)
            row['features'].update(adapter.binding(path))
            adapter.save(folder/'manifest_v1.json', manifest)
            with self.assertRaisesRegex(gate.EvidenceError, 'Exact bank member schema'):
                adapter.load_feature_windows(folder, row['clip'], row['noise_seeds'][0])

    def test_rehashed_wrong_person_and_path_escape_rejected(self):
        manifest = json.loads(json.dumps(self.manifest))
        row = manifest['chains'][4]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder/row['features']['path']
            with np.load(self.generation/row['features']['path'], allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            arrays['person_id'] = np.roll(arrays['person_id'], 1, axis=-1)
            np.savez(path, **arrays)
            row['features'].update(adapter.binding(path))
            adapter.save(folder/'manifest_v1.json', manifest)
            with self.assertRaisesRegex(gate.EvidenceError, 'identity mismatch'):
                adapter.load_feature_windows(folder, row['clip'], row['noise_seeds'][0])
            row['features']['path'] = '../scoring/label.npz'
            (folder/'manifest_v1.json').unlink()
            adapter.save(folder/'manifest_v1.json', manifest)
            with self.assertRaisesRegex(gate.EvidenceError, 'inside generation folder'):
                adapter.load_feature_windows(folder, row['clip'], row['noise_seeds'][0])


if __name__ == '__main__':
    # An optional package path is consumed by setUpClass, not unittest argv.
    unittest.main(argv=[sys.argv[0]], verbosity=2)
