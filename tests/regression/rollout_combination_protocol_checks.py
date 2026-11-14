"""Synthetic filesystem contracts; no checkpoint deserialization or CUDA."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from assets import prepare_v5_rollout_combination as p
from assets import prepare_v5_rollout_stage0 as oldprep


class RolloutCombinationProtocolTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.oldpath = self.root / p.ORIGINAL_PATH
        self.oldpath.parent.mkdir(parents=True)
        self.out = self.root / p.OUT
        for rel in set((*oldprep.REQUIRED_NEW_SOURCES, *p.REQUIRED_SOURCES, 'runner.py')):
            source = self.root / rel
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('# synthetic source ' + rel, encoding='utf-8')
        checkpoint = self.root / p.CHECKPOINT_PATH
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'opaque synthetic checkpoint never deserialized')
        self.patch('CHECKPOINT_SHA256', p.sha(checkpoint))
        bank = {key: np.zeros(shape, dtype=np.int64 if key == 'speaker' else np.float32)
                for key, shape in p.SHAPES.items()}
        bank['speaker'][0] = 1
        bank['speaker'][1] = 3
        bank['aa_std'][:] = bank['face_std'][:] = 1
        parent = self.oldpath.parent
        np.savez_compressed(parent / 'inputs.npz', **bank)
        self.patch('INPUTS_SHA256', p.sha(parent / 'inputs.npz'))
        for key, rel in [('aa_mean', 'axis_angle_mean.npy'), ('aa_std', 'axis_angle_std.npy'),
                         ('face_mean', 'facial52/json_mean.npy'), ('face_std', 'facial52/json_std.npy')]:
            target = parent / 'statistics' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, bank[key], allow_pickle=False)
        manifest = {'axis_angle_convention': 'principal', 'files': {
            name: p.sha(parent / 'statistics' / name) for name in ('axis_angle_mean.npy', 'axis_angle_std.npy')}}
        (parent / 'statistics/axis_angle_stats_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        (parent / 'local_config.json').write_text(json.dumps({'axis_angle_stats_id': identity}), encoding='utf-8')
        self.patch('CONFIG_SHA256', p.sha(parent / 'local_config.json'))
        self.old = {'checkpoint': p.checkpoint_binding(), 'inputs_sha256': p.INPUTS_SHA256,
                    'local_config': {'sha256': p.CONFIG_SHA256}, 'statistics': {
                        'axis_angle_stats_id': identity,
                        'bundled_files': {rel: p.sha(parent / rel) for rel in p.STAT_FILES}},
                    'joint_names': ['joint' + str(i) for i in range(47)],
                    'input_shapes': {k: list(v) for k, v in p.SHAPES.items()},
                    'input_dtypes': {k: str(v.dtype) for k, v in bank.items()},
                    'frame_contract': {'synthetic': True}, 'cfm_contract': {'synthetic': True},
                    'semantic_source': {'rows': [{'source_index': ci, 'window_index': wi, 'cache_index': base + wi,
                        'sem_float32_sha256': hashlib.sha256(bank['sem'][ci, wi].tobytes()).hexdigest()}
                         for ci, base in enumerate((12155, 28776)) for wi in range(5)]}}
        self.oldpath.write_text(json.dumps(self.old), encoding='utf-8')
        self.patch('ORIGINAL_SHA256', p.sha(self.oldpath))

    def patch(self, name, value):
        context = mock.patch.object(p, name, value)
        context.start()
        self.addCleanup(context.stop)

    def freeze(self):
        p.freeze(root=self.root, out=self.out)
        return self.out / 'protocol.json'

    def rewrite(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')
        (path.parent / 'protocol.sha256').write_text(p.sha(path) + '  protocol.json\n', encoding='ascii')

    def test_freeze_copies_materials_and_validates_fresh_code(self):
        with mock.patch.object(oldprep, 'validate_protocol', side_effect=AssertionError('old validator forbidden')):
            path = self.freeze()
            proto, inputs, config, statistics = p.validate_protocol(path, root=self.root)
        self.assertEqual(inputs, self.out / 'inputs.npz')
        self.assertEqual(config, self.out / 'local_config.json')
        self.assertEqual(statistics, self.out / 'statistics')
        self.assertEqual(proto['cases'], p.selected_cases())
        self.assertEqual(proto['counts']['cold_start']['total_field_calls'], 9600)
        self.assertEqual(proto['counts']['self_history']['total_field_calls'], 10200)
        self.assertEqual(proto['budget']['max_field_calls'], 19800)
        self.assertNotIn('source_sha256', proto)

    def test_small_envelope_never_hashes_checkpoint(self):
        path = self.freeze()
        (self.root / p.CHECKPOINT_PATH).unlink()
        self.assertEqual(p.load_envelope(path)['experiment'], 'E-161')

    def test_relaxed_rehashed_contract_rejected(self):
        path = self.freeze()
        original = p.read(path)
        mutations = [lambda x: x['budget'].update(case_wall_time_seconds=1801),
                     lambda x: x['budget'].update(workers=2),
                     lambda x: x['budget'].update(cpu_gradient_storage_bytes=9 * 2**30),
                     lambda x: x['cases'][0].update(seed=244123),
                     lambda x: x['comparison_contract'].update(atol=.01),
                     lambda x: x['runtime_contract'].update(training_authorized=True),
                     lambda x: x['runtime_contract'].update(fresh_independent_eight_endpoint_vjps=False),
                     lambda x: x['counts']['cold_start'].update(fresh_reference=6400),
                     lambda x: x.update(optimizer_updates=True),
                     lambda x: x['source_bindings'].pop(p.REQUIRED_SOURCES[0])]
        for mutation in mutations:
            changed = copy.deepcopy(original)
            mutation(changed)
            self.rewrite(path, changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                p.load_envelope(path)

    def test_current_changed_and_added_source_rejected(self):
        path = self.freeze()
        source = self.root / 'runner.py'
        old = source.read_bytes()
        source.write_bytes(old + b'\n# E159 modification')
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            p.validate_protocol(path, root=self.root)
        source.write_bytes(old)
        extra = self.root / 'utils/new_unbound.py'
        extra.write_text('# unbound', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            p.validate_protocol(path, root=self.root)

    def test_material_and_checkpoint_tamper_rejected(self):
        path = self.freeze()
        (self.out / 'inputs.npz').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'input/config digest'):
            p.validate_protocol(path, root=self.root)

    def test_existing_and_outside_output_refused(self):
        self.out.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Preserve existing'):
            p.freeze(root=self.root, out=self.out)
        with self.assertRaisesRegex(ValueError, 'inside repository'):
            p.freeze(root=self.root, out=self.root.parent / 'outside')

    def test_duplicate_json_keys_and_nonfinite_fail_closed(self):
        bad = self.root / 'bad.json'
        for value in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            bad.write_text(value, encoding='utf-8')
            with self.assertRaises(ValueError):
                p.read(bad)

    def test_path_escape_and_symlink_rejected(self):
        for rel in ('../x', '/x', 'C:/x', 'a\\b', 'a//b', './x'):
            with self.subTest(path=rel), self.assertRaises(ValueError):
                p.confined(self.root, rel)


if __name__ == '__main__':
    unittest.main()
