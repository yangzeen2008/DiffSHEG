"""E162 envelope tamper controls; no model, checkpoint load, or CUDA execution."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from assets import prepare_v5_rollout_combination_diagnostic as p


class DiagnosticProtocolChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.original = p.ROOT / p.BASE_PATH
        self.contract = p.base.load_envelope(self.original)
        original_copy = self.root / p.BASE_PATH
        original_copy.parent.mkdir(parents=True)
        files = ['protocol.json', 'protocol.sha256', self.contract['inputs_path'],
                 self.contract['local_config_bundle_path'], self.contract['provenance']['bundled_path']]
        files.extend(self.contract['statistics']['bundled_files'])
        for rel in files:
            target = original_copy.parent / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.original.parent / rel, target)
        origin = self.root / p.FAILURE_PATH
        origin.parent.mkdir(parents=True)
        shutil.copyfile(p.ROOT / p.FAILURE_PATH, origin)
        for rel in p.REQUIRED_SOURCES:
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('# diagnostic synthetic source: ' + rel, encoding='utf-8')
        def no_checkpoint_validation(path, *, root):
            original = p.base.load_envelope(path)
            return (original, Path(path).parent / 'inputs.npz', Path(path).parent / 'local_config.json',
                    Path(path).parent / 'statistics')
        patcher = mock.patch.object(p.base, 'validate_protocol', side_effect=no_checkpoint_validation)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.output = self.root / p.OUT
        p.freeze(root=self.root)
        self.path = self.output / 'protocol.json'

    def rewrite(self, value):
        self.path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        self.path.with_suffix('.sha256').write_text(p.base.sha(self.path) + '  protocol.json\n', encoding='utf-8')

    def test_original_execution_contract_and_bytes_preserved(self):
        outer, original, original_path = p.read_envelope(self.path)
        self.assertEqual(original, self.contract)
        self.assertEqual(original_path.read_bytes(), self.original.read_bytes())
        self.assertEqual(outer['budget'], p.base.BUDGET)
        self.assertFalse(outer['training_authorized'])
        self.assertIn('GPU_NOT_RUN', outer['execution_state'])
        self.assertEqual(len(original['source_bindings']), 86)
        self.assertEqual(len(outer['additional_source_bindings']), 11)

    def test_small_parent_envelope_never_hashes_checkpoint(self):
        self.assertFalse((self.root / self.contract['checkpoint']['path']).exists())
        self.assertEqual(p.load_envelope(self.path), self.contract)

    def test_rehashed_relaxation_or_execution_claim_rejected(self):
        original = p.base.read(self.path)
        mutations = [lambda x: x['budget'].update(case_wall_time_seconds=1801),
                     lambda x: x['diagnostic_contract'].update(atol=1e-4),
                     lambda x: x['diagnostic_contract'].update(extra_field_calls_or_vjps=1),
                     lambda x: x['diagnostic_contract'].update(export_after_resource_stop=True),
                     lambda x: x.update(training_authorized=True),
                     lambda x: x.update(optimizer_updates=False),
                     lambda x: x.update(automatic_retry_or_extension=True),
                     lambda x: x.update(execution_state='GPU_PASSED'),
                     lambda x: x['base_protocol'].update(path='../protocol.json')]
        for mutation in mutations:
            changed = copy.deepcopy(original)
            mutation(changed)
            self.rewrite(changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                p.read_envelope(self.path)

    def test_original_protocol_tamper_rejected(self):
        original_path = self.output / 'base_e161/protocol.json'
        original_path.write_bytes(original_path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Original E161 protocol bytes'):
            p.read_envelope(self.path)

    def test_failure_archive_size_and_hash_tamper_rejected(self):
        archive = self.output / 'origin_failure.tar'
        old = archive.read_bytes()
        archive.write_bytes(old[:-1])
        with self.assertRaisesRegex(ValueError, 'archive size'):
            p.read_envelope(self.path)
        archive.write_bytes(b'X' + old[1:])
        with self.assertRaisesRegex(ValueError, 'archive differs'):
            p.read_envelope(self.path)

    def test_added_source_tamper_rejected(self):
        (self.root / p.REQUIRED_SOURCES[0]).write_text('# modified', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Diagnostic source bytes differ'):
            p.validate_protocol(self.path, root=self.root)

    def test_bad_digest_and_source_inventory_rejected(self):
        outer = p.base.read(self.path)
        outer['additional_source_bindings'][p.REQUIRED_SOURCES[0]] = 'g' * 64
        self.rewrite(outer)
        with self.assertRaisesRegex(ValueError, 'source digest'):
            p.read_envelope(self.path)
        outer['additional_source_bindings'].pop(p.REQUIRED_SOURCES[0])
        self.rewrite(outer)
        with self.assertRaisesRegex(ValueError, 'source inventory'):
            p.read_envelope(self.path)

    def test_bounded_json_and_sidecar(self):
        old = self.path.read_bytes()
        self.path.write_bytes(b' ' * ((256 << 10) + 1))
        with self.assertRaisesRegex(ValueError, 'bounded'):
            p.read_envelope(self.path)
        self.path.write_bytes(old)
        self.path.with_suffix('.sha256').write_bytes(b'x' * 129)
        with self.assertRaisesRegex(ValueError, 'sidecar'):
            p.read_envelope(self.path)

    def test_exclusive_freeze_preserves_old_and_refuses_outside(self):
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            p.freeze(root=self.root)
        self.assertEqual(self.path.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, 'inside repository'):
            p.freeze(root=self.root, output=self.root.parent / 'outside_e162')

    def test_duplicate_keys_and_nonfinite_rejected(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            self.path.write_text(text, encoding='utf-8')
            self.path.with_suffix('.sha256').write_text(p.base.sha(self.path) + '  protocol.json\n', encoding='utf-8')
            with self.subTest(text=text), self.assertRaises(ValueError):
                p.read_envelope(self.path)


if __name__ == '__main__':
    unittest.main()
