"""E163 protocol tamper controls with no checkpoint deserialization or CUDA."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from assets import prepare_v5_rollout_component_diagnostic as p


class ComponentProtocolChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        shutil.copytree(p.ROOT / p.BASE_PATH, self.root / p.BASE_PATH)
        self.source = self.root / p.BASE_PATH / 'protocol.json'
        self.original = p.inherited.read_envelope(self.source)[1]
        for relative in p.contract.NEW_SOURCE_PATHS:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('# test source ' + relative, encoding='utf-8')
        for relative, _ in p.ORIGINS.values():
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p.ROOT / relative, target)
        def model_free_validation(path, *, root):
            original = p.inherited.read_envelope(path)[1]
            return original, Path(path).parent / 'inputs.npz', Path(path).parent / 'local_config.json', Path(path).parent / 'statistics'
        patcher = mock.patch.object(p.inherited, 'validate_protocol', side_effect=model_free_validation)
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.source.parent / 'unexpected_checkpoint.tar').write_bytes(b'not a permitted material')
        self.result = p.freeze(root=self.root)
        self.path = Path(self.result['protocol'])

    def rewrite(self, value):
        self.path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
        self.path.with_suffix('.sha256').write_text(p.sha(self.path) + '  protocol.json\n', encoding='utf-8')

    def test_fresh_cold_contract_preserves_frozen_parent_and_budget(self):
        envelope, execution, parent = p.read_envelope(self.path)
        self.assertEqual(parent.read_bytes(), self.source.read_bytes())
        expected = copy.deepcopy(self.original)
        expected.update(cases=[p.contract.CASE], budget=p.contract.EXECUTION_BUDGET)
        self.assertEqual(execution, expected)
        self.assertEqual(len(envelope['additional_source_bindings']), 13)
        self.assertFalse((self.path.parent / 'base_e162/unexpected_checkpoint.tar').exists())
        self.assertFalse((self.root / execution['checkpoint']['path']).exists())
        self.assertEqual(self.result['status'], 'CPU_PREPARED_REAL_GPU_NOT_RUN')

    def test_resealed_semantic_relaxation_and_false_integer_rejected(self):
        baseline = p.read(self.path)
        mutations = [lambda x: x.update(optimizer_updates=False),
                     lambda x: x.update(training_authorized=0),
                     lambda x: x.update(automatic_retry_or_extension=True),
                     lambda x: x['budget'].update(max_cases=True),
                     lambda x: x['budget'].update(case_wall_time_seconds=1801),
                     lambda x: x['budget'].update(aggregate_wall_time_seconds=3600),
                     lambda x: x['evidence_contract'].update(export_max_bytes=9 << 30),
                     lambda x: x.update(status='GPU_PASSED'),
                     lambda x: x['base_diagnostic_protocol'].update(path='../protocol.json')]
        for mutation in mutations:
            changed = copy.deepcopy(baseline)
            mutation(changed)
            self.rewrite(changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                p.read_envelope(self.path)

    def test_missing_or_wrong_sidecar_rejected(self):
        sidecar = self.path.with_suffix('.sha256')
        sidecar.unlink()
        with self.assertRaisesRegex(ValueError, 'sidecar'):
            p.read_envelope(self.path)
        sidecar.write_text('0' * 64 + '  protocol.json\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            p.read_envelope(self.path)

    def test_duplicate_and_overflow_json_rejected(self):
        for content in ('{"optimizer_updates":0,"optimizer_updates":0}', '{"metadata":1e999}', '{"metadata":NaN}'):
            self.path.write_text(content, encoding='utf-8')
            self.path.with_suffix('.sha256').write_text(p.sha(self.path) + '  protocol.json\n', encoding='utf-8')
            with self.subTest(content=content), self.assertRaises(ValueError):
                p.read_envelope(self.path)

    def test_old_protocol_or_origin_byte_tamper_rejected(self):
        parent = self.path.parent / 'base_e162/protocol.json'
        original = parent.read_bytes()
        parent.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError, 'Frozen E162'):
            p.read_envelope(self.path)
        parent.write_bytes(original)
        origin = self.path.parent / 'origin_e162/posthoc_analysis.json'
        origin.write_bytes(origin.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Origin evidence'):
            p.read_envelope(self.path)

    def test_source_inventory_and_source_bytes_rejected(self):
        envelope = p.read(self.path)
        changed = copy.deepcopy(envelope)
        changed['additional_source_bindings'].pop(p.contract.NEW_SOURCE_PATHS[0])
        self.rewrite(changed)
        with self.assertRaises(ValueError):
            p.read_envelope(self.path)
        self.rewrite(envelope)
        (self.root / p.contract.NEW_SOURCE_PATHS[0]).write_text('# changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'New source changed'):
            p.validate_protocol(self.path, root=self.root)

    def test_existing_destination_never_overwritten(self):
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            p.freeze(root=self.root)
        self.assertEqual(before, self.path.read_bytes())


if __name__ == '__main__':
    unittest.main()
