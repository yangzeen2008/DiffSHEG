"""Synthetic E157 protocol negatives; no model/checkpoint deserialization."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[2] / 'assets/prepare_v5_rollout_fullcase.py'
spec = importlib.util.spec_from_file_location('fullcase_preparation', MODULE_PATH)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class RolloutFullcaseProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / p.OUT
        self.original = self.root / p.ORIGINAL_PATH
        self.original.parent.mkdir(parents=True)
        self.old = {'checkpoint': p.checkpoint_binding(), 'cases': [p.selected_case()]}
        self.inputs = self.original.parent / 'inputs.npz'
        self.inputs.write_bytes(b'synthetic input archive; delegated input validator is mocked')
        self.patch('INPUTS_SHA256', p.sha(self.inputs))
        self.old['inputs_sha256'] = p.INPUTS_SHA256
        self.original.write_text(json.dumps(self.old), encoding='utf-8')
        self.patch('ORIGINAL_SHA256', p.sha(self.original))
        for relative in p.REQUIRED_SOURCES:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(('synthetic source: ' + relative).encode())
        self.archive = self.root / p.ARCHIVE_DIRECTORY
        self.array = self.archive / (p.REFERENCE_MEMBER + '.npy')
        self.report = self.archive / (p.REFERENCE_MEMBER + '.json')
        self.cold = self.archive / p.REFERENCE_COLD_MEMBER
        self.array.parent.mkdir(parents=True)
        rng = np.random.RandomState(157)
        cold = rng.randn(1, 60, 192).astype(np.float32)
        generated = np.concatenate([cold[:, 30:60], rng.randn(1, 10, 192).astype(np.float32)], axis=1)
        np.save(self.array, generated, allow_pickle=False)
        np.save(self.cold, cold, allow_pickle=False)
        self.report.write_text(json.dumps({
            'case': p.selected_case(), 'protocol_sha256': p.ORIGINAL_SHA256,
            'optimizer_updates': 0, 'state_unchanged': True,
            'quality_admission': 'NOT_EVALUATED', 'parity_max_abs_by_window': [0., 0., 0., 0.],
            'window_seeds': [144123, 144124, 144125, 144126, 144127],
        }), encoding='utf-8')
        self.patch('REFERENCE_ARRAY_SHA256', p.sha(self.array))
        self.patch('REFERENCE_REPORT_SHA256', p.sha(self.report))
        self.patch('REFERENCE_COLD_SHA256', p.sha(self.cold))
        self.manifest = self.root / p.ARCHIVE_MANIFEST
        self.write_manifest()
        self.validator = self.patch('original_validator', mock.Mock(return_value=(self.old, self.inputs)))

    def patch(self, name, value):
        patcher = mock.patch.object(p, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def write_manifest(self):
        self.manifest.write_text(json.dumps({
            'files': {
                p.ORIGINAL_PATH: {'sha256': p.ORIGINAL_SHA256, 'bytes': self.original.stat().st_size},
                p.REFERENCE_MEMBER + '.npy': {'sha256': p.REFERENCE_ARRAY_SHA256, 'bytes': self.array.stat().st_size},
                p.REFERENCE_MEMBER + '.json': {'sha256': p.REFERENCE_REPORT_SHA256, 'bytes': self.report.stat().st_size},
                p.REFERENCE_COLD_MEMBER: {'sha256': p.REFERENCE_COLD_SHA256, 'bytes': self.cold.stat().st_size},
            }, 'inputs_sha256_after': p.INPUTS_SHA256,
            'checkpoint_sha256_after': p.CHECKPOINT_SHA256,
            'source_files_unchanged': 68, 'bundle_files_unchanged': 7,
        }), encoding='utf-8')

    def frozen(self):
        p.freeze(self.root, self.out)
        return self.out / 'protocol.json'

    def rewrite(self, path, document):
        path.write_text(json.dumps(document), encoding='utf-8')
        (path.parent / 'protocol.sha256').write_text(p.sha(path) + '  protocol.json\n', encoding='ascii')

    def test_freeze_and_validate_bind_original_runtime_and_both_references(self):
        result = p.freeze(self.root, self.out)
        self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
        proto, old, inputs, reference = p.validate_protocol(self.out / 'protocol.json', root=self.root)
        self.assertIs(old, self.old)
        self.assertEqual(inputs, self.inputs)
        self.assertEqual(reference, self.out / 'reference.npy')
        self.assertEqual(proto['cases'], [p.selected_case()])
        self.assertEqual(proto['budget']['wall_time_seconds'], 1800)
        self.assertEqual(proto['budget']['max_field_calls'], 9000)
        self.assertEqual(set(proto['source_sha256']), set(p.REQUIRED_SOURCES))
        self.assertEqual((self.out / 'reference.npy').read_bytes(), self.array.read_bytes())
        self.assertEqual((self.out / 'reference_cold.npy').read_bytes(), self.cold.read_bytes())
        self.assertEqual((self.out / 'reference_report.json').read_bytes(), self.report.read_bytes())
        self.assertEqual(self.validator.call_count, 2)

    def test_small_envelope_never_invokes_full_validator_or_reads_weights(self):
        path = self.frozen()
        self.validator.reset_mock()
        # Even missing original sources/checkpoints are not touched by envelope.
        self.original.unlink()
        seen = []
        sha = p.sha
        def tracked(file):
            seen.append(Path(file))
            return sha(file)
        with mock.patch.object(p, 'sha', side_effect=tracked):
            result = p.load_envelope(path)
        self.assertEqual(result['optimizer_updates'], 0)
        self.assertEqual(seen, [path])
        self.validator.assert_not_called()

    def test_rehashed_case_budget_training_or_execution_changes_are_rejected(self):
        path = self.frozen()
        original = p.read(path)
        mutations = [
            lambda x: x['budget'].update(wall_time_seconds=1801),
            lambda x: x['budget'].update(max_field_calls=9001),
            lambda x: x['budget'].update(workers=2),
            lambda x: x['budget'].update(cuda_allocated_bytes=64 * 2**30),
            lambda x: x['case'].update(seed=244123),
            lambda x: x['case'].update(mode='cold_start'),
            lambda x: x['cases'].append(p.selected_case()),
            lambda x: x.update(training_authorized=True),
            lambda x: x.update(optimizer_updates=1),
            lambda x: x['runtime_contract'].update(endpoint_parameter_vjps=False),
            lambda x: x['runtime_contract'].update(ordinary_checkpoint_window_max_absolute_error=.1),
            lambda x: x['runtime_contract'].update(automatic_retry_or_extension=True),
            lambda x: x['counts'].update(endpoint_parameter_vjps=0),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                changed = copy.deepcopy(original)
                mutate(changed)
                self.rewrite(path, changed)
                with self.assertRaises(ValueError):
                    p.load_envelope(path)

    def test_rehashed_reference_retarget_or_dependency_gap_is_rejected(self):
        path = self.frozen()
        original = p.read(path)
        for mutate in (
            lambda x: x['reference'].update(array_path='../escape.npy'),
            lambda x: x['reference'].update(array_sha256='1' * 64),
            lambda x: x['reference'].update(cold_array_sha256='2' * 64),
            lambda x: x['source_sha256'].pop(p.REQUIRED_SOURCES[0]),
            lambda x: x['source_protocol'].update(path='../original.json'),
            lambda x: x['checkpoint'].update(complete_adam_required=False),
            lambda x: x.update(unexpected_training_plan={'updates': 1}),
        ):
            changed = copy.deepcopy(original)
            mutate(changed)
            self.rewrite(path, changed)
            with self.assertRaises(ValueError):
                p.load_envelope(path)

    def test_reference_tamper_rejected_before_output_creation(self):
        self.array.write_bytes(self.array.read_bytes() + b'x')
        with self.assertRaisesRegex(ValueError, 'Archived reference identity'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_manifest_protocol_binding_rejects_before_output_creation(self):
        manifest = p.read(self.manifest)
        manifest['files'][p.ORIGINAL_PATH]['sha256'] = 'a' * 64
        self.manifest.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Archived E154'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_existing_output_refused_before_any_validation(self):
        self.out.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Preserve existing'):
            p.freeze(self.root, self.out)
        self.validator.assert_not_called()

    def test_changed_runtime_dependency_and_copied_reference_fail_full_validation(self):
        path = self.frozen()
        source = self.root / p.REQUIRED_SOURCES[0]
        previous = source.read_bytes()
        source.write_bytes(previous + b' altered')
        with self.assertRaisesRegex(ValueError, 'runtime source changed'):
            p.validate_protocol(path, root=self.root)
        source.write_bytes(previous)
        copied = self.out / 'reference_cold.npy'
        copied.write_bytes(copied.read_bytes() + b'x')
        with self.assertRaisesRegex(ValueError, 'Archived reference identity'):
            p.validate_protocol(path, root=self.root)

    def test_original_validator_failure_propagates_without_creating_bundle(self):
        self.validator.side_effect = ValueError('E9 source or complete input mismatch')
        with self.assertRaisesRegex(ValueError, 'E9 source'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_missing_dependency_does_not_create_partial_bundle(self):
        (self.root / p.REQUIRED_SOURCES[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_portable_and_output_confinement_reject_escape(self):
        self.assertEqual(p.portable('one/two.json'), 'one/two.json')
        for value in ('', '.', '../secret', '/absolute', 'C:/absolute', 'a\\b', 'a//b', './a', 'a/../b'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                p.portable(value)
        with self.assertRaisesRegex(ValueError, 'inside repository'):
            p.freeze(self.root, self.root.parent / (self.root.name + '-outside'))
        self.validator.assert_not_called()

    def test_malformed_envelope_digest_duplicate_json_and_nonfinite_are_rejected(self):
        path = self.frozen()
        original_text = path.read_text(encoding='utf-8')
        path.write_text(original_text + ' ', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            p.load_envelope(path)
        for text in ('{"schema_version":1,"schema_version":1}', '{"schema_version":NaN}'):
            path.write_text(text, encoding='utf-8')
            (path.parent / 'protocol.sha256').write_text(p.sha(path) + '  protocol.json\n', encoding='ascii')
            with self.assertRaises(ValueError):
                p.load_envelope(path)

    def test_reference_case_semantics_and_physical_overlap_are_checked(self):
        report = p.read(self.report)
        report['case']['seed'] = 123
        self.report.write_text(json.dumps(report), encoding='utf-8')
        self.patch('REFERENCE_REPORT_SHA256', p.sha(self.report))
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'selected-case report'):
            p.validate_reference(self.manifest, self.array, self.report, self.cold)
        report['case'] = p.selected_case()
        self.report.write_text(json.dumps(report), encoding='utf-8')
        self.patch('REFERENCE_REPORT_SHA256', p.sha(self.report))
        cold = np.load(self.cold)
        cold[:, 30, 0] += 1
        np.save(self.cold, cold, allow_pickle=False)
        self.patch('REFERENCE_COLD_SHA256', p.sha(self.cold))
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'same-physical-frame'):
            p.validate_reference(self.manifest, self.array, self.report, self.cold)


    def test_rehashed_comparison_tolerance_or_scope_relaxation_is_rejected(self):
        path = self.frozen()
        original = p.read(path)
        mutations = [
            lambda x: x['comparison_contract']['science_numeric'].update(rtol=1e-4),
            lambda x: x['comparison_contract']['science_numeric'].update(atol=1e-5),
            lambda x: x['comparison_contract']['independent_physical'].update(rtol=1e-3),
            lambda x: x['comparison_contract']['independent_physical'].update(atol_base=1e-4),
            lambda x: x['comparison_contract']['generated_and_entry_history'].update(comparison='allclose'),
            lambda x: x['comparison_contract']['science_fields'].remove('gradients'),
            lambda x: x['comparison_contract']['ownership_reference_fields'].remove('local_gradient_l1'),
            lambda x: x['comparison_contract']['ownership_candidate_additional_fields'].remove('commit_slice'),
            lambda x: x['comparison_contract'].update(distinct_completed_case_coverage_after_success=4),
            lambda x: x['counts'].update(guard_excludes_cfm_diagnostic=False),
            lambda x: x['counts'].update(cfm_batch_size=1),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                changed = copy.deepcopy(original)
                mutate(changed)
                self.rewrite(path, changed)
                with self.assertRaises(ValueError):
                    p.load_envelope(path)

    def test_rehashed_bool_integer_float_schema_confusion_is_rejected(self):
        path = self.frozen()
        original = p.read(path)
        mutations = [
            lambda x: x.update(schema_version=True),
            lambda x: x.update(schema_version=1.0),
            lambda x: x.update(optimizer_updates=False),
            lambda x: x['budget'].update(max_cases=True),
            lambda x: x['budget'].update(wall_time_seconds=1800.0),
            lambda x: x['counts'].update(ownership_probe=False),
            lambda x: x['case'].update(source_index=False),
            lambda x: x['cases'][0].update(speaker_id=2.0),
            lambda x: x['checkpoint'].update(complete_adam_required=1),
            lambda x: x['runtime_contract'].update(history_probe=1),
            lambda x: x['comparison_contract']['generated_and_entry_history'].update(max_absolute_error=0),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                changed = copy.deepcopy(original)
                mutate(changed)
                self.rewrite(path, changed)
                with self.assertRaises(ValueError):
                    p.load_envelope(path)

    def test_fullcase_counts_tolerances_and_dependency_closure_are_predeclared(self):
        path = self.frozen()
        proto = p.load_envelope(path)
        counts = proto['counts']
        self.assertEqual(sum(counts[k] for k in (
            'normal_forward', 'checkpoint_forward', 'ownership_probe',
            'history_probe', 'endpoint_parameter_vjps')), 9000)
        self.assertEqual(counts['gradient_components_total'], 10)
        self.assertEqual(counts['gradient_pairwise_relations'], 45)
        self.assertEqual(counts['endpoint_gradient_components'], 8)
        self.assertIs(counts['guard_excludes_cfm_diagnostic'], True)
        self.assertEqual(counts['cfm_batch_size'], 4)
        self.assertEqual(proto['comparison_contract']['science_numeric'], {'rtol': 1e-6, 'atol': 1e-8})
        self.assertEqual(proto['comparison_contract']['independent_physical']['atol_rule'],
                         '2e-6 * 15**derivative_order')
        for required in ('assets/evaluate_v5_rollout_stage0_optimized.py',
                         'assets/run_v5_rollout_cost_probe.py',
                         'assets/verify_v5_rollout_stage0_results.py'):
            self.assertIn(required, proto['source_sha256'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
