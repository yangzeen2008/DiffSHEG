"""CPU-only E158 contract/failure checks; model deserialization is never used.

The pinned historical small artifacts serve as immutable operational fixtures.
The expensive E154 checkpoint/input validator is mocked and tested separately.
"""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('tail_preparation', ROOT / 'assets/prepare_v5_rollout_tail.py')
p = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)


class RolloutTailProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / p.OUT
        for relative in (*p.PRIOR_ARTIFACT_SHA256, p.ORIGINAL_PATH, *p.PRIOR_RUNTIME_SHA256):
            source, destination = ROOT / relative, self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        for relative in p.REQUIRED_SOURCES:
            if relative not in p.PRIOR_RUNTIME_SHA256:
                destination = self.root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('synthetic new runtime: ' + relative, encoding='utf-8')
        self.original = self.root / p.ORIGINAL_PATH
        self.old = p.read(self.original)
        self.inputs = self.root / p.INPUTS_PATH
        self.inputs.write_bytes(b'synthetic inputs; E154 validator is independently tested')
        patcher = mock.patch.object(p, 'original_validator', return_value=(self.old, self.inputs))
        self.validator = patcher.start()
        self.addCleanup(patcher.stop)

    def freeze(self):
        p.freeze(self.root, self.out)
        return self.out / 'protocol.json'

    def rewrite(self, path, protocol):
        path.write_text(json.dumps(protocol), encoding='utf-8')
        (path.parent / 'protocol.sha256').write_text(p.sha(path) + '  protocol.json\n', encoding='ascii')

    def test_freeze_binds_exact_remaining_order_budgets_and_complete_dependency_closure(self):
        result = p.freeze(self.root, self.out)
        protocol, old, inputs = p.validate_protocol(self.out / 'protocol.json', root=self.root)
        self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
        self.assertIs(old, self.old)
        self.assertEqual(inputs, self.inputs)
        self.assertEqual(protocol['cases'], old['cases'][3:])
        self.assertEqual([case['mode'] for case in protocol['cases']],
                         ['self_history', 'cold_start', 'self_history', 'cold_start', 'self_history'])
        self.assertEqual(protocol['budget']['wall_time_seconds'], 7200)
        self.assertEqual(protocol['budget']['case_wall_time_seconds'], 1800)
        self.assertEqual(protocol['budget']['start_next_case_min_remaining_seconds'], 1800)
        self.assertEqual(protocol['budget']['max_field_calls'], 44200)
        self.assertEqual(set(protocol['source_sha256']), set(p.REQUIRED_SOURCES))
        self.assertEqual(len(protocol['source_sha256']), 12)
        self.assertEqual(protocol['prior_artifacts'], p.PRIOR_ARTIFACT_SHA256)
        self.assertEqual(set(item.name for item in self.out.iterdir()), {'protocol.json', 'protocol.sha256'})
        self.assertEqual(self.validator.call_count, 2)

    def test_envelope_reads_only_its_own_small_bytes(self):
        path = self.freeze()
        self.validator.reset_mock()
        self.original.unlink()
        (self.root / p.BRIDGE_PATH).unlink()
        seen = []
        original_sha = p.sha
        def tracked(file):
            seen.append(Path(file))
            return original_sha(file)
        with mock.patch.object(p, 'sha', side_effect=tracked), mock.patch.object(p, 'validate_prior_artifacts') as prior:
            self.assertEqual(p.load_envelope(path)['cases'], p.selected_cases())
        self.assertEqual(seen, [path])
        self.validator.assert_not_called()
        prior.assert_not_called()

    def test_rehashed_budget_or_worker_expansion_is_rejected(self):
        path = self.freeze()
        original = p.read(path)
        mutations = [lambda x: x['budget'].update(wall_time_seconds=7201),
            lambda x: x['budget'].update(case_wall_time_seconds=1801),
            lambda x: x['budget'].update(start_next_case_min_remaining_seconds=1799),
            lambda x: x['budget'].update(workers=2), lambda x: x['budget'].update(max_cases=6),
            lambda x: x['budget'].update(max_field_calls=44201),
            lambda x: x['budget']['case_max_field_calls'].update(cold_start=9000),
            lambda x: x['budget'].update(host_rss_bytes=64 * 2**30),
            lambda x: x['budget'].update(cuda_allocated_bytes=64 * 2**30),
            lambda x: x['budget'].update(cpu_gradient_storage_bytes=16 * 2**30),
            lambda x: x['budget'].update(min_cuda_free_bytes=16 * 2**30)]
        self.reject_mutations(path, original, mutations)

    def reject_mutations(self, path, original, mutations):
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                altered = copy.deepcopy(original)
                mutate(altered)
                self.rewrite(path, altered)
                with self.assertRaises(ValueError):
                    p.load_envelope(path)

    def test_rehashed_case_selection_reorder_or_source_change_is_rejected(self):
        path = self.freeze()
        original = p.read(path)
        self.reject_mutations(path, original, [
            lambda x: x['cases'].reverse(), lambda x: x['cases'].pop(),
            lambda x: x['cases'].append(x['cases'][0]),
            lambda x: x['cases'][0].update(seed=144123),
            lambda x: x['cases'][0].update(mode='cold_start'),
            lambda x: x['cases'][1].update(source_index=0),
            lambda x: x['cases'][0].update(window_indices=[0, 1, 2, 3]),
            lambda x: x['source_protocol'].update(sha256='a' * 64),
            lambda x: x['bridge_protocol'].update(path='../protocol.json'),
            lambda x: x.update(inputs_sha256='b' * 64),
            lambda x: x['prior_artifacts'].update({next(iter(p.PRIOR_ARTIFACT_SHA256)): 'c' * 64}),
            lambda x: x['prior_artifacts'].pop(next(iter(p.PRIOR_ARTIFACT_SHA256))),
            lambda x: x['source_sha256'].update({next(iter(p.PRIOR_RUNTIME_SHA256)): 'd' * 64}),
            lambda x: x['source_sha256'].pop(p.REQUIRED_SOURCES[0]),
            lambda x: x['source_sha256'].update({'assets/other.py': 'e' * 64})])

    def test_rehashed_runtime_training_tolerances_or_false_coverage_is_rejected(self):
        path = self.freeze()
        original = p.read(path)
        self.reject_mutations(path, original, [
            lambda x: x.update(training_authorized=True), lambda x: x.update(optimizer_updates=1),
            lambda x: x['runtime_contract'].update(automatic_retry_or_extension=True),
            lambda x: x['runtime_contract'].update(stop_on_any_failure=False),
            lambda x: x['runtime_contract'].update(resume_partial_run=True),
            lambda x: x['runtime_contract'].update(ordinary_checkpoint_window_max_absolute_error=.1),
            lambda x: x['comparison_contract']['independent_physical'].update(rtol=1e-3),
            lambda x: x['comparison_contract']['independent_physical'].update(atol_base=1e-4),
            lambda x: x['comparison_contract']['bridge_science_numeric'].update(atol=1e-5),
            lambda x: x['comparison_contract']['saved_entry_history'].update(comparison='allclose'),
            lambda x: x['comparison_contract'].update(single_run_eight_case_completion=True),
            lambda x: x['comparison_contract'].update(bridge_adds_distinct_cases=1),
            lambda x: x['prior_coverage'].update(distinct_cases=4),
            lambda x: x['counts'].update(guard_excludes_cfm_diagnostic=False),
            lambda x: x['counts'].update(cfm_batch_size=1),
            lambda x: x['counts'].update(cfm_forward_calls_outside_guard=0),
            lambda x: x['counts'].update(gradient_components_per_case=8)])

    def test_exact_schema_rejects_bool_integer_and_float_substitution(self):
        path = self.freeze()
        original = p.read(path)
        self.reject_mutations(path, original, [
            lambda x: x.update(schema_version=True), lambda x: x.update(schema_version=1.0),
            lambda x: x.update(optimizer_updates=False),
            lambda x: x['cases'][0].update(source_index=False),
            lambda x: x['budget'].update(wall_time_seconds=7200.0),
            lambda x: x['budget'].update(workers=True),
            lambda x: x['runtime_contract'].update(stop_on_any_failure=1),
            lambda x: x['comparison_contract']['same_seed_cold_self_physical_overlap'].update(max_absolute_error=0),
            lambda x: x.update(extra_field='ignored?')])

    def test_new_runtime_digest_change_cannot_bypass_full_dependency_validation(self):
        path = self.freeze()
        protocol = p.read(path)
        protocol['source_sha256'][p.REQUIRED_SOURCES[0]] = 'f' * 64
        self.rewrite(path, protocol)
        with self.assertRaisesRegex(ValueError, 'runtime source changed'):
            p.validate_protocol(path, root=self.root)

    def test_changed_current_source_and_original_protocol_fail(self):
        path = self.freeze()
        source = self.root / p.REQUIRED_SOURCES[1]
        source.write_bytes(source.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'runtime source changed'):
            p.validate_protocol(path, root=self.root)
        self.original.write_bytes(self.original.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Original E154 protocol'):
            p.validate_protocol(path, root=self.root)

    def test_every_historical_artifact_is_actually_hashed(self):
        path = self.freeze()
        for relative in p.PRIOR_ARTIFACT_SHA256:
            with self.subTest(artifact=relative):
                target = self.root / relative
                content = target.read_bytes()
                target.write_bytes(content + b'changed')
                try:
                    with self.assertRaisesRegex(ValueError, 'Prior artifact changed'):
                        p.validate_protocol(path, root=self.root)
                finally:
                    target.write_bytes(content)

    def test_original_validator_failure_leaves_no_partial_bundle(self):
        self.validator.side_effect = ValueError('E9 checkpoint/config/statistics changed')
        with self.assertRaisesRegex(ValueError, 'E9 checkpoint'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_68_sources_and_original_exact_case_membership_are_required(self):
        self.old['source_sha256'].pop(next(iter(self.old['source_sha256'])))
        with self.assertRaisesRegex(ValueError, '68-source'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())
        self.old = p.read(self.original)
        self.old['cases'][3]['seed'] = 123
        self.validator.return_value = (self.old, self.inputs)
        with self.assertRaisesRegex(ValueError, '68-source'):
            p.freeze(self.root, self.out)

    def test_unexpected_original_input_path_is_rejected(self):
        self.validator.return_value = (self.old, self.root / 'other-inputs.npz')
        with self.assertRaisesRegex(ValueError, 'unexpected input path'):
            p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_existing_output_and_missing_sources_do_not_create_or_overwrite(self):
        self.out.mkdir(parents=True)
        sentinel = self.out / 'keep.txt'
        sentinel.write_text('preserve', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Preserve existing'):
            p.freeze(self.root, self.out)
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'preserve')
        self.validator.assert_not_called()
        (self.root / p.REQUIRED_SOURCES[0]).unlink()
        other = self.root / 'other-output'
        with self.assertRaises(FileNotFoundError):
            p.freeze(self.root, other)
        self.assertFalse(other.exists())

    def test_missing_history_or_bridge_receipt_blocks_before_freeze(self):
        for name in ('/run/parent_receipt.json', '/run/2_scott_0_26_26/144123/self_history.history.npy'):
            path = self.root / (p.BRIDGE_ARCHIVE + name)
            content = path.read_bytes()
            path.unlink()
            try:
                with self.assertRaises(FileNotFoundError):
                    p.freeze(self.root, self.out)
                self.assertFalse(self.out.exists())
            finally:
                path.write_bytes(content)

    def test_bridge_PASS_semantics_are_checked_beyond_hash(self):
        relative = p.BRIDGE_ARCHIVE + '/independent_review.json'
        path = self.root / relative
        review = p.read(path)
        review['status'] = 'FAIL_NOT_VERIFIED'
        path.write_text(json.dumps(review), encoding='utf-8')
        patched = dict(p.PRIOR_ARTIFACT_SHA256, **{relative: p.sha(path)})
        with mock.patch.object(p, 'PRIOR_ARTIFACT_SHA256', patched):
            with self.assertRaisesRegex(ValueError, 'PASS bridge'):
                p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_original_manifest_semantics_are_checked_beyond_hash(self):
        relative = p.ORIGINAL_ARCHIVE + '/results_manifest.json'
        path = self.root / relative
        manifest = p.read(path)
        manifest['source_files_unchanged'] = 67
        path.write_text(json.dumps(manifest), encoding='utf-8')
        patched = dict(p.PRIOR_ARTIFACT_SHA256, **{relative: p.sha(path)})
        with mock.patch.object(p, 'PRIOR_ARTIFACT_SHA256', patched):
            with self.assertRaisesRegex(ValueError, 'Original archive'):
                p.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_envelope_rejects_stale_hash_duplicate_keys_nonfinite_and_excess_bytes(self):
        path = self.freeze()
        original = path.read_text(encoding='utf-8')
        path.write_text(original + ' ', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            p.load_envelope(path)
        for payload in ('{"schema_version":1,"schema_version":1}', '{"schema_version":NaN}', '{}'+(' ' * 65537)):
            path.write_text(payload, encoding='utf-8')
            (path.parent / 'protocol.sha256').write_text(p.sha(path) + '  protocol.json\n', encoding='ascii')
            with self.assertRaises(ValueError):
                p.load_envelope(path)

    def test_path_escape_and_noncanonical_paths_rejected(self):
        for value in ('', '.', '../secret', '/absolute', 'C:/absolute', 'a\\b', 'a//b', './a', 'a/../b'):
            with self.subTest(path=value), self.assertRaises(ValueError):
                p.portable(value)
        with self.assertRaisesRegex(ValueError, 'inside repository'):
            p.freeze(self.root, self.root.parent / (self.root.name + '-outside'))
        self.validator.assert_not_called()

    def test_44200_calls_exclude_five_batch4_CFM_and_preserve_ten_gradients_each(self):
        counts = p.COUNTS
        self.assertEqual(sum(counts[key] for key in ('normal_forward', 'checkpoint_forward', 'ownership_probe',
                         'history_probe', 'endpoint_parameter_vjps')), 44200)
        self.assertEqual(sum(counts['case_field_calls_in_order']), 44200)
        self.assertEqual(counts['cfm_forward_calls_outside_guard'], 5)
        self.assertEqual(counts['cfm_batch_size'], 4)
        self.assertIs(counts['guard_excludes_cfm_diagnostic'], True)
        self.assertEqual(counts['gradient_components_per_case'], 10)
        self.assertEqual(counts['gradient_pairwise_relations_per_case'], 45)
        self.assertEqual(p.COMPARISON_CONTRACT['bridge_adds_distinct_cases'], 0)
        self.assertIs(p.COMPARISON_CONTRACT['single_run_eight_case_completion'], False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
