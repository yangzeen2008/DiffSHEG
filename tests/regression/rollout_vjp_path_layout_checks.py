"""Hand-counted JSON grouping/ranking and negative provenance controls.

Fixtures are descriptive review counters, not synthetic VJP or raw arithmetic.
The sample ratios use independently chosen binary fractions and the frozen gate.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from assets import analyze_v5_rollout_vjp_path_layout as tool

ATOL32 = struct.unpack('<f', struct.pack('<f', 1e-6))[0]
ACTUAL_REVIEW = tool.ROOT / 'logs/rollout_component_diagnostic_remote_20261011/component_independent_review_v1.json'


def metric(coordinates, failed=0, bitwise=0, samples=None):
    samples = samples or []
    maximum = max((sample['absolute_difference'] for sample in samples), default=0.0)
    absolute = maximum if failed else (1e-7 if bitwise else 0.0)
    maximum_index = max(samples, key=lambda item: item['absolute_difference'])['flat_index'] if samples else None
    return {'compared_coordinates': coordinates, 'failed_coordinates': failed,
            'bitwise_different_coordinates': bitwise, 'nonfinite_arithmetic_coordinates': 0,
            'signed_zero_only_differences': 0, 'max_abs_difference': absolute,
            'max_failed_abs_difference': maximum, 'max_abs_flat_index': maximum_index if maximum else (0 if absolute else None),
            'max_failed_abs_flat_index': maximum_index,
            'failure_samples': samples, 'matches': failed == 0, 'bitwise_matches': bitwise == 0,
            'complete_coordinate_coverage': True, 'evaluated': True}


def sample(index, exponent):
    # reference=0; exactly represented binary32 actual=2**exponent.  The
    # gate allowance is the rounded float32 representation of 1e-6.
    return {'flat_index': index, 'reference': 0.0, 'actual': 2.0 ** exponent,
            'absolute_difference': 2.0 ** exponent, 'allowed_difference': ATOL32}


def entry(name, coordinates, failed, bitwise, samples, combined_exceeds=0, fresh_exceeds=0):
    helper = tool._summary_helper()
    row = {'parameter': name, 'coordinates': coordinates, 'endpoint_connected': [True] * 8,
           'fresh_connected': True, 'combined_connected': True, 'topology_matches': True,
           'connected_zero': {'fresh': False, 'combined': False},
           'float64_exact_intermediates_certified_coordinates': coordinates,
           'exact_sum32_computed_coordinates': coordinates,
           'float64_sum_exactness_unevaluated_coordinates': 0, 'exact_oracle_computed_coordinates': 0,
           'float64_sum_not_exact_coordinates': 0, 'float64_sum_absolute_error_bound_max': 0.0,
           'forward_rounding_bound_max': 0.0, 'forward_rounding_bound_violations': 0,
           'forward_rounding_bound_interval_uncertain_coordinates': 0,
           'comparisons': {method: metric(coordinates) for method in helper.METHODS}}
    row['comparisons']['fresh_vs_combined'] = metric(coordinates, failed, bitwise, samples)
    for label, exceeds in zip(tool.INTERVALS, (combined_exceeds, fresh_exceeds)):
        row[label] = {'definitely_exceeds_fresh_allowance': exceeds,
                      'within_fresh_allowance': coordinates - exceeds, 'uncertain': 0,
                      'max_lower_abs_difference': 0.0, 'max_upper_abs_difference': 0.0}
    analysis = {'schema': 'rollout_component_accumulation_v1', 'status': 'SELECTED_DATA_ANALYSIS_COMPLETED',
                'selected_parameters': [name], 'component_order': list(helper.COMPONENTS), 'coefficient': 0.125,
                'bindings': {'protocol_sha256': tool.PROTOCOL_SHA256, 'manifest_sha256': 'b' * 64},
                'input_identities_revalidated_after_analysis': True,
                'exact_oracle_limit_coordinates': 0, 'exact_oracle_computed_coordinates': 0,
                'scientific_passed': False, 'gpu_used': False, 'model_loaded': False,
                'optimizer_updates': 0, 'parameter_vjps': 0, 'field_calls': 0,
                'gate': {'atol': helper.ATOL32, 'rtol': helper.RTOL32, 'arithmetic': 'float32',
                         'direction': 'expected=fresh_weighted, actual=combined_weighted'},
                'topology_matches': True, 'parameters': [row]}
    return {'parameter': name, 'analysis': analysis}


def fixture():
    entries = [entry('encoder_ges.temporal_decoder_blocks.0.sa_block.weight', 4, 2, 3,
                     [sample(0, -18), sample(3, -17)], combined_exceeds=2),
               entry('encoder_ges.temporal_decoder_blocks.0.sa_block.bias', 4, 0, 1, []),
               entry('encoder_exp.out.bias', 2, 1, 1, [sample(1, -16)], combined_exceeds=1),
               entry('encoder_aud.out.weight', 8, 1, 4, [sample(2, -15)], fresh_exceeds=1),
               entry('time_embed.0.weight', 2, 0, 1, [])]
    return {'schema': 'rollout_component_review_v1', 'artifact_integrity_valid': True, 'passed': True,
            'passed_scope': 'COMPONENT_ARTIFACT_AND_CPU_ANALYSIS_ONLY', 'accepted': False,
            'scientific_passed': False, 'training_authorized': False, 'optimizer_updates': 0,
            'quality_admission': 'NOT_EVALUATED', 'observed_equivalence': 'FAILED',
            'protocol_sha256': tool.PROTOCOL_SHA256, 'manifest_sha256': 'b' * 64,
            'physical_gradient_maps': 12, 'derived_total_worker_hashes_match': {'combined': True, 'reference': True},
            'claim_disagreements': [], 'full_parameter_count': 5, 'model_runtime_imported': False,
            'additional_parameter_vjps': 0, 'additional_field_calls': 0, 'component_analyses': entries,
            'gradient_comparisons': {
                'original_total': {'coordinates': 20, 'over_tolerance': 0, 'failed_parameters': 0,
                                   'topology_mismatch_parameters': 0},
                'rollout_weighted': {'coordinates': 20, 'over_tolerance': 4, 'failed_parameters': 3,
                                     'topology_mismatch_parameters': 0},
                'total': {'coordinates': 20, 'over_tolerance': 4, 'failed_parameters': 3,
                          'topology_mismatch_parameters': 0}}}


class LayoutChecks(unittest.TestCase):
    def setUp(self):
        self.review = fixture()

    def analyze(self):
        return tool.analyze_layout(self.review, production=False)

    def row(self):
        return self.review['component_analyses'][0]['analysis']['parameters'][0]

    def test_hand_counted_branch_block_group_conservation_and_densities(self):
        result = self.analyze()
        self.assertEqual(result['scope'], 'SMALL_JSON_FIXTURE_LAYOUT_ONLY')
        self.assertEqual((result['totals']['parameters'], result['totals']['coordinates'],
                          result['totals']['failed_coordinates'], result['totals']['failed_parameters'],
                          result['totals']['bitwise_different_coordinates']), (5, 20, 4, 3, 10))
        for bucket in (result['by_branch']['encoder_ges'],
                       result['by_block']['encoder_ges.temporal_decoder_blocks.0'],
                       result['by_group']['encoder_ges.temporal_decoder_blocks.0.sa_block']):
            self.assertEqual((bucket['parameters'], bucket['coordinates'], bucket['failed_coordinates']), (2, 8, 2))
            self.assertEqual(bucket['failed_coordinate_density'], 0.25)
        self.assertEqual(result['totals']['failed_coordinate_density'], 0.2)

    def test_count_density_and_recorded_sample_ratio_rank_different_objects(self):
        result = self.analyze()
        self.assertTrue(result['top_parameters_by_failed_coordinates'][0]['parameter'].startswith('encoder_ges'))
        self.assertEqual(result['top_parameters_by_failed_density'][0]['parameter'], 'encoder_exp.out.bias')
        ranked = result['top_recorded_failure_samples_by_violation_ratio']
        self.assertEqual(ranked[0]['parameter'], 'encoder_aud.out.weight')
        self.assertAlmostEqual(ranked[0]['recorded_sample_violation_ratio'], 30.517578125, places=5)
        self.assertEqual(result['totals']['stored_failure_samples'], 4)
        self.assertTrue(any('not full-coordinate maxima' in line for line in result['limitations']))

    def test_interval_counts_remain_distinct_without_coordinate_attribution(self):
        result = self.analyze()
        counts = result['totals']['intervals']
        self.assertEqual(counts[tool.INTERVALS[0]]['definitely_exceeds_fresh_allowance'], 3)
        self.assertEqual(counts[tool.INTERVALS[1]]['definitely_exceeds_fresh_allowance'], 1)
        self.assertEqual(result['totals']['failed_coordinates'], 4)
        self.assertFalse(any('attribution' in key for key in result))

    def test_original_review_is_not_mutated(self):
        before = copy.deepcopy(self.review)
        self.analyze()
        self.assertEqual(self.review, before)

    def test_selected_fixture_cannot_be_claimed_as_full_production(self):
        with self.assertRaises(tool.LayoutTriageError):
            tool.analyze_layout(self.review)

    @unittest.skipUnless(ACTUAL_REVIEW.is_file(), 'Actual E163 JSON unavailable for full-layout negative control')
    def test_full_layout_order_and_parameter_replacement_tampering_rejected(self):
        # Both variants keep all 552 rows, full numeric coordinates and the
        # reviewed totals.  Inventory/order identity must still reject them.
        original = json.loads(ACTUAL_REVIEW.read_text('utf-8'))
        for change in ('order', 'replace_parameter'):
            with self.subTest(change=change):
                review = copy.deepcopy(original)
                if change == 'order':
                    review['component_analyses'][0], review['component_analyses'][1] = review['component_analyses'][1], review['component_analyses'][0]
                else:
                    item = review['component_analyses'][0]
                    name = 'time_embed.not_an_actual_parameter.weight'
                    item['parameter'] = name
                    item['analysis']['selected_parameters'] = [name]
                    item['analysis']['parameters'][0]['parameter'] = name
                with self.assertRaises(tool.LayoutTriageError): tool.analyze_layout(review)

    def test_duplicate_parameter_rejected_even_with_matching_nested_identity(self):
        self.review['component_analyses'][1] = copy.deepcopy(self.review['component_analyses'][0])
        with self.assertRaises(tool.LayoutTriageError):
            self.analyze()

    def test_counter_and_coverage_mismatch_rejected(self):
        for change in ('coordinate', 'weighted_count', 'interval', 'row_inventory', 'endpoint_inventory'):
            with self.subTest(change=change):
                self.review = fixture()
                if change == 'coordinate': self.row()['coordinates'] += 1
                elif change == 'weighted_count': self.review['gradient_comparisons']['rollout_weighted']['over_tolerance'] += 1
                elif change == 'interval': self.row()[tool.INTERVALS[0]]['uncertain'] = 1
                elif change == 'row_inventory': self.review['component_analyses'][0]['analysis']['parameters'].append(copy.deepcopy(self.row()))
                else: self.row()['endpoint_connected'].pop()
                with self.assertRaises(tool.LayoutTriageError): self.analyze()

    def test_topology_and_unknown_schema_rejected(self):
        for change in ('schema', 'topology', 'gate', 'bool_coordinates'):
            with self.subTest(change=change):
                self.review = fixture()
                if change == 'schema': self.review['schema'] = 'future_review'
                elif change == 'topology': self.row()['fresh_connected'] = False
                elif change == 'gate': self.review['component_analyses'][0]['analysis']['gate']['atol'] = 1e-3
                else: self.row()['coordinates'] = True
                with self.assertRaises(tool.LayoutTriageError): self.analyze()

    def test_nonfinite_even_unused_fields_rejected(self):
        self.review['unused_observation'] = {'number': float('nan')}
        with self.assertRaises(tool.LayoutTriageError): self.analyze()

    def test_recorded_sample_gate_tampering_and_duplicate_coordinate_rejected(self):
        for change in ('allowance', 'difference', 'duplicate', 'finite_float32'):
            with self.subTest(change=change):
                self.review = fixture(); samples = self.row()['comparisons']['fresh_vs_combined']['failure_samples']
                if change == 'allowance': samples[0]['allowed_difference'] *= 2
                elif change == 'difference': samples[0]['absolute_difference'] *= 2
                elif change == 'duplicate': samples[1]['flat_index'] = samples[0]['flat_index']
                else: samples[0]['actual'] = 1e100
                with self.assertRaises(tool.LayoutTriageError): self.analyze()

    def test_json_duplicate_nonfinite_overflow_and_oversized_integer_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e309}', '{"x":' + '9' * 33 + '}'):
                with self.subTest(text=text):
                    path.write_text(text, encoding='utf-8')
                    with self.assertRaises(tool.LayoutTriageError): tool._read_review(path, tool._Budget())

    def test_input_size_cap_rejects_before_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            with path.open('wb') as stream:
                stream.seek(tool.MAX_INPUT_BYTES); stream.write(b'0')
            with self.assertRaises(tool.LayoutTriageError): tool._read_review(path, tool._Budget())

    def test_existing_output_preserved_and_small_output_cap_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'output.json'; path.write_bytes(b'keep')
            with self.assertRaises(tool.LayoutTriageError): tool._exclusive_output(self.analyze(), path, tool._Budget())
            self.assertEqual(path.read_bytes(), b'keep')
            fresh = path.with_name('fresh.json')
            with patch.object(tool, 'MAX_OUTPUT_BYTES', 10):
                with self.assertRaises(tool.LayoutTriageError): tool._exclusive_output(self.analyze(), fresh, tool._Budget())
            self.assertFalse(fresh.exists())

    def test_cooperative_deadline_and_mid_output_cancellation_remove_owned_output(self):
        with patch.object(tool, '_clock', side_effect=(0.0, 31.0)):
            with self.assertRaises(tool.LayoutTriageError): self.analyze()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cancelled.json'; calls = []
            def cancel():
                calls.append(1)
                if len(calls) == 4: raise tool.LayoutTriageError('parent resource stop')
            with self.assertRaises(tool.LayoutTriageError):
                tool._exclusive_output({'small': True}, path, tool._Budget(cancel))
            self.assertFalse(path.exists())

    def test_reused_validator_does_not_reset_shared_deadline_after_parse(self):
        helper = tool._summary_helper(); original = helper.summarize_review
        now, validations = [0.0], []
        original_require = helper.require
        def require(condition, message):
            validations.append(1); return original_require(condition, message)
        def late_validator(*args, **kwargs):
            now[0] = 31.0
            return original(*args, **kwargs)
        helper.require = require
        helper.summarize_review = late_validator
        with patch.object(tool, '_summary_helper', return_value=helper), patch.object(tool, '_clock', side_effect=lambda: now[0]):
            with self.assertRaises(tool.LayoutTriageError): self.analyze()
        # The private helper's first clock read rejects the already exhausted
        # shared budget before it begins a fresh validation window.
        self.assertEqual(validations, [])

    def test_fresh_process_imports_no_array_or_research_frameworks(self):
        code = ('import sys; from tests.regression.rollout_vjp_path_layout_checks import fixture; '
                'from assets.analyze_v5_rollout_vjp_path_layout import analyze_layout; '
                'analyze_layout(fixture(), production=False); '
                'assert not any(k == "numpy" or k == "torch" or k.startswith("models.") or k.startswith("trainers.") for k in sys.modules)')
        process = subprocess.run([sys.executable, '-c', code], cwd=tool.ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)


if __name__ == '__main__':
    unittest.main()
