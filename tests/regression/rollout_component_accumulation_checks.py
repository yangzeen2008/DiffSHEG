"""Hand-computed float32 cancellation, topology and evidence identity checks."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

from assets.rollout_component_accumulation import (
    COMPONENTS, CHUNK_BYTES, InputIdentityError, ResourceLimitError,
    analyze_components, array_identity, _exact_integer_to_float32_bits,
)


def fixture(values, fresh, combined, parameter='selected'):
    endpoints = {component: {parameter: None if value is None else np.asarray(value, dtype=np.float32)}
                 for component, value in zip(COMPONENTS, values)}
    fresh = {parameter: None if fresh is None else np.asarray(fresh, dtype=np.float32)}
    combined = {parameter: None if combined is None else np.asarray(combined, dtype=np.float32)}
    banks = {'endpoint.' + name: endpoints[name] for name in COMPONENTS}
    banks.update(combined_weighted=combined, fresh_weighted=fresh)
    identity = {'validated': True, 'protocol_sha256': '1' * 64, 'manifest_sha256': '2' * 64,
                'component_order': list(COMPONENTS), 'parameter_order': [parameter],
                'arrays': {role: {name: array_identity(value) for name, value in bank.items()}
                           for role, bank in banks.items()}}
    return endpoints, combined, fresh, {'identity_validated_inputs': identity,
                                       'selected_parameters': (parameter,)}


def run_fixture(values, fresh, combined):
    endpoint, combined, fresh, kwargs = fixture(values, fresh, combined)
    return analyze_components(endpoint, combined, fresh, **kwargs)


class ComponentAccumulationChecks(unittest.TestCase):
    def test_hand_calculated_cancellation_retains_one_in_exact_and_reverse_sum(self):
        # (2**27 + 8 - 2**27)/8 = 1; f32 forward loses the +1.
        report = run_fixture([[2**27], [8], [-2**27]] + [[0]] * 5, [0], [1])
        row = report['parameters'][0]
        self.assertTrue(report['selected_forward_replay_bitwise_matches_fresh'])
        self.assertFalse(report['selected_fresh_gate_matches'])
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['max_abs_difference'], 1)
        self.assertEqual(row['comparisons']['fresh_vs_reverse_split32']['max_abs_difference'], 1)
        self.assertEqual(row['forward_rounding_bound_violations'], 0)
        self.assertGreaterEqual(row['forward_rounding_bound_max'], 1)
        self.assertFalse(report['scientific_passed'])

    def test_float64_is_not_declared_exact_when_wide_exponents_cancel(self):
        # binary64 loses one in 2**97 + 1 - 2**97 as well.
        report = run_fixture([[2.0**100], [8], [-2.0**100]] + [[0]] * 5, [0], [1])
        row = report['parameters'][0]
        self.assertEqual(row['float64_exact_intermediates_certified_coordinates'], 0)
        self.assertEqual(row['float64_sum_not_exact_coordinates'], 1)
        self.assertEqual(row['comparisons']['fresh_vs_float64_sum_cast32']['max_abs_difference'], 0)
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['max_abs_difference'], 1)
        self.assertEqual(row['forward_rounding_bound_violations'], 0)

    def test_near_zero_uses_existing_reference_direction_and_atol(self):
        actual = np.float32(1.00005e-6)
        report = run_fixture([[0]] * 8, [0], [actual])
        self.assertEqual(report['parameters'][0]['comparisons']['fresh_vs_combined']['failed_coordinates'], 1)
        reversed_report = run_fixture([[8 * actual]] + [[0]] * 7, [actual], [0])
        self.assertTrue(reversed_report['selected_fresh_gate_matches'])
        self.assertEqual(report['gate']['direction'], 'expected=fresh_weighted, actual=combined_weighted')

    def test_subnormal_scaling_distinguishes_split_from_exact_eighth_sum(self):
        minimum = np.float32(2.0**-149)
        report = run_fixture([[minimum]] * 8, [0], [minimum])
        row = report['parameters'][0]
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['max_abs_difference'], float(minimum))
        self.assertEqual(row['forward_rounding_bound_violations'], 0)
        self.assertTrue(report['selected_fresh_gate_matches'])  # Frozen atol exceeds this difference.

    def test_subnormal_alpha_add_one_round_differs_from_separately_rounded_product(self):
        minimum = np.float32(2.0**-149)
        # First term is one subnormal unit; the next is half a unit.
        # Split rounds .5 to zero; one-round 1.5 rounds to even two.
        report = run_fixture([[8 * minimum], [4 * minimum]] + [[0]] * 6,
                             [2 * minimum], [2 * minimum])
        row = report['parameters'][0]
        self.assertFalse(report['selected_forward_replay_bitwise_matches_fresh'])
        self.assertTrue(report['selected_alpha_one_round_bitwise_matches_fresh'])
        self.assertEqual(row['comparisons']['fresh_vs_forward_split32']['max_abs_difference'], float(minimum))
        self.assertTrue(row['comparisons']['fresh_vs_exact_sum32']['bitwise_matches'])

    def test_tiny_positive_tail_changes_exact_halfway_rounding_even_when_float64_loses_it(self):
        # Exact 1 + 2**-24 + 2**-103 lies above the binary32 halfway point.
        # Ordinary binary64 loses the last term and casts the tie down to 1.
        next_one = np.float32(1 + 2.0**-23)
        report = run_fixture([[8], [2.0**-21], [2.0**-100]] + [[0]] * 5, [1], [next_one])
        row = report['parameters'][0]
        self.assertEqual(row['comparisons']['fresh_vs_float64_sum_cast32']['max_abs_difference'], 0)
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['max_abs_difference'], 2.0**-23)
        self.assertEqual(row['float64_sum_not_exact_coordinates'], 1)

    def test_disabled_oracle_never_compares_uncertified_placeholders_as_exact(self):
        endpoints, combined, fresh, kwargs = fixture([[2.0**100], [8], [-2.0**100]] + [[0]] * 5, [0], [1])
        report = analyze_components(endpoints, combined, fresh, exact_oracle_limit_coordinates=0, **kwargs)
        row = report['parameters'][0]
        self.assertEqual(report['exact_oracle_computed_coordinates'], 0)
        self.assertEqual(row['exact_sum32_computed_coordinates'], 0)
        self.assertEqual(row['float64_sum_exactness_unevaluated_coordinates'], 1)
        metric = row['comparisons']['fresh_vs_exact_sum32']
        self.assertEqual(metric['compared_coordinates'], 0)
        self.assertFalse(metric['evaluated'] or metric['matches'] or metric['complete_coordinate_coverage'])
        self.assertEqual(row['combined_to_exact_sum_interval']['uncertain'], 1)

    def test_oracle_limit_is_shared_across_chunks_not_restarted(self):
        count = 30000
        wide, one, zero = np.full(count, 2.0**100, dtype=np.float32), np.ones(count, dtype=np.float32), np.zeros(count, dtype=np.float32)
        endpoint, combined, fresh, kwargs = fixture([wide, one * 8, -wide] + [zero] * 5, zero, one)
        report = analyze_components(endpoint, combined, fresh, exact_oracle_limit_coordinates=3, **kwargs)
        row = report['parameters'][0]
        self.assertGreater(report['coordinate_chunks'], 1)
        self.assertEqual(report['exact_oracle_computed_coordinates'], 3)
        self.assertEqual(row['exact_sum32_computed_coordinates'], 3)
        self.assertEqual(row['float64_sum_exactness_unevaluated_coordinates'], count - 3)
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['compared_coordinates'], 3)
        self.assertEqual(row['comparisons']['fresh_vs_exact_sum32']['failure_samples'][2]['flat_index'], 2)
        self.assertFalse(row['comparisons']['fresh_vs_exact_sum32']['complete_coordinate_coverage'])

    def test_interval_bound_contains_hand_calculated_cancellation_residual(self):
        endpoint, combined, fresh, kwargs = fixture([[2.0**100], [8], [-2.0**100]] + [[0]] * 5, [0], [1])
        report = analyze_components(endpoint, combined, fresh, exact_oracle_limit_coordinates=0, **kwargs)
        row = report['parameters'][0]
        self.assertGreaterEqual(row['float64_sum_absolute_error_bound_max'], 1)
        interval = row['fresh_to_exact_sum_interval']
        self.assertLessEqual(interval['max_lower_abs_difference'], 1)
        self.assertGreaterEqual(interval['max_upper_abs_difference'], 1)

    def test_exact_dyadic_rounder_ties_even_and_rounds_into_normal(self):
        self.assertEqual(_exact_integer_to_float32_bits(4), 0)  # half smallest subnormal
        self.assertEqual(_exact_integer_to_float32_bits(12), 2)  # 1.5 subnormal -> even 2
        self.assertEqual(_exact_integer_to_float32_bits(-12), 0x80000002)
        self.assertEqual(_exact_integer_to_float32_bits((1 << 26) - 4), 0x00800000)
        self.assertEqual(_exact_integer_to_float32_bits(1 << 152), 0x3f800000)
        self.assertEqual(_exact_integer_to_float32_bits(1 << 280), 0x7f800000)

    def test_disconnected_is_preserved_and_not_fabricated_as_connected_zero(self):
        all_none = run_fixture([None] * 8, None, None)
        self.assertTrue(all_none['topology_matches'])
        self.assertEqual(all_none['parameters'][0]['coordinates'], 0)
        zero = run_fixture([[0]] + [None] * 7, [0], [0])
        self.assertTrue(zero['parameters'][0]['connected_zero']['fresh'])
        fake = run_fixture([None] * 8, [0], [0])
        self.assertFalse(fake['topology_matches'])
        self.assertFalse(fake['parameters'][0]['comparisons']['fresh_vs_combined']['evaluated'])
        self.assertFalse(fake['selected_fresh_gate_matches'])

    def test_signed_zero_is_numeric_equal_but_bitwise_distinct(self):
        negative_zero = np.array([-0.0], dtype=np.float32)
        report = run_fixture([negative_zero] * 8, negative_zero, [0])
        metric = report['parameters'][0]['comparisons']['fresh_vs_combined']
        self.assertTrue(metric['matches'])
        self.assertFalse(metric['bitwise_matches'])
        self.assertEqual(metric['signed_zero_only_differences'], 1)
        self.assertTrue(report['selected_forward_replay_bitwise_matches_fresh'])

    def test_sha_tamper_and_signed_zero_tamper_are_rejected(self):
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        endpoints[COMPONENTS[0]]['selected'][0] = -0.0
        with self.assertRaisesRegex(InputIdentityError, 'identity mismatch'):
            analyze_components(endpoints, combined, fresh, **kwargs)
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        kwargs['identity_validated_inputs']['arrays']['fresh_weighted']['selected']['sha256'] = 'f' * 64
        with self.assertRaises(InputIdentityError):
            analyze_components(endpoints, combined, fresh, **kwargs)

    def test_post_analysis_identity_check_catches_mutation(self):
        import assets.rollout_component_accumulation as module
        endpoints, combined, fresh, kwargs = fixture([[8]] + [[0]] * 7, [1], [1])
        original = module._accumulate
        calls = 0
        def mutate(terms, **options):
            nonlocal calls
            result = original(terms, **options)
            calls += 1
            if calls == 1:
                combined['selected'][0] = 2
            return result
        with patch.object(module, '_accumulate', side_effect=mutate), self.assertRaisesRegex(
                InputIdentityError, 'identity mismatch'):
            analyze_components(endpoints, combined, fresh, **kwargs)

    def test_nonfinite_identity_dtype_shape_and_component_order_are_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            endpoints, combined, fresh, kwargs = fixture([[value]] + [[0]] * 7, [0], [0])
            with self.subTest(value=value), self.assertRaisesRegex(InputIdentityError, 'Nonfinite'):
                analyze_components(endpoints, combined, fresh, **kwargs)
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        endpoints[COMPONENTS[0]]['selected'] = np.array([0], dtype=np.float64)
        with self.assertRaises(InputIdentityError):
            analyze_components(endpoints, combined, fresh, **kwargs)
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        combined['selected'] = np.zeros(2, dtype=np.float32)
        with self.assertRaisesRegex(InputIdentityError, 'shape'):
            analyze_components(endpoints, combined, fresh, **kwargs)
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        endpoints = dict(reversed(list(endpoints.items())))
        with self.assertRaisesRegex(InputIdentityError, 'order'):
            analyze_components(endpoints, combined, fresh, **kwargs)

    def test_selected_scope_is_explicit_and_extra_parameters_cannot_leak_in(self):
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        kwargs['identity_validated_inputs']['validated'] = False
        with self.assertRaises(InputIdentityError):
            analyze_components(endpoints, combined, fresh, **kwargs)
        kwargs['identity_validated_inputs']['validated'] = True
        fresh['unselected'] = np.zeros(1, dtype=np.float32)
        with self.assertRaisesRegex(InputIdentityError, 'selected parameter set'):
            analyze_components(endpoints, combined, fresh, **kwargs)

    def test_full_scope_requires_explicit_complete_order_binding(self):
        endpoints, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        report = analyze_components(endpoints, combined, fresh, **kwargs)
        self.assertEqual(report['scope'], 'EXPLICIT_SELECTED_PARAMETERS_ONLY')
        kwargs['identity_validated_inputs']['all_parameter_order'] = ['selected']
        report = analyze_components(endpoints, combined, fresh, **kwargs)
        self.assertEqual(report['scope'], 'ALL_PARAMETERS')
        kwargs['identity_validated_inputs']['all_parameter_order'] = ['selected', 'unselected']
        report = analyze_components(endpoints, combined, fresh, **kwargs)
        self.assertEqual(report['scope'], 'EXPLICIT_SELECTED_PARAMETERS_ONLY')

    def test_chunk_budget_covers_first_and_last_coordinates_without_mutation(self):
        values = np.ones(100000, dtype=np.float32)
        endpoints, combined, fresh, kwargs = fixture([values] * 8, values, values)
        identities = copy.deepcopy(kwargs['identity_validated_inputs'])
        report = analyze_components(endpoints, combined, fresh, **kwargs)
        self.assertGreater(report['coordinate_chunks'], 1)
        self.assertLessEqual(report['maximum_input_chunk_bytes'], CHUNK_BYTES)
        self.assertEqual(report['parameters'][0]['coordinates'], 100000)
        self.assertTrue(report['selected_forward_replay_bitwise_matches_fresh'])
        self.assertEqual(identities, kwargs['identity_validated_inputs'])
        self.assertTrue(report['input_identities_revalidated_after_analysis'])

    def test_timeout_and_budget_extension_are_rejected(self):
        endpoint, combined, fresh, kwargs = fixture([[0]] * 8, [0], [0])
        # Native Windows monotonic clock can have coarse granularity.  Control
        # the observed time so this proves the deadline boundary deterministically.
        with patch('assets.rollout_component_accumulation.time.monotonic', side_effect=[10, 12]), \
                self.assertRaises(ResourceLimitError):
            analyze_components(endpoint, combined, fresh, wall_seconds=1, **kwargs)
        with patch('assets.rollout_component_accumulation._peak_rss_bytes', return_value=4097), \
                self.assertRaises(ResourceLimitError):
            analyze_components(endpoint, combined, fresh, rss_limit_bytes=4096, **kwargs)
        with self.assertRaises(ValueError):
            analyze_components(endpoint, combined, fresh, wall_seconds=301, **kwargs)
        with self.assertRaises(ValueError):
            analyze_components(endpoint, combined, fresh, rss_limit_bytes=8 * 1024**3 + 1, **kwargs)
        with self.assertRaises(ValueError):
            analyze_components(endpoint, combined, fresh, exact_oracle_limit_coordinates=4097, **kwargs)

    def test_parent_global_budget_callback_is_observed_during_hash_and_analysis(self):
        endpoint, combined, fresh, kwargs = fixture([[8]] + [[0]] * 7, [1], [1])
        checks = 0
        def parent_check():
            nonlocal checks
            checks += 1
            if checks > 15:
                raise ResourceLimitError('Parent total CPU wall budget exhausted')
        with self.assertRaisesRegex(ResourceLimitError, 'Parent total'):
            analyze_components(endpoint, combined, fresh, resource_check_callback=parent_check, **kwargs)
        self.assertGreater(checks, 15)

    def test_module_has_no_framework_import_and_analysis_performs_no_model_work(self):
        import ast
        source = Path(__file__).parents[2] / 'assets' / 'rollout_component_accumulation.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        imports = [node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertFalse(any(name.split('.')[0] in ('torch', 'models', 'trainers') for name in imports))
        report = run_fixture([[8]] + [[0]] * 7, [1], [1])
        self.assertEqual((report['parameter_vjps'], report['field_calls'], report['optimizer_updates']), (0, 0, 0))
        self.assertFalse(report['model_loaded'] or report['gpu_used'])


def run_benchmark():
    """One bounded synthetic cost sample; it is not a real-GPU result."""
    directory = Path(__file__).parents[2] / 'logs' / 'rollout_component_accumulation_cpu_20261011'
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(20261011)
    count = 262144
    scales = [1e-8, 1e-6, 1e-3, 1e3, 1e-4, 1e-1, 10, 1e4]
    endpoints = [(rng.normal(size=count) * scale).astype(np.float32) for scale in scales]
    fresh = endpoints[0] * np.float32(.125)
    combined64 = np.zeros(count, dtype=np.float64)
    for index, value in enumerate(endpoints):
        if index:
            fresh = np.add(fresh, value * np.float32(.125), dtype=np.float32)
        combined64 += value.astype(np.float64) * .125
    combined = combined64.astype(np.float32)
    values = fixture(endpoints, fresh, combined)
    started = time.monotonic()
    report = analyze_components(*values[:3], exact_oracle_limit_coordinates=0, wall_seconds=30, **values[3])
    elapsed = time.monotonic() - started
    output_path = directory / ('synthetic_cost_analysis_' + str(time.time_ns()) + '.json')
    with output_path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    module_path = directory.parents[1] / 'assets' / 'rollout_component_accumulation.py'
    receipt = {'schema': 'component_accumulation_synthetic_cost_v1',
               'scope': 'ONE_SYNTHETIC_CPU_COST_SAMPLE_ONLY', 'coordinates': count,
               'component_scales': scales, 'seed': 20261011, 'oracle_limit_coordinates': 0,
               'elapsed_seconds': elapsed, 'rss_peak_bytes': report['rss_peak_bytes'],
               'predicted_linear_seconds_for_156042224_coordinates': elapsed * 156042224 / count,
               'prediction_caveat': 'Linear arithmetic extrapolation excludes full evidence I/O, per-file identity checks, descriptor setup and parent orchestration; it is not a GPU measurement or a certified 300-second completion.',
               'parameter_vjps': 0, 'field_calls': 0, 'optimizer_updates': 0,
               'scientific_passed': False, 'real_gpu_executed': False,
               'module_sha256': hashlib.sha256(module_path.read_bytes()).hexdigest(),
               'analysis_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
               'analysis_path': str(output_path), 'test_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'float64_exactness_unevaluated_coordinates': report['parameters'][0]['float64_sum_exactness_unevaluated_coordinates']}
    receipt_path = directory / ('synthetic_cost_receipt_' + str(time.time_ns()) + '.json')
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__' and sys.argv[1:] == ['--benchmark']:
    run_benchmark()
elif __name__ == '__main__':
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ComponentAccumulationChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    directory = Path(__file__).parents[2] / 'logs' / 'rollout_component_accumulation_cpu_20261011'
    directory.mkdir(parents=True, exist_ok=True)
    receipt = {'schema': 'component_accumulation_cpu_checks_v1', 'tests': result.testsRun,
               'failures': len(result.failures), 'errors': len(result.errors),
               'skips': len(result.skipped), 'passed': result.wasSuccessful(),
               'elapsed_seconds': time.monotonic() - started, 'parameter_vjps': 0,
               'field_calls': 0, 'optimizer_updates': 0, 'scientific_passed': False,
               'sources': {str(path.relative_to(directory.parents[1])): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (Path(__file__), directory.parents[1] / 'assets' / 'rollout_component_accumulation.py')}}
    receipt_path = directory / ('cpu_checks_' + str(time.time_ns()) + '.json')
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(receipt, indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
