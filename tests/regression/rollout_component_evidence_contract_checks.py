"""Resource and identity controls for CPU preparation; no GPU execution."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from assets import rollout_component_evidence_contract as c


class ComponentContractChecks(unittest.TestCase):
    def test_full_production_layout_and_file_plan_fit_without_cap_increase(self):
        plan = c.resource_plan()
        self.assertEqual((plan['parameter_tensors'], plan['coordinates']), (552, 156042224))
        self.assertEqual(plan['layout_sha256'], c.PRODUCTION_LAYOUT_SHA256)
        self.assertEqual(plan['vector_bytes'], 624168896)
        self.assertEqual(plan['physical_gradient_maps'], 12)
        self.assertEqual(plan['raw_gradient_bytes_max'], 7490026752)
        self.assertEqual(plan['physical_gradient_files_max'], 6624)
        self.assertLess(plan['export_bytes_with_reserved_headers_metadata_outputs'], 8 * 2**30)
        # The rejected six aggregates plus eight full endpoint banks cannot
        # fit, even before NPY headers and evidence metadata are counted.
        self.assertGreater(14 * plan['vector_bytes'], c.EXPORT_MAX_BYTES)
        self.assertEqual(plan['export_max_bytes'], 8 * 2**30)
        self.assertEqual(plan['cpu_gradient_storage_max_bytes'], 8 * 2**30)
        self.assertFalse(plan['accepted'])

    def test_complete_layout_cannot_be_replaced_by_same_sized_reordered_or_renamed_rows(self):
        for change in ('order', 'name', 'dtype', 'count'):
            rows = copy.deepcopy(c.PRODUCTION_PARAMETERS)
            if change == 'order':
                rows[0], rows[1] = rows[1], rows[0]
            elif change == 'name':
                rows[0]['name'] += '_unbound'
            elif change == 'dtype':
                rows[0]['dtype'] = 'float64'
            else:
                rows[0]['numel'] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.validate_parameter_layout(rows)
        with self.assertRaises(ValueError):
            c.validate_parameter_layout(c.PRODUCTION_PARAMETERS[:-1])

    def test_fixture_layout_is_explicit_and_never_production_identity(self):
        fixture = [{'name': 'connected_zero', 'shape': [2], 'dtype': 'float32', 'numel': 2},
                   {'name': 'disconnected', 'shape': [3], 'dtype': 'float32', 'numel': 3}]
        plan = c.resource_plan(fixture, production=False)
        self.assertFalse(plan['production_layout_verified'])
        self.assertEqual(plan['raw_gradient_bytes_max'], 12 * 5 * 4)
        with self.assertRaisesRegex(ValueError, 'production parameter layout'):
            c.resource_plan(fixture)
        for mutation in (lambda x: x[0].update(numel=True),
                         lambda x: x[0].update(shape=[True, 2]),
                         lambda x: x[1].update(name=x[0]['name']),
                         lambda x: x[0].update(extra='ignored')):
            changed = copy.deepcopy(fixture)
            mutation(changed)
            with self.assertRaises(ValueError):
                c.resource_plan(changed, production=False)

    def test_buffer_observation_is_included_and_peak_boundary_fails_before_allocation(self):
        before = c.resource_plan()
        bytes_left = c.CPU_GRADIENT_MAX_BYTES - before['cpu_gradient_storage_peak_upper_bytes']
        allowed_buffer = bytes_left // 2
        within = c.resource_plan(buffer_bytes=allowed_buffer)
        self.assertLessEqual(within['cpu_gradient_storage_peak_upper_bytes'], c.CPU_GRADIENT_MAX_BYTES)
        with self.assertRaisesRegex(ValueError, 'CPU cap'):
            c.resource_plan(buffer_bytes=allowed_buffer + 1)
        for invalid in (-1, True, 1.0):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                c.resource_plan(buffer_bytes=invalid)

    def test_old_sources_and_new_thirteen_paths_are_exact_without_file_io(self):
        new = {path: '0' * 64 for path in c.NEW_SOURCE_PATHS}
        result = c.validate_source_inventory(c.INHERITED_SOURCE_BINDINGS, new)
        self.assertEqual((result['inherited_sources'], result['new_sources']), (97, 13))
        self.assertFalse(result['actual_new_source_file_bytes_verified_here'])
        old = dict(c.INHERITED_SOURCE_BINDINGS)
        first = next(iter(old))
        old[first] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'Inherited 97'):
            c.validate_source_inventory(old, new)
        changed = dict(new)
        changed.pop(c.NEW_SOURCE_PATHS[0])
        with self.assertRaises(ValueError):
            c.validate_source_inventory(c.INHERITED_SOURCE_BINDINGS, changed)
        changed = dict(new, unbound='0' * 64)
        with self.assertRaises(ValueError):
            c.validate_source_inventory(c.INHERITED_SOURCE_BINDINGS, changed)
        changed = dict(new)
        changed[c.NEW_SOURCE_PATHS[0]] = 'z' * 64
        with self.assertRaises(ValueError):
            c.validate_source_inventory(c.INHERITED_SOURCE_BINDINGS, changed)

    def test_replacement_or_unsafe_new_inventory_is_rejected(self):
        new = {path: '0' * 64 for path in c.NEW_SOURCE_PATHS}
        bad_lists = [c.NEW_SOURCE_PATHS[:-1], c.NEW_SOURCE_PATHS + (c.NEW_SOURCE_PATHS[0],),
                     c.NEW_SOURCE_PATHS[:-1] + ('../outside.py',),
                     c.NEW_SOURCE_PATHS[:-1] + ('assets\\outside.py',)]
        for paths in bad_lists:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                c.validate_source_inventory(c.INHERITED_SOURCE_BINDINGS, new, paths)

    def test_cold_only_budget_narrows_parent_cap_and_preserves_case_graph(self):
        self.assertEqual(c.BUDGET['wall_time_seconds'], 3600)
        self.assertEqual(c.EXECUTION_BUDGET['wall_time_seconds'], 1800)
        self.assertEqual(c.EXECUTION_BUDGET['case_wall_time_seconds'], 1800)
        self.assertEqual(c.EXECUTION_BUDGET['max_cases'], 1)
        self.assertEqual(c.EXECUTION_BUDGET['max_field_calls'], 9600)
        self.assertEqual(c.EXECUTION_BUDGET['case_ids'], [c.CASE['case_id']])
        for key in ('cpu_gradient_storage_bytes', 'cuda_allocated_bytes', 'host_rss_bytes',
                    'rk4_steps', 'batch_size', 'training_updates', 'workers'):
            self.assertEqual(c.EXECUTION_BUDGET[key], c.BUDGET[key])
        self.assertTrue(c.validate_execution_budget(c.EXECUTION_BUDGET)
                        ['not_complete_two_case_e161_or_e162_task'])
        for key, value in (('wall_time_seconds', 1801), ('max_cases', 2),
                           ('max_field_calls', 9601), ('training_updates', False)):
            altered = dict(c.EXECUTION_BUDGET, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate_execution_budget(altered)

    def test_contract_is_finite_json_and_caller_mutation_cannot_change_next_copy(self):
        first = c.contract()
        json.dumps(first, allow_nan=False)
        first['coefficients'][c.COMPONENTS[0]] = 1.0
        first['parameter_layout'][0]['shape'][0] = 1
        first['execution_budget']['case_ids'].append('self_history')
        second = c.contract()
        self.assertEqual(second['coefficients'], {name: 0.125 for name in c.COMPONENTS})
        self.assertEqual(second['parameter_layout'][0]['shape'], [2048, 512])
        self.assertEqual(second['execution_budget']['case_ids'], [c.CASE['case_id']])

    def test_negative_scope_and_stop_boundary_are_explicit(self):
        contract = c.contract()
        self.assertFalse(contract['derived_total']['physical_raw_total_saved'])
        self.assertTrue(contract['derived_total']['worker_digest_is_not_raw_total_capture'])
        self.assertEqual(contract['mathematical_execution']['extra_field_calls'], 0)
        self.assertEqual(contract['mathematical_execution']['extra_parameter_vjps'], 0)
        self.assertFalse(contract['stop_contract']['export_after_resource_stop'])
        self.assertFalse(contract['stop_contract']['automatic_retry_or_extension'])
        self.assertTrue(contract['stop_contract']['observed_resource_stop_is_sticky'])
        self.assertTrue(contract['resource_contract']['one_shared_actual_file_byte_counter'])
        self.assertFalse(contract['scientific_claims']['accepted'])
        self.assertFalse(contract['scientific_claims']['training_authorized'])
        self.assertTrue(contract['arithmetic_audit']['float64_is_not_claimed_exact_rational_sum'])

    def test_clean_import_does_not_load_array_model_or_cuda_runtime(self):
        root = Path(__file__).resolve().parents[2]
        code = ('import sys; from assets import rollout_component_evidence_contract as c; '
                'c.resource_plan(); assert not any(name.split(".")[0] in '
                '{"torch", "numpy", "models", "trainers"} for name in sys.modules)')
        result = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
