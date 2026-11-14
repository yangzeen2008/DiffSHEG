"""Temporary CPU artifact fixtures test review rules; never evidence of GPU execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from assets import prepare_v5_rollout_combination as p
from assets import verify_v5_rollout_combination as v


class RolloutCombinationVerifierTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        patch = mock.patch.object(v, 'PARAMETER_COUNT', 4)
        patch.start()
        self.addCleanup(patch.stop)
        self.case = p.selected_cases()[0]
        self.digest = 'a' * 64
        self.raw = {'schema': v.RAW_SCHEMA, 'parameters': [
            {'name': name, 'shape': shape, 'dtype': 'float32', 'numel': int(np.prod(shape))}
            for name, shape in [('a', [3]), ('zero', [1]), ('unused', [2]), ('d', [1])]], 'gradients': {}}
        for branch in v.PATHS:
            old = {'a': np.array([1., 2., 3.], dtype=np.float32), 'zero': np.zeros(1, np.float32),
                   'unused': None, 'd': np.array([.5], np.float32)}
            aux = {'a': np.array([.1, .2, .3], np.float32), 'zero': np.zeros(1, np.float32),
                   'unused': None, 'd': np.array([-.25], np.float32)}
            total = {name: None if value is None else value + aux[name] for name, value in old.items()}
            self.raw['gradients'][branch] = {'original_total': old, 'rollout_weighted': aux, 'total': total}
        generated = np.zeros((1, 60, 192), np.float32)
        counts = p.COUNTS['cold_start']
        storage_bytes = sum(value.nbytes for branch in self.raw['gradients'].values()
                            for stage in branch.values() for value in stage.values() if value is not None)
        comparisons = {}
        for stage in v.STAGES:
            rows = []
            for descriptor in self.raw['parameters']:
                value = self.raw['gradients']['reference'][stage][descriptor['name']]
                row = {'parameter': descriptor['name'], 'elements': descriptor['numel'],
                       'reference_connected': value is not None, 'actual_connected': value is not None, 'matches': True}
                if value is not None:
                    row.update(max_abs_difference=0.0, reference_connected_zero=not bool(np.any(value)),
                               actual_connected_zero=not bool(np.any(value)))
                rows.append(row)
            comparisons[stage] = {'matches': True, 'parameter_tensors': 4, 'compared_gradient_elements': 5,
                                 'rtol': 1e-4, 'atol': 1e-6, 'disconnected_tensors': 1,
                                 'connected_zero_tensors': 1, 'parameters': rows}
        self.report = {'schema': 'rollout_combination_gpu_case_v1', 'case': self.case, 'protocol_sha256': self.digest,
            'recipe_id': p.RUNTIME['recipe'], 'coefficients': copy.deepcopy(p.RUNTIME['endpoint_coefficients']),
            'tolerances': copy.deepcopy(p.COMPARISON['parameter_gradients']), 'one_shared_backward': False,
            'parameter_grad_assignment': False, 'clip_applied': False, 'original_parameter_vjps_per_path': 1,
            'device': 'cuda', 'dtype': 'float32', 'optimizer_updates': 0, 'training_authorized': False,
            'quality_admission': 'NOT_EVALUATED', 'state_unchanged': True,
            'state_observations': {'before': {'model': 'b' * 64, 'adam': 'c' * 64, 'execution': 'd' * 64},
                                   'after': {'model': 'b' * 64, 'adam': 'c' * 64, 'execution': 'd' * 64}, 'unchanged': True},
            'b0_sha256': '0' * 64, 'b1_sha256': {'combined': '1' * 64, 'reference': '1' * 64},
            'parity': {'normal_checkpoint_max_abs_by_window': [0., 0., 0., 0.], 'normal_checkpoint_atol': 1e-5,
                       'combined_reference_generated_bitwise': True, 'combined_reference_entry_bitwise': True,
                       'combined_reference_b1_bitwise': True},
            'array_value_sha256': {'committed': v.array_value_sha256(generated),
                                   'entry_history': v.array_value_sha256(None)},
            'counts': {'normal': counts['ordinary'], 'combined': counts['combination'],
                       'reference': counts['fresh_reference'], 'total': counts['total_field_calls'],
                       'cfm_forward_calls_outside_guard': 2, 'cfm_parameter_vjps_outside_guard': 2,
                       'combined_rollout_parameter_vjps': 1, 'reference_rollout_parameter_vjps': 8},
            'field_call_phases': {'normal': counts['ordinary'], 'original_combined': 0, 'original_reference': 0,
                                  'combined.forward': counts['ordinary'], 'combined.vjp': 800,
                                  'reference.forward': counts['ordinary'],
                                  **{'reference.vjp.' + component: 800 for component in p.COMPONENTS}},
            'elapsed_case_seconds_including_loading': 10., 'peak_host_rss_bytes': 1024,
            'peak_cuda_allocated_bytes': 1024, 'peak_cpu_gradient_storage_bytes': storage_bytes,
            'gradient_comparison': comparisons}
        self.item = v.save_case(self.out, self.case, self.report, generated, None, self.raw,
                                protocol_sha256=self.digest)
        self.item['elapsed_case_seconds_including_saving'] = 12.

    def bound(self, key):
        return self.out / self.item[key]['path']

    def refresh(self, key):
        self.item[key] = v._file_entry(self.out, self.bound(key))

    def rewrite_report(self, value):
        self.bound('report').write_text(json.dumps(value), encoding='utf-8')
        self.refresh('report')

    def index(self):
        return p.read(self.bound('raw_index'))

    def rewrite_index(self, value):
        self.bound('raw_index').write_text(json.dumps(value), encoding='utf-8')
        self.refresh('raw_index')

    def review(self):
        return v.verify_case(self.out, self.item, self.case, protocol_sha256=self.digest)

    def mutate_array(self, branch, stage, parameter_index, mutate):
        index = self.index()
        item = index['gradients'][branch][stage][parameter_index]
        path = self.bound('raw_index').parent / item['path']
        array = np.load(path, allow_pickle=False)
        changed = mutate(array)
        np.save(path, changed, allow_pickle=False)
        index['gradients'][branch][stage][parameter_index] = v._file_entry(self.bound('raw_index').parent, path)
        self.rewrite_index(index)

    def test_coordinate_review_fixture_is_raw_only_and_model_free(self):
        result = self.review()
        self.assertEqual(result['raw_review']['status'], 'PASS_RAW_COORDINATES_ONLY')
        self.assertEqual(result['raw_review']['coordinates'], 15)
        self.assertNotIn('passed', result)

    def test_tamper_rehashed_coordinates_fails_independent_math(self):
        self.mutate_array('combined', 'total', 0, lambda a: a + np.float32(.1))
        with self.assertRaisesRegex(ValueError, 'original\+rollout'):
            self.review()

    def test_nan_and_dtype_and_shape_are_rejected_even_rehashed(self):
        for mutate in (lambda a: np.full_like(a, np.nan), lambda a: a.astype(np.float64), lambda a: a[:1]):
            with self.subTest(mutation=mutate):
                original = self.raw['gradients']['combined']['original_total']['a'].copy()
                self.mutate_array('combined', 'original_total', 0, mutate)
                with self.assertRaises(ValueError):
                    self.review()
                self.mutate_array('combined', 'original_total', 0, lambda _: original)

    def test_none_cannot_be_replaced_by_connected_zero(self):
        index = self.index()
        parent = self.bound('raw_index').parent
        file = parent / 'raw/reference/original_total/p0002.npy'
        np.save(file, np.zeros(2, np.float32), allow_pickle=False)
        index['gradients']['reference']['original_total'][2] = v._file_entry(parent, file)
        self.rewrite_index(index)
        with self.assertRaisesRegex(ValueError, 'Connected total|topology'):
            self.review()

    def test_zero_cannot_be_changed_to_small_connected_nonzero(self):
        self.mutate_array('combined', 'rollout_weighted', 1, lambda a: a + np.float32(1e-8))
        with self.assertRaisesRegex(ValueError, 'zero/nonzero'):
            self.review()

    def test_both_total_vectors_cannot_replace_exact_zero_with_subtolerance_value(self):
        for branch in v.PATHS:
            self.mutate_array(branch, 'total', 1, lambda a: a + np.float32(1e-8))
        with self.assertRaisesRegex(ValueError, 'Composed total zero/nonzero'):
            self.review()

    def test_truncation_missing_parameter_and_duplicate_file_fail(self):
        original = self.index()
        for mutation in (lambda x: x['gradients']['combined']['total'].pop(),
                         lambda x: x['gradients']['combined']['total'].__setitem__(0, x['gradients']['reference']['total'][0])):
            changed = copy.deepcopy(original)
            mutation(changed)
            self.rewrite_index(changed)
            with self.assertRaises(ValueError):
                self.review()
        self.rewrite_index(original)
        file = self.bound('raw_index').parent / original['gradients']['combined']['total'][0]['path']
        file.write_bytes(file.read_bytes()[:-3])
        with self.assertRaises(ValueError):
            self.review()

    def test_unindexed_gradient_and_path_escape_rejected(self):
        stray = self.bound('raw_index').parent / 'raw/stray.npy'
        np.save(stray, np.zeros(1, np.float32), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.review()
        stray.unlink()
        index = self.index()
        index['gradients']['combined']['total'][0]['path'] = '../escape.npy'
        self.rewrite_index(index)
        with self.assertRaises(ValueError):
            self.review()

    def test_report_summary_tamper_cannot_pass_with_good_raw(self):
        changed = copy.deepcopy(self.report)
        changed['gradient_comparison']['total']['compared_gradient_elements'] = 1
        self.rewrite_report(changed)
        with self.assertRaisesRegex(ValueError, 'summary differs'):
            self.review()

    def test_false_state_or_b1_or_calls_or_budget_are_rejected(self):
        for mutation in (lambda x: x['state_observations']['after'].update(adam='f' * 64),
                         lambda x: x['b1_sha256'].update(reference='e' * 64),
                         lambda x: x['counts'].update(reference=6400),
                         lambda x: x.update(peak_cpu_gradient_storage_bytes=9 * 2**30),
                         lambda x: x.update(device='cpu')):
            changed = copy.deepcopy(self.report)
            mutation(changed)
            self.rewrite_report(changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.review()

    def test_repeated_save_and_missing_gpu_run_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'Preserve'):
            v.save_case(self.out, self.case, self.report, np.zeros((1, 60, 192), np.float32), None,
                        self.raw, protocol_sha256=self.digest)
        with self.assertRaises((FileNotFoundError, ValueError)):
            v.verify_run(self.out / 'unexecuted_protocol.json', self.out)

    def test_duplicate_json_and_nonfinite_metadata_rejected(self):
        self.bound('raw_index').write_text('{"schema":1,"schema":2}', encoding='utf-8')
        self.refresh('raw_index')
        with self.assertRaises(ValueError):
            self.review()

    def test_production_requires_552_parameter_tensors(self):
        with mock.patch.object(v, 'PARAMETER_COUNT', 552), self.assertRaisesRegex(ValueError, 'Incomplete raw'):
            self.review()

    def test_unselected_recipe_or_missing_reference_phase_rejected(self):
        for mutation in (lambda x: x['coefficients'].update(gesture_jerk=.01),
                         lambda x: x.update(one_shared_backward=True),
                         lambda x: x['field_call_phases'].pop('reference.vjp.gesture_jerk'),
                         lambda x: x['tolerances'].update(atol=.01)):
            changed = copy.deepcopy(self.report)
            mutation(changed)
            self.rewrite_report(changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.review()


class CombinationParentReceiptTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.protocol = {'budget': copy.deepcopy(p.BUDGET)}
        self.finish = {'schema_version': 1, 'nonce': 'a' * 32, 'pid': 456,
                       'status': 'WORKER_COMPLETE_REQUIRES_REVIEW', 'case_ids': p.BUDGET['case_ids'],
                       'optimizer_updates': 0, 'training_authorized': False, 'heartbeat_seq': 50}
        self.heartbeat = {'schema_version': 1, 'nonce': 'a' * 32, 'pid': 456, 'seq': 50,
                          'case_id': p.BUDGET['case_ids'][-1], 'stage': 'worker_complete',
                          'monotonic_seconds': 299., 'cuda_allocated_bytes': 1,
                          'cuda_reserved_bytes': 1, 'cpu_gradient_storage_bytes': 0, 'optimizer_updates': 0}
        self.receipt = {'schema_version': 1, 'status': 'WORKER_COMPLETE_REQUIRES_REVIEW',
            'completed': True, 'exit_code': 0, 'cleanup_verified': True, 'stop_reason': None,
            'optimizer_updates': 0, 'training_authorized': False, 'automatic_retries': 0,
            'budget_extension': False, 'budget': copy.deepcopy(p.BUDGET), 'elapsed_seconds': 201.,
            'started_monotonic': 100., 'supervisor_entered_monotonic': 101.,
            'process_tree_peak_rss_bytes': 100, 'peak_reported_cuda_allocated_bytes': 1,
            'peak_reported_cpu_gradient_storage_bytes': 100, 'nonce': 'a' * 32,
            'pid': 123, 'telemetry_pid': 456, 'heartbeat_seq': 50, 'case_timings': [
                {'case_id': p.BUDGET['case_ids'][0], 'started_monotonic': 101., 'ended_monotonic': 200., 'elapsed_seconds': 99.},
                {'case_id': p.BUDGET['case_ids'][1], 'started_monotonic': 200., 'ended_monotonic': 300., 'elapsed_seconds': 100.}]}
        self.write()

    def write(self):
        (self.out / 'worker_finish.json').write_text(json.dumps(self.finish), encoding='utf-8')
        (self.out / 'heartbeat.json').write_text(json.dumps(self.heartbeat), encoding='utf-8')
        self.receipt['finish_sha256'] = p.sha(self.out / 'worker_finish.json')
        for name in ('parent_receipt.json', 'supervisor_receipt.json'):
            (self.out / name).write_text(json.dumps(self.receipt), encoding='utf-8')

    def test_windows_leader_and_owned_telemetry_pid_may_differ(self):
        result = v.verify_parent_receipt(self.out, self.protocol)
        self.assertEqual(result['pid'], 123)
        self.assertEqual(result['telemetry_pid'], 456)
        self.assertNotIn('passed', result)

    def test_finish_nonce_pid_and_heartbeat_seal_tamper_rejected(self):
        for mutation in (lambda: self.finish.update(nonce='b' * 32),
                         lambda: self.finish.update(pid=123),
                         lambda: self.heartbeat.update(seq=51)):
            original_finish, original_heartbeat = copy.deepcopy(self.finish), copy.deepcopy(self.heartbeat)
            mutation()
            self.write()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                v.verify_parent_receipt(self.out, self.protocol)
            self.finish, self.heartbeat = original_finish, original_heartbeat
            self.write()

    def test_case_and_aggregate_budget_and_missing_coverage_rejected(self):
        for mutation in (lambda x: x.update(elapsed_seconds=3601.),
                         lambda x: x['case_timings'].pop(),
                         lambda x: x['case_timings'][0].update(elapsed_seconds=1801.),
                         lambda x: x.update(process_tree_peak_rss_bytes=33 * 2**30),
                         lambda x: x.update(completed=False)):
            original = copy.deepcopy(self.receipt)
            mutation(self.receipt)
            self.write()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                v.verify_parent_receipt(self.out, self.protocol)
            self.receipt = original
            self.write()

    def test_copied_receipt_or_finish_bytes_tamper_rejected(self):
        original = (self.out / 'parent_receipt.json').read_bytes()
        changed = copy.deepcopy(self.receipt)
        changed['pid'] = 124
        (self.out / 'parent_receipt.json').write_text(json.dumps(changed), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Copied'):
            v.verify_parent_receipt(self.out, self.protocol)
        (self.out / 'parent_receipt.json').write_bytes(original)
        (self.out / 'worker_finish.json').write_bytes(b'truncated')
        with self.assertRaisesRegex(ValueError, 'digest'):
            v.verify_parent_receipt(self.out, self.protocol)


class CombinationCpuRuntimeArtifactTest(unittest.TestCase):
    def test_actual_cpu_runtime_split_raw_matches_report_without_gpu_verdict(self):
        import torch
        from tests.regression.rollout_combination_gpu_runtime_checks import make_fixture
        from utils.rollout_combination_gpu_runtime import evaluate_combination_case
        from utils.rollout_stage0_runtime import ResourceGuard

        torch.set_num_threads(1)
        model, optimizer, sampler, opt, bank, unit, budget = make_fixture()
        report, generated, entry, raw = evaluate_combination_case(
            model, optimizer, sampler, opt, bank, unit, budget, ResourceGuard(budget, opt.device),
            epoch=10, expected_adam_step=0, tolerances=p.COMPARISON['parameter_gradients'])
        self.assertEqual(report['device'], 'cpu')
        digest = 'a' * 64
        report['protocol_sha256'] = digest
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(p, 'selected_cases', return_value=[unit]), \
                mock.patch.object(v, 'PARAMETER_COUNT', len(raw['parameters'])):
            item = v.save_case(directory, unit, report, generated, entry, raw, protocol_sha256=digest)
            review = v.verify_raw(Path(directory) / item['raw_index']['path'],
                                  case_id=unit['case_id'], protocol_sha256=digest)
            self.assertEqual(review['status'], 'PASS_RAW_COORDINATES_ONLY')
            self.assertNotIn('passed', review)
            for stage in v.STAGES:
                derived = review['stages'][stage]
                summary = report['gradient_comparison'][stage]
                self.assertTrue(p.exact_json(derived['parameters'], summary['parameters']))
                self.assertEqual(derived['coordinate_count'], summary['compared_gradient_elements'])
                self.assertEqual(derived['none_tensors'], summary['disconnected_tensors'])
                self.assertEqual(derived['zero_tensors'], summary['connected_zero_tensors'])
            self.assertEqual(v.array_value_sha256(generated), report['array_value_sha256']['committed'])
            self.assertEqual(v.array_value_sha256(entry), report['array_value_sha256']['entry_history'])
            item['elapsed_case_seconds_including_saving'] = 1.
            with self.assertRaisesRegex(ValueError, 'Actual CUDA'):
                v.verify_case(directory, item, unit, protocol_sha256=digest)


if __name__ == '__main__':
    unittest.main()
