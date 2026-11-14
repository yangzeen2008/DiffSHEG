"""CPU-only independent reviewer checks with synthetic motions, no model."""
import copy
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from assets.verify_v5_rollout_stage0_results import (
    Audit, COMPONENTS, DT, FROZEN_PROTOCOL_SHA256, GRADIENTS, MODULES, ROOT,
    groups, independent_metrics, paired_distances, review, squared_errors,
    independent_auxiliary_metrics, compare_auxiliary_metrics,
    support, verify_case, verify_gradients, verify_same_seed_overlap,
)


def bank():
    return {'aa_mean': np.zeros(141, np.float32), 'aa_std': np.ones(141, np.float32),
            'face_mean': np.zeros(51, np.float32), 'face_std': np.ones(51, np.float32)}


def gradients():
    components = {}
    for index, name in enumerate(GRADIENTS):
        module = {key: {'l2': float(index+1), 'parameter_tensors': count,
                        'connected_tensors': count, 'nonzero_tensors': count}
                  for key, count in zip(MODULES, (1, 1, 1, 549))}
        components[name] = {'loss': float(index+1), 'l2': 2.*(index+1), 'groups': module}
    pairs = []
    for left, right in itertools.combinations(GRADIENTS, 2):
        ratio = components[right]['l2'] / components[left]['l2']
        pairs.append({'left': left, 'right': right, 'groups': {
            key: {'cosine': .5, 'right_to_left_norm_ratio': ratio} for key in ('all',) + MODULES}})
    return {'components': components, 'pairwise': pairs, 'parameter_tensor_count': 552,
            'cpu_storage_bytes': 100, 'zero_or_unused_gradients_are_reported_not_filled_with_fake_connections': True}


class ReviewerChecks(unittest.TestCase):
    def test_import_does_not_import_torch(self):
        command = [sys.executable, '-c',
                   "import sys; import assets.verify_v5_rollout_stage0_results; assert 'torch' not in sys.modules"]
        self.assertEqual(subprocess.run(command, cwd=ROOT, capture_output=True).returncode, 0)

    def test_support_exact_counts_and_disjoint_partition(self):
        for mode, count in (('cold_start', 60), ('self_history', 40)):
            for order in range(4):
                value = support(mode, order)
                self.assertEqual(len(value['full']), count-order if mode == 'cold_start' else count)
                self.assertEqual(len(value['seam']), (3 if mode == 'cold_start' else 4) * max(1, order))
                self.assertFalse(set(value['seam']) & set(value['interior']))
                self.assertEqual(set(value['full']), set(value['seam']) | set(value['interior']))

    def test_identity_losses_and_missing_history_boundary_explicit(self):
        g, f = groups()
        for mode, count in (('cold_start', 60), ('self_history', 40)):
            x = np.zeros((1, count, 192), np.float32)
            values, omitted = independent_metrics(x, x, bank(), mode, g, f)
            self.assertEqual(len(omitted), 0 if mode == 'cold_start' else 12)
            for name, regions in values.items():
                for region in regions.values():
                    self.assertTrue(all(v == 0 for v in region.values()))
                if mode == 'self_history' and name not in ('gesture_pose', 'face_reconstruction'):
                    self.assertEqual(set(regions), {'interior'})

    def test_constant_angular_and_face_velocity_have_physical_dt(self):
        x, gt = np.zeros((1, 60, 192), np.float32), np.zeros((1, 60, 192), np.float32)
        x[0, :, 2] = np.arange(60) * .01
        x[0, :, 141] = np.arange(60) * .02
        values = squared_errors(x, gt, bank())
        self.assertAlmostEqual(float(values['gesture_velocity'].mean()), (.01/DT)**2 / 47, places=9)
        self.assertAlmostEqual(float(values['face_velocity'].mean()), (.02/DT)**2 / 51, places=8)
        self.assertLess(float(values['gesture_acceleration'].mean()), 1e-10)
        self.assertLess(float(values['gesture_jerk'].mean()), 1e-7)
        g, f = groups()
        distance = paired_distances(x, gt, bank(), g, f)
        self.assertAlmostEqual(distance['gesture_rms_radians']['all']**2,
                               float(values['gesture_pose'].mean()), places=12)
        self.assertAlmostEqual(distance['face_rms_coefficients']['face']**2,
                               float(values['face_reconstruction'].mean()), places=12)

    def test_scipy_recompute_matches_original_float32_objectives_on_synthetic_cpu_tensors(self):
        # CPU tensor arithmetic only: no network construction/checkpoint/audio.
        import torch
        from utils.rollout_objectives import compute_rollout_objectives
        torch.set_num_threads(1)
        rng = np.random.default_rng(136)
        stats, g, f = bank(), *groups()
        stats['aa_mean'].fill(1.1)
        stats['aa_std'].fill(.3)
        for mode, count in (('cold_start', 60), ('self_history', 40)):
            x = rng.normal(0, .1, (1, count, 192)).astype(np.float32)
            gt = rng.normal(0, .1, (1, count, 192)).astype(np.float32)
            extra = {} if mode == 'cold_start' else {
                'prediction_history': torch.tensor(rng.normal(0, .1, (1, 20, 192)).astype(np.float32)),
                'target_history': torch.tensor(rng.normal(0, .1, (1, 20, 192)).astype(np.float32))}
            original = compute_rollout_objectives(torch.tensor(x), torch.tensor(gt), unit_kind=mode,
                dt=DT, amplitude_block_frames=10, mean_axis_angle=stats['aa_mean'],
                std_axis_angle=stats['aa_std'], face_mean=stats['face_mean'], face_std=stats['face_std'], **extra)
            expected, _ = independent_metrics(x, gt, stats, mode, g, f)
            audit = Audit()
            for i, name in enumerate(COMPONENTS):
                for region, values in expected[name].items():
                    for group, value in values.items():
                        audit.compare(original['metrics']['component_mse'][name][region][group], value,
                                      mode + '/' + name + '/' + region + '/' + group, order=i % 4, squared=True)
            auxiliary, omitted = independent_auxiliary_metrics(x, gt, stats, mode, g, f,
                target_history=extra['target_history'].numpy() if extra else None)
            compare_auxiliary_metrics(original['metrics'], auxiliary, audit, mode)
            self.assertEqual(len(omitted), 0 if mode == 'cold_start' else 2)
            self.assertEqual(audit.failures, [])

    def test_auxiliary_metrics_known_linear_trajectory_and_pollution_controls(self):
        x, gt = np.zeros((1, 60, 192), np.float32), np.zeros((1, 60, 192), np.float32)
        x[0, :, 2] = np.arange(60) * .01
        x[0, :, 141] = np.arange(60) * .02 - .3
        g, f = groups()
        expected, omitted = independent_auxiliary_metrics(x, gt, bank(), 'cold_start', g, f)
        self.assertEqual(omitted, [])
        first = expected['amplitude']['prediction'][0]
        self.assertAlmostEqual(first['gesture_pairwise_rms_radians']['all']**2,
                               2*np.var(np.arange(10)*.01)/47, places=10)
        self.assertAlmostEqual(first['face_temporal_std_coefficients']['face']**2,
                               np.var(np.arange(10)*.02)/51, places=10)
        self.assertAlmostEqual(expected['face_range']['prediction']['face']['min'], -.3, places=7)
        quantized_max_step = float(np.diff(x[0, :, 2].astype(np.float64)).max())
        self.assertAlmostEqual(expected['max_adjacent_angle_radians']['prediction']['full']['all'], quantized_max_step, places=12)
        for key in ('amplitude', 'face_range', 'max_adjacent_angle_radians'):
            actual, audit = copy.deepcopy(expected), Audit()
            if key == 'amplitude':
                actual[key]['prediction'][0]['gesture_pairwise_rms_radians']['all'] *= 2
            elif key == 'face_range':
                actual[key]['prediction']['face']['min'] += .1
            else:
                actual[key]['prediction']['full']['all'] *= 2
            compare_auxiliary_metrics(actual, expected, audit, 'polluted')
            self.assertTrue(any(key in item['check'] for item in audit.failures))

    def test_gradient_report_consistency_and_corruption_rejected(self):
        report, audit = {'gradients': gradients()}, Audit()
        verify_gradients(report, audit, 'synthetic')
        self.assertEqual(audit.failures, [])
        report['gradients']['pairwise'][0]['groups']['all']['right_to_left_norm_ratio'] *= 2
        verify_gradients(report, audit, 'synthetic_mutated')
        self.assertTrue(audit.failures)

    def test_same_seed_cross_mode_frames_and_corruption(self):
        cases = [{'case_id': mode, 'mode': mode, 'seed': 7, 'source_index': 0}
                 for mode in ('cold_start', 'self_history')]
        cold = np.arange(60*192, dtype=np.float32).reshape(1, 60, 192)
        continuation = np.concatenate((cold[:, 30:], cold[:, :10]), axis=1)
        outputs, audit = {'cold_start': cold, 'self_history': continuation}, Audit()
        checks = verify_same_seed_overlap(cases, outputs, audit)
        self.assertEqual(audit.failures, [])
        self.assertEqual(checks[0]['max_abs_normalized_difference'], 0)
        self.assertFalse(checks[0]['unsaved_warmup_history_independently_verified'])
        outputs['self_history'][0, 0, 0] += 1
        verify_same_seed_overlap(cases, outputs, audit)
        self.assertTrue(audit.failures)

    def test_empty_run_is_incomplete_never_passed(self):
        protocol = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/protocol.json'
        with tempfile.TemporaryDirectory(prefix='stage0-review-synthetic-') as directory:
            report, code = review(directory, protocol)
        self.assertEqual(code, 2)
        self.assertEqual(report['status'], 'INCOMPLETE_NOT_VERIFIED')
        self.assertEqual(report['case_files_reviewed'], 0)
        self.assertEqual(len(report['pending']), 9)
        self.assertFalse(report['training_authorized'])

    def test_cold_case_independent_numeric_check_accepts_and_detects_mutation(self):
        rng = np.random.default_rng(91)
        local = bank()
        local['gt_normalized'] = np.zeros((2, 74, 192), np.float32)
        x = rng.normal(0, .03, (1, 60, 192)).astype(np.float32)
        g, f = groups()
        metrics, _ = independent_metrics(x, local['gt_normalized'][0, :60][None], local, 'cold_start', g, f)
        auxiliary, _ = independent_auxiliary_metrics(x, local['gt_normalized'][0, :60][None], local, 'cold_start', g, f)
        case = {'case_id': 'synthetic', 'mode': 'cold_start', 'seed': 7, 'source_index': 0,
                'warmup_window_indices': [], 'window_indices': [0, 1, 2, 3], 'score_relative_frames': [0, 60]}
        grad = gradients()
        for i, name in enumerate(COMPONENTS):
            grad['components'][name]['loss'] = metrics[name]['full']['all' if i < 4 else 'face']
        report = {'case': case, 'protocol_sha256': FROZEN_PROTOCOL_SHA256, 'state_unchanged': True,
                  'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
                  'execution_state_sha256': '0'*64, 'window_seeds': [7, 8, 9, 10],
                  'parity_max_abs_by_window': [0]*4,
                  'local_gradient_ownership': [{'local_gradient_l1': n, 'lookahead_output_gradient_max': 0}
                                               for n in (5760, 1920, 1920, 1920)],
                  'later_to_earlier_history_gradient_l1': [1., 2., 3.],
                  'sampler_counts': {'rk4_steps_per_window': 50, 'nfe_per_complete_window': 200,
                                     'gradient_windows': 4, 'warmup_windows': 0,
                                     'forward_network_calls': 800, 'model_forward_calls_total': 8000},
                  'objective_definition': {'unit_kind': 'cold_start', 'dt_seconds': DT,
                                            'history_frames': 0, 'committed_frames': 60, 'quality_thresholds': None,
                                            'angular_convention': 'preceding_body_log_then_untransported_component_differences',
                                            'gesture_reduction': 'mean_squared_vector_norm', 'face_reduction': 'coefficient_mse',
                                            'amplitude_block_frames': 10, 'seams_in_committed': [30, 40, 50]},
                  'gradients': grad, 'metrics': {'component_mse': metrics, **auxiliary},
                  'supports': {name: {region: {'count': len(ends), 'committed_endpoints': ends}
                                      for region, ends in support('cold_start', i % 4).items()}
                               for i, name in enumerate(COMPONENTS)},
                  'cfm_loss_log': {'loss_model_pred': grad['components']['cfm_main']['loss'],
                                   'final_loss': grad['components']['original_total']['loss']}}
        protocol, audit = {'budget': {'cpu_gradient_storage_bytes': 1000}}, Audit()
        verify_case(case, report, x, local, protocol, audit, g, f)
        self.assertEqual(audit.failures, [])
        report['metrics']['component_mse']['gesture_jerk']['interior']['left_arm'] *= 2
        verify_case(case, report, x, local, protocol, audit, g, f)
        self.assertTrue(any('gesture_jerk/interior/left_arm' in fail['check'] for fail in audit.failures))


if __name__ == '__main__':
    unittest.main()
