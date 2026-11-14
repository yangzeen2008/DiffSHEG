"""Adversarial decision tests only; all scores are labelled synthetic fixtures."""
from pathlib import Path
import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import c010_arm_screen_gate as gate

PLAN = gate.load_protocol()


def fixture():
    def metrics(candidate):
        return dict(target_sha256='1'*64, conditions_sha256='2'*64, noise_sha256='3'*64,
                    capture_sha256=('5' if candidate else '4')*64,
                    native173={key: .81 if candidate else 1. for key in gate.native_fields()},
                    segment_errors={key: .9 if candidate else 1. for key in gate.segment_fields()},
                    world_hand_errors={key: .9 if candidate else 1. for key in gate.world_fields()},
                    self_motion={key: dict(prediction_energy=3.24 if candidate else 4., target_energy=2.)
                                 for key in gate.self_fields()})
    cases = [dict(clip=source['clip'], source_speaker_id=source['source_speaker_id'], seed=seed,
                  window_indices=source['window_indices'],
                  endpoint_update=8, protected_values_equal=True,
                  protected_coverage=dict(committed=10080, history=10080, stages=4569600),
                  baseline=metrics(False), candidate=metrics(True))
             for source in PLAN['data']['development'] for seed in source['noise_seeds']]
    return dict(schema=gate.SCHEMA, origin='synthetic_fixture', protocol_sha256=gate.PROTOCOL_SHA256,
                parent_checkpoint_sha256=PLAN['parent']['expected_checkpoint_sha256_from_archive'],
                motion_cache_id=PLAN['data']['motion_cache_id'],
                definition=dict(unit_kind='cold_start', dt_seconds=1/15, committed_frames=60,
                                seams=[30, 40, 50], amplitude_block_frames=10,
                                angular_convention='preceding_body_log_then_untransported_component_differences'),
                precision='float32', cases=cases,
                runtime=dict(optimizer_updates=8, discarded_smoke_updates=0, endpoint_update=8,
                             errors=[], resources_closed=True, candidate_full_history_gradient=True,
                             reference_independent=True, parent_parameters_and_buffers_unchanged=True,
                             owner_seconds=100, worker_seconds=95, training_seconds=60, development_seconds=30,
                             peak_GPU_allocated_bytes=1, peak_GPU_reserved_bytes=1,
                             peak_tree_RSS_bytes=1, output_bytes=1, log_bytes=1,
                             actual_full_field_calls_including_recompute=51200,
                             training_monitor_updates=[0, 4, 8],
                             update_source_speaker_ids=[1, 2, 3, 4, 1, 2, 3, 4]))


class DecisionChecks(unittest.TestCase):
    def decide(self, payload):
        return gate.evaluate(payload, PLAN)

    def test_complete_synthetic_joint_gain_is_never_real_pass(self):
        result = self.decide(fixture())
        self.assertEqual(result['gate_decision'], 'DEVELOPMENT_SCREEN_PASS_ONLY')
        self.assertEqual(result['status'], 'SYNTHETIC_TEST_ONLY')
        self.assertEqual(result['evidence_origin'], 'synthetic_fixture')
        self.assertFalse(result['default_promotion'])
        self.assertFalse(result['independent_confirmation'])

    def test_exact_legacy_and_required_coverage_sizes(self):
        self.assertEqual(len(gate.native_fields()), 173)
        self.assertEqual(len(gate.self_fields()), 72)
        self.assertEqual(len(gate.segment_fields()), 64)
        self.assertEqual(len(gate.world_fields()), 52)

    def test_empty_or_missing_case_is_incomplete(self):
        self.assertEqual(self.decide({})['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')
        data = fixture()
        data['cases'].pop()
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_duplicate_and_unknown_case_cannot_replace_coverage(self):
        for unknown in (False, True):
            data = fixture()
            if unknown:
                data['cases'][0]['seed'] = 999
            else:
                data['cases'][0] = copy.deepcopy(data['cases'][1])
            self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_bad_field_types_nonfinite_and_negative_values(self):
        for value in (None, True, '0.1', float('nan'), float('inf'), -1):
            with self.subTest(value=value):
                data = fixture()
                key = next(iter(gate.native_fields()))
                data['cases'][0]['candidate']['native173'][key] = value
                self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_world_and_segment_coverage_are_required_not_optional(self):
        for field in ('world_hand_errors', 'segment_errors', 'self_motion', 'native173'):
            data = fixture()
            data['cases'][0]['candidate'][field].pop(next(iter(data['cases'][0]['candidate'][field])))
            self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_one_local_regression_is_not_hidden_by_average_gain(self):
        data = fixture()
        key = 'component_mse/gesture_pose/full/right_arm'
        data['cases'][0]['candidate']['native173'][key] = 1.00000000001
        result = self.decide(data)
        self.assertEqual(result['gate_decision'], 'REGRESSION_STOP')
        self.assertEqual(len(result['regressions']), 1)

    def test_world_space_and_first_window_regressions_also_stop(self):
        for field in ('world_hand_errors', 'segment_errors'):
            data = fixture()
            key = sorted(data['cases'][0]['candidate'][field])[0]
            data['cases'][0]['candidate'][field][key] = 1.01
            self.assertEqual(self.decide(data)['gate_decision'], 'REGRESSION_STOP')

    def test_reference_protection_requires_full_coverage_and_equality(self):
        data = fixture()
        data['cases'][0]['protected_coverage']['stages'] -= 1
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')
        data = fixture()
        data['cases'][0]['protected_values_equal'] = False
        self.assertEqual(self.decide(data)['gate_decision'], 'REGRESSION_STOP')

    def test_runtime_failure_and_wrong_endpoint_precede_science(self):
        mutations = [('optimizer_updates', 4), ('optimizer_updates', True), ('endpoint_update', 4),
                     ('discarded_smoke_updates', 1), ('resources_closed', False),
                     ('candidate_full_history_gradient', False), ('reference_independent', False),
                     ('parent_parameters_and_buffers_unchanged', False), ('owner_seconds', 7201),
                     ('actual_full_field_calls_including_recompute', 64001),
                     ('actual_full_field_calls_including_recompute', 44000),
                     ('training_monitor_updates', [0, 8])]
        for key, value in mutations:
            data = fixture()
            data['runtime'][key] = value
            self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP', key)

    def test_parent_precision_noise_and_gt_mismatch_are_incomplete(self):
        data = fixture()
        data['precision'] = 'float64'
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')
        data = fixture()
        data['parent_checkpoint_sha256'] = '0'*64
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')
        for key in ('noise_sha256', 'target_sha256', 'conditions_sha256'):
            data = fixture()
            data['cases'][0]['candidate'][key] = 'f'*64
            self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_across_seed_target_change_is_not_a_matched_source(self):
        data = fixture()
        for arm in ('baseline', 'candidate'):
            data['cases'][1][arm]['target_sha256'] = 'f'*64
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_lower_jerk_without_amplitude_gain_is_insufficient(self):
        data = fixture()
        for row in data['cases']:
            for arm in gate.ARMS:
                row['candidate']['native173'][gate.FULL_AMPLITUDE+arm] = 1.
        self.assertEqual(self.decide(data)['gate_decision'], 'NO_MEANINGFUL_JOINT_GAIN_STOP')

    def test_amplitude_shrinkage_regression_is_not_jerk_success(self):
        data = fixture()
        for row in data['cases']:
            for arm in gate.ARMS:
                row['candidate']['native173'][gate.FULL_AMPLITUDE+arm] = 1.1
        self.assertEqual(self.decide(data)['gate_decision'], 'REGRESSION_STOP')

    def test_zero_amplitude_error_is_preserved_without_division(self):
        data = fixture()
        for row in data['cases']:
            for arm in gate.ARMS:
                for name in ('baseline', 'candidate'):
                    row[name]['native173'][gate.FULL_AMPLITUDE+arm] = 0.
        result = self.decide(data)
        self.assertEqual(result['gate_decision'], 'DEVELOPMENT_SCREEN_PASS_ONLY')
        amplitudes = [r for r in result['benefit_checks'] if r['metric'].startswith('amplitude_')]
        self.assertTrue(all(r['reduction'] is None for r in amplitudes))

    def test_zero_baseline_jerk_cannot_invent_jitter_reduction(self):
        data = fixture()
        for row in data['cases']:
            for arm in gate.ARMS:
                for name in ('baseline', 'candidate'):
                    row[name]['self_motion'][f'gesture_jerk/interior/{arm}']['prediction_energy'] = 0.
        self.assertEqual(self.decide(data)['gate_decision'], 'NO_MEANINGFUL_JOINT_GAIN_STOP')

    def test_energy_pooling_blocks_mean_of_seed_RMS_false_gain(self):
        data = fixture()
        for i, row in enumerate(data['cases']):
            for arm in gate.ARMS:
                key = f'gesture_jerk/interior/{arm}'
                row['baseline']['self_motion'][key]['prediction_energy'] = (1., 9.)[i % 2]
                row['candidate']['self_motion'][key]['prediction_energy'] = (0., 9.61)[i % 2]
        result = self.decide(data)
        self.assertEqual(result['gate_decision'], 'NO_MEANINGFUL_JOINT_GAIN_STOP')
        self.assertAlmostEqual(result['benefit_checks'][0]['baseline'], math.sqrt(5))
        self.assertAlmostEqual(result['benefit_checks'][0]['candidate'], math.sqrt(4.805))

    def test_cannot_drop_a_failed_side_or_use_other_endpoint(self):
        data = fixture()
        for row in data['cases']:
            row['candidate']['self_motion']['gesture_jerk/interior/right_arm']['prediction_energy'] = 4.
        self.assertEqual(self.decide(data)['gate_decision'], 'NO_MEANINGFUL_JOINT_GAIN_STOP')
        data['cases'][0]['endpoint_update'] = 4
        self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP')

    def test_wrong_cache_frames_units_and_impossible_clocks_fail_closed(self):
        for change in ('cache', 'frames', 'units', 'clock', 'worker'):
            data = fixture()
            if change == 'cache':
                data['motion_cache_id'] = 'other'
            elif change == 'frames':
                data['cases'][0]['window_indices'] = [1, 2, 3, 4]
            elif change == 'units':
                data['definition']['dt_seconds'] = 1/30
            elif change == 'clock':
                data['runtime']['owner_seconds'] = 80
            else:
                data['runtime']['owner_seconds'] = 7100
                data['runtime']['worker_seconds'] = 7000
            self.assertEqual(self.decide(data)['gate_decision'], 'INCOMPLETE_OR_RUNTIME_STOP', change)

    def test_json_reader_rejects_duplicate_keys_and_nan(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad.json'
            for text in ('{"origin":1,"origin":2}', '{"x":NaN}'):
                path.write_text(text, encoding='utf-8')
                with self.assertRaises(gate.EvidenceError):
                    gate.read_json(path)

    def test_cli_labels_synthetic_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            src, out = Path(folder)/'fixture.json', Path(folder)/'out.json'
            src.write_text(json.dumps(fixture(), allow_nan=False), encoding='utf-8')
            command = [sys.executable, '-B', '-X', 'utf8', str(ROOT/'utils/c010_arm_screen_gate.py'),
                       '--input', str(src), '--out', str(out)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            before = out.read_bytes()
            self.assertEqual(json.loads(before)['status'], 'SYNTHETIC_TEST_ONLY')
            again = subprocess.run(command, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(out.read_bytes(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
