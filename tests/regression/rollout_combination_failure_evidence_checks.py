"""Pure NumPy failure-artifact controls: no model, torch, GPU or checkpoint."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from assets import rollout_combination_failure_evidence as evidence

SHA = 'a' * 64


def fixture(mode='cold_start'):
    names = ('active', 'zero', 'disconnected', 'old_only', 'aux_only', 'cancellation')
    old = (np.array([1, -2, 3], np.float32), np.zeros(3, np.float32), None,
           np.ones(3, np.float32), None, np.ones(3, np.float32))
    aux = (np.array([.25, .5, -.5], np.float32), np.zeros(3, np.float32), None,
           None, np.ones(3, np.float32), -np.ones(3, np.float32))
    total = tuple(None if a is None and b is None else (np.zeros(3, np.float32) if a is None else a.copy())
                  + (np.zeros(3, np.float32) if b is None else b) for a, b in zip(old, aux))
    descriptors = [dict(name=name, shape=[3], dtype='float32', numel=3) for name in names]
    raw = {'schema': 'raw_gradient_payload_v1', 'parameters': descriptors, 'gradients': {
        branch: {stage: dict(zip(names, copy.deepcopy(values)))
                 for stage, values in zip(evidence.STAGES, (old, aux, total))} for branch in evidence.BRANCHES}}
    wanted = evidence.COUNTS[mode]
    phases = {'normal': wanted['normal'], 'original_combined': 0, 'original_reference': 0,
              'combined.forward': wanted['forward'], 'combined.vjp': 800,
              'reference.forward': wanted['forward'],
              **{'reference.vjp.' + name: 800 for name in evidence.COMPONENTS}}
    case = {'mode': mode, 'case_id': 'open_training/144123/' + mode, 'seed': 144123}
    hashes = {'model': '1' * 64, 'adam': '2' * 64, 'execution': '3' * 64}
    report = {'case': case, 'gates': {name: {'evaluated': True, 'matches': True} for name in evidence.GATE_NAMES},
              'normal_checkpoint_max_abs_by_path': {branch: [0., 0., 0., 0.] for branch in evidence.BRANCHES},
              'original_loss': {branch: 1.25 for branch in evidence.BRANCHES},
              'endpoint_losses_by_path': {branch: {name: float(index) for index, name in enumerate(evidence.COMPONENTS)}
                                          for branch in evidence.BRANCHES},
              'b1_sha256': {branch: '4' * 64 for branch in evidence.BRANCHES},
              'state_observations': {'before': hashes, 'after': dict(hashes), 'unchanged': True},
              'field_call_phases': phases,
              'counts_actual': {'total_field_calls': wanted['total'], 'cfm_forward_calls_outside_guard': 2,
                                'cfm_parameter_vjps_outside_guard': 2, 'combined_rollout_parameter_vjps': 1,
                                'reference_rollout_parameter_vjps': 8}}
    outputs = {branch: {'completed': True, 'entry_is_none': mode == 'cold_start',
                        'generated': np.zeros((1, 60 if mode == 'cold_start' else 40, 192), np.float32),
                        'entry': None if mode == 'cold_start' else np.zeros((1, 20, 192), np.float32)}
               for branch in evidence.BRANCHES}
    return {'diagnostic_report': report, 'raw_gradient_payload': raw, 'outputs_by_path': outputs}


def unclaimed(payload):
    payload['diagnostic_report']['gates'] = {name: {'evaluated': False, 'matches': False} for name in evidence.GATE_NAMES}


class FailureEvidenceChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, payload=None, **kwargs):
        payload = fixture() if payload is None else payload
        return evidence.write_failure_evidence(self.base / 'evidence', payload, protocol_sha256=SHA,
                                               check=lambda: None, expected_parameters=6, **kwargs)

    def inspect(self, path, **kwargs):
        return evidence.verify_failure_evidence(path, protocol_sha256=SHA, expected_parameters=6, **kwargs)

    def metadata(self, path, edit):
        manifest = json.loads(path.read_text())
        target = path.parent / manifest['metadata']['path']
        report = json.loads(target.read_text())
        edit(report)
        target.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
        binding = dict(path=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest(), bytes=target.stat().st_size)
        manifest['metadata'] = binding
        manifest['files'][target.name] = binding
        manifest['artifact_bytes_before_manifest'] = sum(item['bytes'] for item in manifest['files'].values())
        path.write_text(json.dumps(manifest), encoding='utf-8')

    def test_full_cold_and_self_capture_never_accept_science(self):
        for mode in evidence.COUNTS:
            with self.subTest(mode=mode):
                payload = fixture(mode)
                path = evidence.write_failure_evidence(self.base / mode, payload, protocol_sha256=SHA,
                                                       check=lambda: None, expected_parameters=6)
                result = self.inspect(path, expected_case=payload['diagnostic_report']['case'])
                self.assertTrue(result['passed'], result)
                self.assertTrue(result['complete_raw_maps'])
                self.assertTrue(result['complete_paired_outputs'])
                self.assertEqual(result['observed_equivalence'], 'ALL_RECONSTRUCTED_GATES_MATCH')
                self.assertIs(result['accepted'], False)
                self.assertIs(result['scientific_passed'], False)
                self.assertIs(result['training_authorized'], False)
                self.assertEqual(result['optimizer_updates'], 0)
                self.assertEqual(result['artifact_file_bytes'], sum(p.stat().st_size for p in path.parent.rglob('*') if p.is_file()))

    def test_parameter_rows_retain_none_and_connected_zero(self):
        result = self.inspect(self.save())
        cells = result['map_cells']['combined']['original_total']
        self.assertEqual(cells[2]['kind'], 'disconnected')
        self.assertEqual(cells[1]['kind'], 'array')
        self.assertIs(cells[1]['connected_zero'], True)
        self.assertEqual(len(result['parameter_comparisons']['total']), 6)
        self.assertTrue(all(row['matches'] for branch in evidence.BRANCHES for row in result['closure'][branch]))

    def test_failed_coordinate_preserved_without_math_short_circuit(self):
        payload = fixture()
        unclaimed(payload)
        for stage in evidence.STAGES:
            payload['raw_gradient_payload']['gradients']['combined'][stage]['active'][1] += .2
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['observed_equivalence'], 'FAILED')
        self.assertTrue(all(not result['gates']['gradient.' + stage]['matches'] for stage in evidence.STAGES))
        self.assertEqual(result['parameter_comparisons']['original_total'][0]['mismatch_flat_indices'], [1])
        self.assertEqual(len(result['closure']['reference']), 6)

    def test_claimed_false_pass_rejected(self):
        payload = fixture()
        payload['raw_gradient_payload']['gradients']['combined']['total']['active'][0] += .1
        result = self.inspect(self.save(payload))
        self.assertFalse(result['passed'])
        self.assertIn('gradient.total', result['claim_disagreements'])
        self.assertEqual(result['observed_equivalence'], 'FAILED')

    def test_partial_unavailable_is_not_none(self):
        payload = fixture()
        unclaimed(payload)
        del payload['raw_gradient_payload']['gradients']['reference']['total']['active']
        del payload['raw_gradient_payload']['gradients']['combined']['rollout_weighted']
        del payload['outputs_by_path']['reference']
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertFalse(result['complete_raw_maps'])
        self.assertFalse(result['complete_paired_outputs'])
        self.assertEqual(result['map_cells']['reference']['total'][0]['kind'], 'unavailable')
        self.assertEqual(result['map_cells']['reference']['original_total'][2]['kind'], 'disconnected')
        self.assertFalse(result['gates']['gradient.total']['evaluated'])

    def test_unperformed_runtime_comparison_can_be_derived_fresh(self):
        payload = fixture()
        unclaimed(payload)
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertEqual(set(result['additionally_evaluated_gates']), set(evidence.GATE_NAMES))

    def test_availability_claims_must_match_actual_parameter_coverage(self):
        payload = fixture()
        unclaimed(payload)
        payload['diagnostic_report']['raw_availability'] = {
            branch: {stage: {'status': 'available', 'parameters_captured': 6} for stage in evidence.STAGES}
            for branch in evidence.BRANCHES}
        del payload['raw_gradient_payload']['gradients']['combined']['total']['active']
        result = self.inspect(self.save(payload))
        self.assertFalse(result['passed'])
        self.assertIn('captured-parameter count', result['errors'][-1]['reason'])

    def test_early_reference_accumulator_is_separate_blocked_observation(self):
        payload = fixture()
        unclaimed(payload)
        raw = payload['raw_gradient_payload']
        del raw['gradients']['reference']['rollout_weighted']
        partial = {item['name']: None for item in raw['parameters']}
        partial['active'] = np.zeros(3, np.float32)
        raw['partial_gradients'] = {'reference': {'rollout_weighted': partial}}
        availability = {branch: {stage: {'status': 'available', 'parameters_captured': 6, 'semantics': 'complete_vector'}
                                 for stage in evidence.STAGES} for branch in evidence.BRANCHES}
        availability['reference']['rollout_weighted'] = {
            'status': 'partial', 'parameters_captured': 1, 'semantics': 'partial_accumulator'}
        payload['diagnostic_report']['raw_availability'] = availability
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertFalse(result['complete_raw_maps'])
        self.assertFalse(result['gates']['gradient.rollout_weighted']['evaluated'])
        self.assertTrue(all(not row['evaluated'] for row in result['closure']['reference']))
        self.assertTrue(all(row['kind'] == 'unavailable' for row in result['map_cells']['reference']['rollout_weighted']))
        partial_rows = result['partial_map_cells']['reference']['rollout_weighted']
        self.assertEqual(partial_rows[0]['kind'], 'array')
        self.assertEqual(partial_rows[2]['kind'], 'unavailable')
        self.assertEqual(result['observed_equivalence'], 'UNAVAILABLE')

    def test_nonfinite_unmerged_endpoint_is_saved_without_weighted_reclassification(self):
        payload = fixture()
        unclaimed(payload)
        raw = payload['raw_gradient_payload']
        del raw['gradients']['reference']['rollout_weighted']
        raw['endpoint_observations'] = {'gesture_jerk': {
            'active': np.array([np.nan, np.inf, -np.inf], np.float32),
            'disconnected': None}}
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertFalse(result['complete_raw_maps'])
        self.assertFalse(result['gates']['gradient.rollout_weighted']['evaluated'])
        self.assertTrue(all(not row['evaluated'] for row in result['closure']['reference']))
        self.assertEqual(result['endpoint_observation_status'], 'NONFINITE_PARTIAL_OBSERVATIONS_ONLY')
        rows = result['endpoint_map_cells']['gesture_jerk']
        self.assertEqual(rows[0]['nonfinite'], {'nan': 1, '+inf': 1, '-inf': 1})
        self.assertEqual(rows[2]['kind'], 'unavailable')
        self.assertEqual(rows[0]['semantics'], 'UNMERGED_ENDPOINT_VJP_OBSERVATION_ONLY')
        self.assertTrue(all(row['kind'] == 'unavailable' for row in result['map_cells']['reference']['rollout_weighted']))

    def test_endpoint_observation_files_share_total_storage_budget(self):
        payload = fixture()
        payload['raw_gradient_payload']['endpoint_observations'] = {
            'gesture_jerk': {'active': np.ones(3, np.float32)}}
        path = self.save(payload)
        manifest = json.loads(path.read_text())
        endpoint = manifest['endpoint_raw']['gesture_jerk'][0]
        self.assertIn(endpoint['file']['path'], manifest['files'])
        result = self.inspect(path)
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['available_endpoint_observation_tensors'], 1)
        self.assertEqual(result['raw_array_bytes'], manifest['raw_array_bytes'])
        self.assertEqual(result['artifact_file_bytes'], sum(p.stat().st_size for p in path.parent.rglob('*') if p.is_file()))

    def test_incomplete_output_completion_prevents_full_coverage_label(self):
        payload = fixture()
        payload['outputs_by_path']['reference']['completed'] = False
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertFalse(result['complete_paired_outputs'])
        self.assertEqual(result['observed_equivalence'], 'UNAVAILABLE')

    def test_huge_json_integer_and_malformed_output_are_safe_rejections(self):
        payload = fixture()
        unclaimed(payload)
        payload['diagnostic_report']['original_loss']['combined'] = 10**400
        payload['diagnostic_report']['normal_checkpoint_max_abs_by_path']['combined'][0] = 10**400
        path = self.save(payload)
        result = self.inspect(path)
        self.assertTrue(result['passed'], result)
        self.assertFalse(result['gates']['original_loss_exact']['matches'])
        self.assertFalse(result['gates']['normal_checkpoint_parity']['matches'])
        manifest = json.loads(path.read_text())
        manifest['outputs']['combined']['entry'] = None
        path.write_text(json.dumps(manifest))
        result = self.inspect(path)
        self.assertFalse(result['passed'])
        self.assertIn('Paired output cell', result['errors'][-1]['reason'])

    def test_wrong_dtype_numeric_observation_still_uses_one_mib_chunks(self):
        array = np.zeros((1 << 20) // 8 + 3, np.float64)
        chunks = list(evidence._chunks(array))
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(block.nbytes <= 1 << 20 for _, block in chunks))

    def test_nan_infinity_preserved_and_each_parameter_audited(self):
        payload = fixture()
        unclaimed(payload)
        values = payload['raw_gradient_payload']['gradients']['combined']['original_total']
        values['active'] = np.array([np.nan, np.inf, -np.inf], np.float32)
        values['old_only'] = np.array([np.inf, 1, 1], np.float32)
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['observed_equivalence'], 'FAILED')
        self.assertEqual(result['map_cells']['combined']['original_total'][0]['nonfinite'], {'nan': 1, '+inf': 1, '-inf': 1})
        self.assertFalse(result['parameter_comparisons']['original_total'][3]['matches'])

    def test_none_zero_and_tiny_nonzero_class_are_strict(self):
        payload = fixture()
        unclaimed(payload)
        values = payload['raw_gradient_payload']['gradients']['combined']['original_total']
        values['disconnected'] = np.zeros(3, np.float32)
        values['zero'][0] = 1e-8  # inside coordinate atol, but zero class differs
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        rows = result['parameter_comparisons']['original_total']
        self.assertFalse(rows[2]['matches'])
        self.assertFalse(rows[1]['zero_classification_matches'])

    def test_wrong_dtype_and_shape_are_failure_not_silent_cast(self):
        payload = fixture()
        unclaimed(payload)
        values = payload['raw_gradient_payload']['gradients']['combined']['original_total']
        values['active'] = values['active'].astype(np.float64)
        values['zero'] = np.zeros((1, 3), np.float32)
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertFalse(result['map_cells']['combined']['original_total'][0]['shape_dtype_matches'])
        self.assertFalse(result['parameter_comparisons']['original_total'][1]['matches'])

    def test_total_closure_detects_same_wrong_totals(self):
        payload = fixture()
        for branch in evidence.BRANCHES:
            payload['raw_gradient_payload']['gradients'][branch]['total']['active'][0] += .1
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'], result)
        self.assertTrue(result['gates']['gradient.total']['matches'])
        self.assertFalse(result['closure']['combined'][0]['matches'])
        self.assertEqual(result['observed_equivalence'], 'FAILED')

    def test_paired_generated_and_entry_bitwise_failures(self):
        payload = fixture('self_history')
        unclaimed(payload)
        payload['outputs_by_path']['combined']['generated'][0, 0, 0] = -0.
        payload['outputs_by_path']['reference']['entry'][0, 0, 0] = 1e-8
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertFalse(result['gates']['generated_bitwise']['matches'])
        self.assertFalse(result['gates']['entry_bitwise']['matches'])

    def test_nonfinite_and_exact_scalar_pairs(self):
        payload = fixture()
        unclaimed(payload)
        report = payload['diagnostic_report']
        report['original_loss']['combined'] = float('nan')
        report['endpoint_losses_by_path']['reference']['gesture_jerk'] += 1e-12
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertFalse(result['gates']['original_loss_exact']['finite'])
        self.assertFalse(result['gates']['endpoint_losses_exact']['components']['gesture_jerk']['matches'])

    def test_missing_and_malformed_scalar_branch_is_unevaluated(self):
        payload = fixture()
        unclaimed(payload)
        payload['diagnostic_report']['endpoint_losses_by_path']['reference'] = None
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertFalse(result['gates']['endpoint_losses_exact']['evaluated'])

    def test_b1_state_parity_failure_matrix_preserved(self):
        payload = fixture()
        unclaimed(payload)
        report = payload['diagnostic_report']
        report['b1_sha256']['reference'] = '5' * 64
        report['state_observations']['after']['execution'] = '6' * 64
        report['normal_checkpoint_max_abs_by_path']['combined'][0] = 1.1e-5
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        for gate in ('b1_bitwise', 'state_unchanged', 'normal_checkpoint_parity'):
            self.assertTrue(result['gates'][gate]['evaluated'])
            self.assertFalse(result['gates'][gate]['matches'])

    def test_partial_actual_counts_are_known_failure_not_filled_expected(self):
        payload = fixture()
        unclaimed(payload)
        report = payload['diagnostic_report']
        report['field_call_phases'] = {'normal': 123}
        report['counts_actual']['total_field_calls'] = 123
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertTrue(result['gates']['field_counts_exact']['evaluated'])
        self.assertFalse(result['gates']['field_counts_exact']['matches'])
        self.assertEqual(result['gates']['field_counts_exact']['actual_field_calls'], 123)
        self.assertFalse(result['complete_field_call_coverage'])

    def test_cfm_and_vjp_actual_counts_strict(self):
        payload = fixture()
        unclaimed(payload)
        payload['diagnostic_report']['counts_actual']['cfm_forward_calls_outside_guard'] = 3
        payload['diagnostic_report']['counts_actual']['reference_rollout_parameter_vjps'] = 7
        result = self.inspect(self.save(payload))
        self.assertTrue(result['passed'])
        self.assertFalse(result['gates']['field_counts_exact']['matches'])

    def test_hash_tampering_rejects(self):
        path = self.save()
        target = next((path.parent / 'raw').rglob('*.npy'))
        with target.open('ab') as stream:
            stream.write(b'tamper')
        result = self.inspect(path)
        self.assertFalse(result['passed'])
        self.assertFalse(result['artifact_integrity_valid'])

    def test_manifest_acceptance_bool_or_update_promotion_rejects(self):
        path = self.save()
        manifest = json.loads(path.read_text())
        manifest['accepted'] = True
        path.write_text(json.dumps(manifest))
        self.assertFalse(self.inspect(path)['passed'])

    def test_gate_integer_true_rejected(self):
        path = self.save()
        self.metadata(path, lambda report: report['gates']['gradient.total'].update(matches=1))
        self.assertFalse(self.inspect(path)['passed'])

    def test_unindexed_and_path_escape_rejected(self):
        path = self.save()
        (path.parent / 'unindexed').write_bytes(b'unindexed')
        self.assertFalse(self.inspect(path)['passed'])
        (path.parent / 'unindexed').unlink()
        manifest = json.loads(path.read_text())
        manifest['metadata']['path'] = '../outside.json'
        path.write_text(json.dumps(manifest))
        self.assertFalse(self.inspect(path)['passed'])

    def test_actual_file_cap_includes_npy_headers_and_json(self):
        with self.assertRaises(evidence.EvidenceBudgetStop):
            self.save(max_bytes=150)
        base = self.base / 'evidence'
        self.assertFalse((base / 'failure_manifest.json').exists())
        self.assertTrue(any(base.rglob('*.partial')))
        self.assertLessEqual(sum(p.stat().st_size for p in base.rglob('*') if p.is_file()), 150)

    def test_callback_deadline_error_propagates_and_no_manifest_seal(self):
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls == 8:
                raise ValueError('deadline')
        with self.assertRaises(evidence.EvidenceBudgetStop):
            evidence.write_failure_evidence(self.base / 'evidence', fixture(), protocol_sha256=SHA,
                                             check=check, expected_parameters=6)
        self.assertFalse((self.base / 'evidence' / 'failure_manifest.json').exists())
        self.assertTrue(any((self.base / 'evidence').rglob('*.partial')))

    def test_late_deadline_rolls_back_manifest_seal(self):
        base = self.base / 'evidence'
        def check():
            if (base / 'failure_manifest.json').exists():
                raise TimeoutError('late deadline')
        with self.assertRaises(evidence.EvidenceBudgetStop):
            evidence.write_failure_evidence(base, fixture(), protocol_sha256=SHA,
                                             check=check, expected_parameters=6)
        self.assertFalse((base / 'failure_manifest.json').exists())
        self.assertTrue((base / 'failure_manifest.json.partial').exists())

    def test_manifest_bytes_are_inside_total_storage_cap(self):
        payload = fixture()
        path = self.save(payload)
        manifest = json.loads(path.read_text())
        cap = manifest['artifact_bytes_before_manifest'] + 1
        base = self.base / 'second'
        with self.assertRaises(evidence.EvidenceBudgetStop):
            evidence.write_failure_evidence(base, payload, protocol_sha256=SHA,
                                             check=lambda: None, expected_parameters=6, max_bytes=cap)
        self.assertFalse((base / 'failure_manifest.json').exists())
        self.assertTrue((base / 'failure_manifest.json.partial').exists())
        self.assertLessEqual(sum(p.stat().st_size for p in base.rglob('*') if p.is_file()), cap)

    def test_verifier_callback_valueerror_never_becomes_reject_or_pass(self):
        path = self.save()
        def stop():
            raise ValueError('deadline')
        with self.assertRaises(evidence.EvidenceBudgetStop):
            self.inspect(path, check=stop)

    def test_observed_resource_stop_refuses_export_despite_recovered_callback(self):
        stop = {'type': 'ResourceStop', 'message': 'field cap', 'stage': 'reference_vjp'}
        observations = [('flag', {'resource_stopped': True}, {}),
                        ('primary', {'primary_error': stop}, {}),
                        ('secondary', {'secondary_errors': [stop]}, {}),
                        ('argument_primary', {}, {'primary_error': stop}),
                        ('argument_secondary', {}, {'secondary_errors': [stop]})]
        for name, metadata, kwargs in observations:
            with self.subTest(name=name):
                payload = fixture()
                payload['diagnostic_report'].update(metadata)
                target = self.base / name
                calls = []
                with self.assertRaisesRegex(ValueError, 'Export after an observed'):
                    evidence.write_failure_evidence(target, payload, protocol_sha256=SHA,
                        check=lambda: calls.append('current budget passes'), expected_parameters=6, **kwargs)
                self.assertTrue(calls)
                self.assertFalse(target.exists())

    def test_resource_stopped_flag_requires_exact_boolean(self):
        payload = fixture()
        payload['diagnostic_report']['resource_stopped'] = 0
        with self.assertRaises(ValueError):
            self.save(payload)
        self.assertFalse((self.base / 'evidence').exists())

    def test_nonresource_failure_remains_exportable_with_false_stop_flag(self):
        payload = fixture()
        payload['diagnostic_report']['resource_stopped'] = False
        payload['diagnostic_report']['primary_error'] = {'type': 'ValueError', 'message': 'equivalence', 'stage': 'joint_gate'}
        self.assertTrue(self.inspect(self.save(payload))['passed'])

    def test_required_callback_exclusive_output_and_unsafe_array(self):
        with self.assertRaises(ValueError):
            evidence.write_failure_evidence(self.base / 'evidence', fixture(), protocol_sha256=SHA,
                                             check=None, expected_parameters=6)
        path = self.save()
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(path.read_bytes(), before)
        payload = fixture()
        payload['raw_gradient_payload']['gradients']['combined']['original_total']['active'] = np.array(['unsafe'], object)
        with self.assertRaises(ValueError):
            evidence.write_failure_evidence(self.base / 'unsafe', payload, protocol_sha256=SHA,
                                             check=lambda: None, expected_parameters=6)

    def test_noncontiguous_arrays_stream_as_bounded_numeric_npy(self):
        payload = fixture()
        array = np.arange(48, dtype=np.float32).reshape(6, 8)[:, ::2]
        descriptor = dict(name='view', shape=[6, 4], dtype='float32', numel=24)
        payload['raw_gradient_payload']['parameters'] = [descriptor]
        payload['raw_gradient_payload']['gradients'] = {
            branch: {'original_total': {'view': array}, 'rollout_weighted': {'view': array},
                     'total': {'view': array * np.float32(2)}} for branch in evidence.BRANCHES}
        path = evidence.write_failure_evidence(self.base / 'evidence', payload, protocol_sha256=SHA,
                                               check=lambda: None, expected_parameters=1, chunk_bytes=16)
        result = evidence.verify_failure_evidence(path, protocol_sha256=SHA, expected_parameters=1)
        self.assertTrue(result['passed'], result)
        manifest = json.loads(path.read_text())
        cell = manifest['raw']['combined']['original_total'][0]
        np.testing.assert_array_equal(np.load(path.parent / cell['file']['path'], allow_pickle=False), array)
        self.assertEqual(manifest['export_limits']['chunk_bytes'], 16)


if __name__ == '__main__':
    unittest.main()
