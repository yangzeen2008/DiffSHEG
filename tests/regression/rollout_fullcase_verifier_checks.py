"""Synthetic model-free positive/negative controls for E157 complete review."""
import copy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assets.prepare_v5_rollout_fullcase import BUDGET, selected_case
from assets.verify_v5_rollout_fullcase import (CASE_ID, COMPONENTS, GRADIENTS, ROOT, STAGES,
    STAGE_CALLS, Audit, _review_validated, array_value_hash, canonical, independent_metrics,
    physical_review, read, review, safe_file, sha)


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


class Packet:
    def __init__(self, directory):
        self.root = Path(directory)
        self.run = self.root / 'run'; self.run.mkdir()
        self.protocol_path = self.root / 'protocol.json'
        self.reference = self.root / 'reference.npy'
        self.reference_report = self.root / 'reference_report.json'
        self.cold = self.root / 'reference_cold.npy'
        self.inputs = self.root / 'inputs.npz'
        rng = np.random.default_rng(1739)
        self.motion = rng.normal(0, .03, (1, 40, 192)).astype(np.float32)
        self.cold_motion = rng.normal(0, .03, (1, 60, 192)).astype(np.float32)
        self.entry = self.cold_motion[:, 10:30].copy()
        np.save(self.reference, self.motion); np.save(self.cold, self.cold_motion)
        bank = {'aa_mean': np.zeros(141, np.float32), 'aa_std': np.ones(141, np.float32),
                'face_mean': np.zeros(51, np.float32), 'face_std': np.ones(51, np.float32),
                'gt_normalized': rng.normal(0, .03, (1, 70, 192)).astype(np.float32)}
        np.savez(self.inputs, **bank)
        self.metrics = independent_metrics(self.motion, bank['gt_normalized'][:, 30:70],
            self.entry, bank['gt_normalized'][:, 10:30], bank)
        components = {}
        for i, name in enumerate(GRADIENTS):
            loss = float(i + 1) if i < 2 else self.metrics['component_mse'][name]['full']['all' if i < 6 else 'face']
            components[name] = {'loss': loss, 'l2': 2., 'groups': {group: {
                'l2': 1., 'parameter_tensors': 138, 'connected_tensors': 138, 'nonzero_tensors': 138}
                for group in physical_review.MODULES}}
        gradients = {'components': components, 'pairwise': [{'left': left, 'right': right,
            'groups': {group: {'cosine': .5, 'right_to_left_norm_ratio': 1.}
                       for group in ('all', *physical_review.MODULES)}}
                for left, right in itertools.combinations(GRADIENTS, 2)],
            'cpu_storage_bytes': 2048, 'parameter_tensor_count': 552,
            'zero_or_unused_gradients_are_reported_not_filled_with_fake_connections': True}
        self.report = {'case': selected_case(), 'parity_max_abs_by_window': [0.] * 4,
            'local_gradient_ownership': [{'local_gradient_l1': 1920., 'lookahead_output_gradient_max': 0.,
                'piece_route_gradient_l1': [1920. if index == j else 0. for j in range(4)],
                'commit_slice': [20, 30], 'extra_field_calls': 0} for index in range(4)],
            'later_to_earlier_history_gradient_l1': [.1, .2, .3],
            'cfm_loss_log': {'loss_model_pred': 1., 'final_loss': 2.}, 'gradients': gradients,
            'objective_definition': {'unit_kind': 'self_history'},
            'supports': {name: {region: {'count': len(ends), 'committed_endpoints': ends}
                                for region, ends in physical_review.support('self_history', i % 4).items()}
                         for i, name in enumerate(COMPONENTS)}, 'metrics': self.metrics,
            'sampler_counts': {'model_forward_calls_total': 8000, 'forward_network_calls': 1000,
                'rk4_steps_per_window': 50, 'nfe_per_complete_window': 200, 'gradient_windows': 4, 'warmup_windows': 1},
            'timing_seconds': {'cfm_forward_and_two_gradients': 10., 'ordinary_rollout': 10.,
                'checkpointed_rollout_forward': 10., 'gradient_probes_and_components': 46.,
                'component_gradients': {name: 5. for name in COMPONENTS}, 'ownership': 1.,
                'history_probe': 3., 'pairwise_report': 2., 'whole_case': 80.},
            'state_unchanged': True, 'optimizer_updates': 0, 'training_authorized': False,
            'quality_admission': 'NOT_EVALUATED', 'saved_entry_history': True, 'full_eight_case_run_completed': False,
            'state_identities': {name: hashlib.sha256(name.encode()).hexdigest() for name in ('model', 'adam', 'execution')}}
        self.report['execution_state_sha256'] = self.report['state_identities']['execution']
        original = copy.deepcopy(self.report)
        original['local_gradient_ownership'] = [{'local_gradient_l1': 1920., 'lookahead_output_gradient_max': 0.} for _ in range(4)]
        original['timing_seconds']['whole_case'] = 1174.
        write(self.reference_report, original)
        self.protocol = {'case': selected_case(), 'budget': copy.deepcopy(BUDGET), 'reference': {
            'report_path': self.reference_report.name, 'report_sha256': sha(self.reference_report),
            'array_sha256': sha(self.reference), 'cold_array_path': self.cold.name, 'cold_array_sha256': sha(self.cold)}}
        write(self.protocol_path, self.protocol)
        self.digest = sha(self.protocol_path)
        self.report['protocol_sha256'] = self.digest
        self.report_path = self.run / (CASE_ID + '.json'); self.report_path.parent.mkdir(parents=True)
        np.save(self.report_path.with_suffix('.npy'), self.motion)
        np.save(self.report_path.with_suffix('.history.npy'), self.entry)
        self.report['artifacts_sha256'] = {CASE_ID + suffix: sha(self.run / (CASE_ID + suffix)) for suffix in ('.npy', '.history.npy')}
        self.report['array_value_sha256'] = {'committed': array_value_hash(self.motion), 'entry_history': array_value_hash(self.entry)}
        self.result = {'status': 'FULL_CASE_COMPLETE_REQUIRES_REVIEW', 'case': selected_case(),
            'protocol_sha256': self.digest, 'optimizer_updates': 0, 'training_authorized': False,
            'quality_admission': 'NOT_EVALUATED', 'state_unchanged': True,
            'counts': {'total': 9000, 'checkpoint_model_forward_calls_total': 8000, 'checkpoint_forward_network_calls': 1000},
            'stage0_cases_completed': 1, 'distinct_coverage_additions': 0, 'full_eight_case_run_completed': False,
            'expected_adam_step': 1510, 'adam_parameter_count': 552, 'epoch': 10,
            'worker_elapsed_seconds': 100., 'elapsed_since_parent_start_seconds': 102.,
            'peak_host_rss_bytes_process': 3 << 30, 'peak_cuda_allocated_bytes_process': 4 << 30,
            'peak_cuda_reserved_bytes_process': 5 << 30, 'saved_entry_history': True,
            'cpu_gradient_storage_bytes': 2048,
            'timing_seconds': {'evaluator_verified': 85., 'evaluator_diagnostics': 80.,
                'state_verification_and_wrapper_overhead': 5., 'save_and_bind_artifacts': 1., 'worker_validation_imports_loading': 10.}}
        self.parent = {'status': 'WORKER_COMPLETED_REQUIRES_REVIEW', 'child_exit_code': 0,
            'protocol_sha256': self.digest, 'optimizer_updates': 0, 'training_authorized': False,
            'deadline_seconds': 1800, 'elapsed_parent_seconds': 104., 'stage0_cases_completed': 1}
        self.entries = [{'schema_version': 1, 'protocol_sha256': self.digest, 'seq': i + 1,
            'case_id': CASE_ID, 'stage': stage, 'elapsed_seconds': float((i + 1) * 3), 'field_calls': calls,
            'details': {}} for i, (stage, calls) in enumerate(zip(STAGES, STAGE_CALLS))]
        self.seal()

    def seal_result(self):
        write(self.run / 'result.json', self.result)
        self.parent['result_sha256'] = sha(self.run / 'result.json')
        write(self.run / 'parent_receipt.json', self.parent)

    def seal(self):
        by_stage = {row['stage']: row for row in self.entries}
        by_stage['state_verified']['details'] = {key: self.report[key] for key in ('state_identities', 'array_value_sha256')}
        by_stage['ownership_finished']['details'] = {'additional_field_calls': 0}
        by_stage['pairwise_finished']['details'] = {'pair_count': 45}
        head, lines = '0' * 64, []
        for row in self.entries:
            if row['stage'] == 'artifacts_saved':
                write(self.report_path, self.report)
                self.result['report'] = {'path': CASE_ID + '.json', 'sha256': sha(self.report_path)}
                row['details'] = {'artifacts_sha256': self.report['artifacts_sha256'], 'report': self.result['report']}
            row.pop('record_sha256', None)
            row['previous_record_sha256'] = head
            head = hashlib.sha256(canonical(row).encode('ascii')).hexdigest()
            row['record_sha256'] = head
            lines.append(canonical(row))
            if row['stage'] == 'state_verified':
                self.report['phase_journal_head_sha256'] = head
        path = self.run / 'phase_journal.jsonl'; path.write_bytes(('\n'.join(lines) + '\n').encode('utf-8'))
        self.result.update({key: self.report[key] for key in ('artifacts_sha256', 'state_identities', 'array_value_sha256')})
        self.result.update(phase_journal_head_sha256=head, phase_journal_sha256=sha(path))
        self.parent['phase_journal_head_sha256'] = head
        self.seal_result()

    def check(self):
        return _review_validated(self.protocol, self.protocol_path, self.run, self.inputs, self.reference)


class FullcaseVerifierChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.packet = Packet(self.temp.name)

    def reject(self):
        result = self.packet.check()
        self.assertEqual(result['status'], 'FAIL_NOT_VERIFIED', result)
        self.assertTrue(result['failures'])
        self.assertFalse(result['training_authorized'])
        return result

    def test_complete_synthetic_packet_passes_only_replay_scope(self):
        result = self.packet.check()
        self.assertEqual(result['status'], 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY', result['failures'])
        self.assertEqual(result['real_stage0_coverage'], {'completed': 3, 'required': 8})
        self.assertEqual(result['distinct_stage0_cases_added'], 0)
        self.assertEqual(result['observations']['independent_entry_regions_restored'], 14)
        self.assertEqual(result['observations']['evaluator_phases_checked'], 20)
        self.assertGreater(len(result['science_numeric_comparisons']), 500)
        self.assertGreater(len(result['independent_numeric_comparisons']), 180)

    def test_import_is_model_free(self):
        completed = subprocess.run([sys.executable, '-c', 'import sys; import assets.verify_v5_rollout_fullcase; assert "torch" not in sys.modules'],
                                   cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_public_review_requires_full_protocol_validation(self):
        p = self.packet
        with patch('assets.prepare_v5_rollout_fullcase.validate_protocol', return_value=(p.protocol, {}, p.inputs, p.reference)) as validate:
            result = review(p.protocol_path, p.run)
        validate.assert_called_once_with(p.protocol_path, root=ROOT)
        self.assertEqual(result['status'], 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY')
        with patch('assets.prepare_v5_rollout_fullcase.validate_protocol', side_effect=ValueError('changed source')):
            with self.assertRaisesRegex(ValueError, 'changed source'):
                review(p.protocol_path, p.run)

    def test_missing_completion_or_history_fails(self):
        for name in ('result.json', 'parent_receipt.json', 'phase_journal.jsonl', CASE_ID + '.history.npy'):
            with self.subTest(name=name):
                path = self.packet.run / name; content = path.read_bytes(); path.unlink()
                self.reject(); path.write_bytes(content)

    def test_stop_receipt_overrides_apparent_success(self):
        for name in ('stopped.json', 'watchdog_stop.json', 'worker_error.json'):
            path = self.packet.run / name; write(path, {'reason': 'stopped'})
            self.reject(); path.unlink()

    def test_resealed_wrong_scope_counts_resources_fail(self):
        original = copy.deepcopy(self.packet.result)
        for key, value in [('distinct_coverage_additions', 1), ('training_authorized', True), ('expected_adam_step', 1511),
                           ('worker_elapsed_seconds', 1801.), ('peak_host_rss_bytes_process', 33 << 30),
                           ('counts', {'total': 8999, 'checkpoint_model_forward_calls_total': 8000, 'checkpoint_forward_network_calls': 1000})]:
            with self.subTest(key=key):
                self.packet.result = copy.deepcopy(original); self.packet.result[key] = value
                self.packet.seal_result(); self.reject()

    def test_resealed_science_gradient_pair_or_metric_change_fails(self):
        original = copy.deepcopy(self.packet.report)
        changes = [lambda r: r['gradients']['components']['gesture_pose'].update(l2=3.),
                   lambda r: r['gradients']['pairwise'].pop(),
                   lambda r: r['gradients']['pairwise'][0]['groups']['all'].update(cosine=None),
                   lambda r: r['metrics']['component_mse']['gesture_jerk']['seam'].update(all=0.),
                   lambda r: r['local_gradient_ownership'][0].update(extra_field_calls=1)]
        for mutate in changes:
            self.packet.report = copy.deepcopy(original); mutate(self.packet.report); self.packet.seal(); self.reject()

    def test_zero_and_null_are_not_approximately_or_interchangeably_equal(self):
        audit = Audit(); audit.tree(1e-10, 0., 'zero'); audit.tree(0., None, 'null')
        self.assertEqual(len(audit.failures), 2)
        audit = Audit(); audit.tree(1.0000005, 1., 'within'); self.assertFalse(audit.failures)
        audit.tree(1.00001, 1., 'outside'); self.assertEqual(len(audit.failures), 1)

    def test_history_tamper_with_updated_array_hash_still_fails_reference(self):
        p = self.packet
        wrong = p.entry.copy(); wrong[0, -1, 0] += .1
        path = p.report_path.with_suffix('.history.npy'); np.save(path, wrong)
        p.report['artifacts_sha256'][CASE_ID + '.history.npy'] = sha(path)
        p.report['array_value_sha256']['entry_history'] = array_value_hash(wrong)
        p.seal(); result = self.reject()
        self.assertTrue(any(row['check'] == 'entry_history_bitwise_archived_cold_10_30' for row in result['failures']))
        self.assertTrue(any(row['check'].startswith('independent_metrics/') for row in result['failures']))

    def test_resealed_journal_wrong_phase_calls_or_missing_line_fail(self):
        p = self.packet
        p.entries[12]['field_calls'] -= 1; p.seal(); self.reject()
        p.entries[12]['field_calls'] += 1; p.seal()
        path = p.run / 'phase_journal.jsonl'; path.write_bytes(path.read_bytes().rsplit(b'\n', 2)[0] + b'\n')
        self.reject()

    def test_wrong_entry_impacts_full_and_seam_but_not_interior(self):
        p = self.packet
        with np.load(p.inputs) as archive:
            bank = {key: archive[key] for key in archive.files}
        wrong = p.entry.copy(); wrong[:, -1] += .1
        altered = independent_metrics(p.motion, bank['gt_normalized'][:, 30:70], wrong, bank['gt_normalized'][:, 10:30], bank)
        for name in COMPONENTS:
            if name in ('gesture_pose', 'face_reconstruction'):
                continue
            for region in ('full', 'seam'):
                self.assertNotEqual(p.metrics['component_mse'][name][region], altered['component_mse'][name][region])
            self.assertEqual(p.metrics['component_mse'][name]['interior'], altered['component_mse'][name]['interior'])

    def test_duplicate_json_keys_and_escaping_paths_rejected(self):
        path = self.packet.root / 'duplicate.json'; path.write_text('{"a":1,"a":2}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            read(path)
        for bad in ('../escape.npy', '/absolute.npy', 'a\\b.npy', 'C:/x.npy'):
            with self.assertRaises(ValueError):
                safe_file(self.packet.run, bad)


if __name__ == '__main__':
    unittest.main()
