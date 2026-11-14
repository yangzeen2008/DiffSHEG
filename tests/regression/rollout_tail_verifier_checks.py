"""Model-free synthetic positive and adversarial controls for E158 review."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assets import verify_v5_rollout_tail as verifier
from assets.prepare_v5_rollout_tail import (BUDGET, selected_cases, ORIGINAL_ARCHIVE, ORIGINAL_PATH,
    BRIDGE_PATH, BRIDGE_SHA256, INPUTS_PATH, PRIOR_ARTIFACT_SHA256)
from tests.regression.rollout_fullcase_verifier_checks import Packet as BridgePacket


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


class Packet:
    def __init__(self, directory, index=0, *, bank=None, motion=None, entry=None):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        template = self.root / 'template'; template.mkdir()
        base = BridgePacket(template)
        self.run = self.root / 'run'; self.run.mkdir()
        self.protocol_path = self.root / 'protocol.json'
        self.inputs = self.root / 'inputs.npz'
        self.index, self.case = index, selected_cases()[index]
        self.key, self.cold = self.case['case_id'], self.case['mode'] == 'cold_start'
        self.protocol = {'cases': selected_cases(), 'budget': copy.deepcopy(BUDGET)}
        write(self.protocol_path, self.protocol)
        self.digest = verifier.sha(self.protocol_path)
        rng = np.random.default_rng(721 + index)
        if bank is None:
            with np.load(base.inputs) as archive:
                bank = {key: archive[key] for key in archive.files}
            bank['gt_normalized'] = np.concatenate([bank['gt_normalized']] * 2, axis=0)
        self.bank = bank
        np.savez(self.inputs, **bank)
        self.motion = motion if motion is not None else rng.normal(0, .03, (1, 60 if self.cold else 40, 192)).astype(np.float32)
        self.entry = None if self.cold else (entry if entry is not None else rng.normal(0, .03, (1, 20, 192)).astype(np.float32))
        self.report = copy.deepcopy(base.report)
        self.result, self.parent = copy.deepcopy(base.result), copy.deepcopy(base.parent)
        self.report_path = self.run / (self.key + '.json')
        self.report_path.parent.mkdir(parents=True)
        np.save(self.report_path.with_suffix('.npy'), self.motion)
        if not self.cold:
            np.save(self.report_path.with_suffix('.history.npy'), self.entry)
        self.report.update(case=copy.deepcopy(self.case), protocol_sha256=self.digest, saved_entry_history=not self.cold,
            objective_definition={'unit_kind': self.case['mode'], 'dt_seconds': 1 / 15, 'history_frames': 0 if self.cold else 20,
                'committed_frames': 60 if self.cold else 40, 'seams_in_committed': [30, 40, 50] if self.cold else [0, 10, 20, 30],
                'amplitude_block_frames': 10, 'angular_convention': 'preceding_body_log_then_untransported_component_differences',
                'gesture_reduction': 'mean_squared_vector_norm', 'face_reduction': 'coefficient_mse', 'quality_thresholds': None},
            supports={name: {region: {'count': len(ends), 'committed_endpoints': ends}
                for region, ends in verifier.physical.support(self.case['mode'], i % 4).items()} for i, name in enumerate(verifier.COMPONENTS)},
            sampler_counts={'model_forward_calls_total': 7800 if self.cold else 8000, 'forward_network_calls': 800 if self.cold else 1000,
                'rk4_steps_per_window': 50, 'nfe_per_complete_window': 200, 'gradient_windows': 4, 'warmup_windows': int(not self.cold)},
            window_seeds=[self.case['seed'] + i for i in self.case['warmup_window_indices'] + self.case['window_indices']])
        if self.cold:
            self.report['local_gradient_ownership'][0].update(local_gradient_l1=5760., piece_route_gradient_l1=[5760., 0., 0., 0.], commit_slice=[0, 30])
        start, stop = self.case['score_relative_frames']
        target = bank['gt_normalized'][self.case['source_index'], start:stop][None]
        target_history = None if self.cold else bank['gt_normalized'][self.case['source_index'], 10:30][None]
        self.report['metrics'] = verifier.independent_metrics(self.motion, target, self.entry, target_history, bank, self.case['mode'])
        for i, name in enumerate(verifier.COMPONENTS):
            self.report['gradients']['components'][name]['loss'] = self.report['metrics']['component_mse'][name]['full']['all' if i < 4 else 'face']
        self.report['artifacts_sha256'] = {self.key + suffix: verifier.sha(self.run / (self.key + suffix))
            for suffix in (('.npy',) if self.cold else ('.npy', '.history.npy'))}
        self.report['array_value_sha256'] = {'committed': verifier.array_value_hash(self.motion),
            'entry_history': hashlib.sha256(repr(('NoneType', None)).encode()).hexdigest() if self.cold else verifier.array_value_hash(self.entry)}
        self.result.update(status='TAIL_CASE_COMPLETE_REQUIRES_REVIEW', case=copy.deepcopy(self.case), protocol_sha256=self.digest,
            counts=verifier.counts(self.case['mode']), distinct_coverage_additions=1, saved_entry_history=not self.cold,
            cfm_forward_calls_outside_guard=1, cfm_parameter_vjps_outside_guard=2,
            elapsed_since_case_start_seconds=102., elapsed_since_parent_start_seconds=102. + index * 110)
        self.parent.update(protocol_sha256=self.digest, case_index=index, aggregate_parent_elapsed_seconds=104. + index * 110)
        self.entries = [{'schema_version': 1, 'protocol_sha256': self.digest, 'seq': i + 1,
            'case_id': self.key, 'stage': stage, 'elapsed_seconds': float((i + 1) * 3), 'field_calls': calls, 'details': {}}
            for i, (stage, calls) in enumerate(zip(verifier.bridge.STAGES, verifier.stage_calls(self.case['mode'])))]
        self.seal()

    def seal_result(self):
        write(self.run / 'result.json', self.result)
        self.parent['result_sha256'] = verifier.sha(self.run / 'result.json')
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
                self.result['report'] = {'path': self.key + '.json', 'sha256': verifier.sha(self.report_path)}
                row['details'] = {'artifacts_sha256': self.report['artifacts_sha256'], 'report': self.result['report']}
            row.pop('record_sha256', None)
            row['previous_record_sha256'] = head
            head = hashlib.sha256(verifier.bridge.canonical(row).encode('ascii')).hexdigest()
            row['record_sha256'] = head
            lines.append(verifier.bridge.canonical(row))
            if row['stage'] == 'state_verified':
                self.report['phase_journal_head_sha256'] = head
        path = self.run / 'phase_journal.jsonl'; path.write_bytes(('\n'.join(lines) + '\n').encode())
        self.result.update({key: self.report[key] for key in ('artifacts_sha256', 'state_identities', 'array_value_sha256')})
        self.result.update(phase_journal_head_sha256=head, phase_journal_sha256=verifier.sha(path))
        self.parent['phase_journal_head_sha256'] = head
        self.seal_result()

    def check(self):
        return verifier._review_case_validated(self.protocol, self.protocol_path, self.run, self.inputs, self.index)


class TailVerifierChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.packet = Packet(Path(self.temp.name) / 'packet')

    def reject(self):
        result = self.packet.check()
        self.assertEqual(result['status'], 'FAIL_NOT_VERIFIED', result)
        self.assertTrue(result['failures'])
        self.assertFalse(result['training_authorized'])
        return result

    def test_self_and_cold_packets_pass_complete_metrics(self):
        for packet in (self.packet, Packet(Path(self.temp.name) / 'cold', 1)):
            result = packet.check()
            self.assertEqual(result['status'], verifier.CASE_PASS, result['failures'])
            self.assertEqual(result['observations']['journal_phases_checked'], 25)
            self.assertEqual(result['observations']['gradient_pairs_checked'], 45)
            self.assertEqual(result['observations']['field_calls']['total'], 8600 if packet.cold else 9000)
            self.assertGreater(len(result['independent_numeric_comparisons']), 180)

    def test_import_and_public_api_are_model_free(self):
        completed = subprocess.run([sys.executable, '-c', 'import sys; import assets.verify_v5_rollout_tail; assert "torch" not in sys.modules'],
            cwd=verifier.ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        p = self.packet
        with patch('assets.prepare_v5_rollout_tail.validate_protocol', return_value=(p.protocol, {}, p.inputs)) as validate:
            result = verifier.review_case(p.protocol_path, p.run, p.index)
        validate.assert_called_once_with(p.protocol_path, root=verifier.ROOT)
        self.assertEqual(result['status'], verifier.CASE_PASS)

    def test_missing_artifact_or_outer_watchdog_fails(self):
        p = self.packet
        for name in ('result.json', 'parent_receipt.json', 'phase_journal.jsonl', p.key + '.history.npy'):
            path = p.run / name; data = path.read_bytes(); path.unlink(); self.reject(); path.write_bytes(data)
        for name in verifier.STOPS:
            path = p.run / name; write(path, {'stopped': True}); self.reject(); path.unlink()

    def test_resealed_counts_scope_caps_and_CFM_fails(self):
        p = self.packet
        original = copy.deepcopy(p.result)
        for key, value in [('counts', verifier.counts('cold_start')), ('optimizer_updates', True), ('training_authorized', True),
            ('cfm_forward_calls_outside_guard', 0), ('cfm_parameter_vjps_outside_guard', 1), ('elapsed_since_case_start_seconds', 1801.),
            ('elapsed_since_parent_start_seconds', 7201.), ('peak_host_rss_bytes_process', 33 << 30)]:
            p.result = copy.deepcopy(original); p.result[key] = value; p.seal_result(); self.reject()

    def test_wrong_ownership_pair_loss_and_metric_fail(self):
        p = self.packet; original = copy.deepcopy(p.report)
        changes = [lambda r: r['gradients']['pairwise'].pop(),
            lambda r: r['local_gradient_ownership'][0].update(extra_field_calls=1),
            lambda r: r['gradients']['pairwise'][0]['groups']['all'].update(cosine=None),
            lambda r: r['gradients']['components']['gesture_pose'].update(l2=3.),
            lambda r: r['metrics']['component_mse']['gesture_jerk']['seam'].update(all=0.),
            lambda r: r['objective_definition'].update(history_frames=0)]
        for change in changes:
            p.report = copy.deepcopy(original); change(p.report); p.seal(); self.reject()

    def test_resealed_wrong_actual_history_fails_full_seam_recompute(self):
        p = self.packet
        changed = p.entry.copy(); changed[:, -1, 0] += .1
        path = p.report_path.with_suffix('.history.npy'); np.save(path, changed)
        p.report['artifacts_sha256'][p.key + '.history.npy'] = verifier.sha(path)
        p.report['array_value_sha256']['entry_history'] = verifier.array_value_hash(changed)
        p.seal(); result = self.reject()
        failures = [row['check'] for row in result['failures']]
        self.assertTrue(any('gesture_jerk/seam' in label for label in failures))
        self.assertFalse(any('gesture_jerk/interior' in label for label in failures))

    def test_cold_None_hash_and_absent_history_enforced(self):
        self.packet = Packet(Path(self.temp.name) / 'cold', 1)
        p = self.packet
        p.report['array_value_sha256'].pop('entry_history'); p.seal(); self.reject()
        p.report['array_value_sha256']['entry_history'] = hashlib.sha256(repr(('NoneType', None)).encode()).hexdigest()
        p.seal(); np.save(p.report_path.with_suffix('.history.npy'), np.zeros((1, 20, 192), np.float32)); self.reject()

    def test_resealed_journal_wrong_calls_and_missing_phase_fail(self):
        p = self.packet
        p.entries[12]['field_calls'] -= 1; p.seal(); self.reject()
        p.entries[12]['field_calls'] += 1; p.entries.pop(13); p.seal(); self.reject()

    def test_null_zero_negative_and_positive_gradient_relations_preserved(self):
        report = copy.deepcopy(self.packet.report)
        pairs = report['gradients']['pairwise']
        for index, value in enumerate((None, 0., -.25, .25)):
            pairs[index]['groups']['all']['cosine'] = value
        report['gradients']['components']['cfm_main']['l2'] = 0.
        summary = verifier.gradient_summary(self.packet.case, report, 'synthetic')
        self.assertEqual([row['groups']['all']['cosine'] for row in summary['all_45_relations'][:4]], [None, 0., -.25, .25])
        self.assertEqual(summary['pair_sign_counts_by_module']['all'], {'positive': 42, 'negative': 1, 'zero': 1, 'None': 1})
        self.assertIsNone(summary['norm_scales']['all']['gesture_pose']['to_cfm_main_norm_ratio'])
        self.assertEqual(len(summary['all_45_relations']), 45)

    def test_saved_review_allows_platform_ULP_but_rejects_bad_identity_or_status(self):
        rerun = self.packet.check(); saved = copy.deepcopy(rerun)
        value = saved['independent_numeric_comparisons'][0]
        value['independent'] = float(np.nextafter(value['independent'], np.inf))
        value['rms_difference'] = 1e-15
        audit = verifier.bridge.Audit(); verifier.verify_saved_review(saved, rerun, audit, 'review')
        self.assertFalse(audit.failures)
        for key, change in [('status', 'FAIL_NOT_VERIFIED'), ('case_id', 'wrong'), ('protocol_sha256', '0' * 64)]:
            altered = copy.deepcopy(saved); altered[key] = change
            audit = verifier.bridge.Audit(); verifier.verify_saved_review(altered, rerun, audit, 'review')
            self.assertTrue(audit.failures)

    def test_same_frame_comparisons_require_bitwise_identity(self):
        old_cases = json.loads((verifier.ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/protocol.json').read_text())['cases']
        rng = np.random.default_rng(18)
        outputs, entries = {}, {}
        for source in (0, 1):
            for seed in (144123, 244123):
                rows = {case['mode']: case['case_id'] for case in old_cases if case['source_index'] == source and case['seed'] == seed}
                cold = rng.normal(0, .03, (1, 60, 192)).astype(np.float32)
                outputs[rows['cold_start']] = cold
                outputs[rows['self_history']] = np.concatenate((cold[:, 30:60], cold[:, :10]), axis=1)
                entries[rows['self_history']] = cold[:, 10:30].copy()
        audit = verifier.bridge.Audit(); checks = verifier.same_seed_checks(old_cases, outputs, entries, audit)
        self.assertFalse(audit.failures); self.assertEqual(len(checks), 4)
        key = old_cases[1]['case_id']; outputs[key][0, 0, 0] = np.nextafter(outputs[key][0, 0, 0], np.float32(np.inf))
        audit = verifier.bridge.Audit(); verifier.same_seed_checks(old_cases, outputs, entries, audit)
        self.assertTrue(audit.failures)
        entries[key][0, 0, 0] += .1
        audit = verifier.bridge.Audit(); verifier.same_seed_checks(old_cases, outputs, entries, audit)
        self.assertTrue(any('actual_entry' in row['check'] for row in audit.failures))

    def test_full_aggregate_bridge_and_fail_closed_controls(self):
        """Integrate fixed old/bridge bytes with synthetic new cases, without E9."""
        if not (verifier.ROOT / ORIGINAL_PATH).is_file():
            self.skipTest('Frozen prior evidence unavailable')
        old = verifier.read(verifier.ROOT / ORIGINAL_PATH)
        with np.load(verifier.ROOT / INPUTS_PATH) as archive:
            bank = {key: archive[key] for key in archive.files}
        directory = Path(self.temp.name) / 'aggregate'; directory.mkdir()
        output = directory / 'run'; output.mkdir()
        protocol_path = directory / 'protocol.json'
        protocol = {'cases': selected_cases(), 'budget': copy.deepcopy(BUDGET),
            'prior_artifacts': dict(PRIOR_ARTIFACT_SHA256), 'bridge_protocol': {'path': BRIDGE_PATH, 'sha256': BRIDGE_SHA256}}
        write(protocol_path, protocol); digest = verifier.sha(protocol_path)
        rng = np.random.default_rng(499)
        coherent = {(1, seed): rng.normal(0, .03, (1, 70, 192)).astype(np.float32) for seed in (144123, 244123)}
        cold_path = verifier.ROOT / ORIGINAL_ARCHIVE / 'run' / (old['cases'][2]['case_id'] + '.npy')
        scott = verifier.load_array(cold_path, (1, 60, 192))
        coherent[(0, 244123)] = np.concatenate((scott, scott[:, :10]), axis=1)
        rows = []
        for index, case in enumerate(protocol['cases']):
            full = coherent[(case['source_index'], case['seed'])]
            cold = case['mode'] == 'cold_start'
            packet = Packet(directory / ('fixture' + str(index)), index, bank=bank,
                motion=full[:, :60].copy() if cold else full[:, 30:70].copy(), entry=None if cold else full[:, 10:30].copy())
            relative = 'cases/' + str(index + 1).zfill(2)
            destination = output / relative; destination.parent.mkdir(exist_ok=True)
            shutil.copytree(packet.run, destination)
            packet.run, packet.report_path = destination, destination / (packet.key + '.json')
            packet.protocol_path, packet.protocol, packet.digest = protocol_path, protocol, digest
            packet.report['protocol_sha256'] = packet.result['protocol_sha256'] = packet.parent['protocol_sha256'] = digest
            for row in packet.entries:
                row['protocol_sha256'] = digest
            packet.seal()
            review = packet.check()
            self.assertEqual(review['status'], verifier.CASE_PASS, review['failures'])
            write(destination / 'case_review.json', review)
            def binding(path):
                return {'path': path.relative_to(output).as_posix(), 'sha256': verifier.sha(path)}
            rows.append({'case_index': index, 'case_id': case['case_id'], 'directory': relative,
                'result': binding(destination / 'result.json'), 'parent_receipt': binding(destination / 'parent_receipt.json'),
                'case_review': binding(destination / 'case_review.json'), 'phase_journal': binding(destination / 'phase_journal.jsonl'),
                'report': binding(packet.report_path), 'artifacts_sha256': {relative + '/' + key: value for key, value in packet.report['artifacts_sha256'].items()},
                'field_calls': verifier.counts(case['mode'])['total'], 'case_elapsed_including_review_seconds': 105.,
                'aggregate_elapsed_after_review_seconds': 105. + index * 110})
        result = {'status': 'TAIL_FIVE_CASES_COMPLETE_REQUIRES_REVIEW', 'protocol_sha256': digest,
            'cases': rows, 'counts': {'total': 44200, 'per_case': [9000, 8600, 9000, 8600, 9000],
                'cfm_forward_calls_outside_guard': 5, 'cfm_parameter_vjps_outside_guard': 10},
            'completed_case_ids': [case['case_id'] for case in protocol['cases']], 'state_unchanged': True,
            'stage0_cases_completed': 5, 'distinct_coverage_additions': 5, 'full_tail_run_completed': True,
            'full_eight_case_run_completed': False, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
            'training_authorized': False, 'elapsed_parent_seconds': 600.}
        parent = {'status': 'TAIL_PARENT_COMPLETED_REQUIRES_REVIEW', 'protocol_sha256': digest,
            'deadline_seconds': 7200, 'stage0_cases_completed': 5, 'child_processes_started': 5,
            'elapsed_parent_seconds': 602., 'optimizer_updates': 0, 'training_authorized': False}
        def seal():
            write(output / 'result.json', result)
            parent['result_sha256'] = verifier.sha(output / 'result.json')
            write(output / 'parent_receipt.json', parent)
        def check():
            return verifier._review_validated(protocol, old, protocol_path, output, verifier.ROOT / INPUTS_PATH)
        seal(); reviewed = check()
        self.assertEqual(reviewed['status'], verifier.FINAL_PASS, reviewed['failures'])
        self.assertEqual(reviewed['distinct_case_count'], 8)
        self.assertEqual(reviewed['new_distinct_cases'], 5)
        self.assertEqual(len(reviewed['gradients_by_clip_seed_mode']), 8)
        self.assertEqual(len(reviewed['cross_seed_same_mode_distances']), 4)
        self.assertEqual(len(reviewed['same_seed_physical_frame_checks']), 4)
        self.assertFalse(reviewed['single_uninterrupted_eight_case_execution'])
        original = copy.deepcopy(result)
        for change in (lambda: result['counts'].update(total=44199), lambda: result['cases'][4].update(case_id=result['cases'][3]['case_id']),
                       lambda: result['cases'][3].update(case_elapsed_including_review_seconds=1801.)):
            result.clear(); result.update(copy.deepcopy(original)); change(); seal()
            self.assertEqual(check()['status'], 'FAIL_NOT_VERIFIED')
        result.clear(); result.update(copy.deepcopy(original)); seal()
        parent['child_processes_started'] = 6; seal()
        self.assertEqual(check()['status'], 'FAIL_NOT_VERIFIED')


if __name__ == '__main__':
    unittest.main()
