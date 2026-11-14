"""No-model controls for independent E156 archive review."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from assets.prepare_v5_rollout_cost_probe import selected_case
from assets.verify_v5_rollout_cost_probe import (
    CASE_ID, COUNTS, ROOT, STAGES, STAGE_CALLS, _review_validated,
    array_value_hash, canonical, read, read_journal, review, safe_file, sha,
)


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


class Packet:
    def __init__(self, directory):
        self.root = Path(directory)
        self.run = self.root / 'run'
        self.run.mkdir()
        self.protocol_path = self.root / 'protocol.json'
        self.reference = self.root / 'reference.npy'
        self.cold = self.root / 'reference_cold.npy'
        rng = np.random.default_rng(9134)
        self.motion = rng.normal(size=(1, 40, 192)).astype(np.float32)
        self.cold_motion = rng.normal(size=(1, 60, 192)).astype(np.float32)
        np.save(self.reference, self.motion, allow_pickle=False)
        np.save(self.cold, self.cold_motion, allow_pickle=False)
        self.protocol = {'case': selected_case(), 'reference': {
            'array_sha256': sha(self.reference), 'cold_array_sha256': sha(self.cold),
            'cold_array_path': self.cold.name}}
        write(self.protocol_path, self.protocol)
        self.protocol_sha256 = sha(self.protocol_path)
        self.arrays = {}
        for name, value in [('committed', self.motion), ('entry_history', self.cold_motion[:, 10:30])]:
            path = self.run / (name + '.npy')
            np.save(path, value, allow_pickle=False)
            self.arrays[name] = {'path': path.name, 'sha256': sha(path), 'value_sha256': array_value_hash(value)}
        local = np.zeros((4, 1, 34, 192), np.float32)
        local[:, :, 20:30] = 1
        routes = np.zeros((4, 4, 1, 10, 192), np.float32)
        for index in range(4):
            routes[index, index] = 1
        self.raw = {'legacy_local': local, 'optimized_local': local.copy(), 'optimized_routes': routes}
        raw_hashes = {name: array_value_hash(value) for name, value in self.raw.items()}
        array_hashes = {name: value['value_sha256'] for name, value in self.arrays.items()}
        np.savez(self.run / 'raw_jacobians.npz', **self.raw)
        probes = {}
        for name in ('optimized_before', 'legacy', 'optimized_after'):
            rows = []
            for index in range(4):
                row = {'local_gradient_l1': 1920., 'lookahead_output_gradient_max': 0.,
                       'extra_field_calls': [600, 400, 200, 0][index] if name == 'legacy' else 0}
                if name != 'legacy':
                    row.update(commit_slice=[20, 30],
                               piece_route_gradient_l1=[1920. if i == index else 0. for i in range(4)])
                rows.append(row)
            probes[name] = rows
        identity = {name: hashlib.sha256(name.encode()).hexdigest()
                    for name in ('model', 'adam', 'execution', 'grad')}
        self.result = {'status': 'LOCAL_OWNERSHIP_PROBE_COMPLETE_REQUIRES_REVIEW',
            'protocol_sha256': self.protocol_sha256, 'case': selected_case(),
            'stage0_cases_completed': 0, 'optimizer_updates': 0, 'full_eight_case_run_completed': False,
            'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
            'counts': copy.deepcopy(COUNTS), 'expected_adam_step': 1510, 'adam_parameter_count': 552,
            'state_before': identity, 'state_after': copy.deepcopy(identity), 'state_unchanged': True,
            'probes': probes, 'arrays': self.arrays, 'reference_array_sha256': sha(self.reference),
            'reference_max_abs': 0.,
            'array_value_sha256': array_hashes, 'raw_jacobians_value_sha256': raw_hashes,
            'raw_jacobians': {'path': 'raw_jacobians.npz', 'sha256': sha(self.run / 'raw_jacobians.npz'),
                              'value_sha256': raw_hashes},
            'timing_seconds': {'checkpoint_forward': 40., 'optimized_before': .1, 'legacy_total': 30.,
                              'legacy_by_chunk': [10., 9., 7., 4.], 'optimized_after': .1,
                              'final_state_hash': 2., 'evaluate_probe': 75.,
                              'raw_local_jacobian_capture': .2},
            'worker_elapsed_seconds': 90., 'elapsed_since_parent_start_seconds': 95.,
            'peak_host_rss_bytes_process': 1 << 30, 'peak_cuda_allocated_bytes_process': 2 << 30,
            'peak_cuda_reserved_bytes_process': 3 << 30}
        self.entries = []
        for index, (stage, calls) in enumerate(zip(STAGES, STAGE_CALLS)):
            details = {}
            if stage in ('state_before_verified', 'state_verified'):
                details['state_identities'] = identity
                if stage == 'state_verified':
                    details.update(array_value_sha256=array_hashes, raw_jacobians_value_sha256=raw_hashes)
            elif stage in ('optimized_before', 'optimized_after'):
                details['checks'] = probes[stage]
            elif stage.startswith('legacy_chunk_'):
                details['check'] = probes['legacy'][int(stage.rsplit('_', 1)[1])]
            elif stage == 'arrays_saved':
                details['arrays'] = self.arrays
                details['raw_jacobians'] = self.result['raw_jacobians']
            self.entries.append({'schema_version': 1, 'protocol_sha256': self.protocol_sha256,
                'seq': index + 1, 'case_id': CASE_ID, 'stage': stage,
                'elapsed_seconds': float((index + 1) * 2), 'field_calls': calls, 'details': details})
        self.parent = {'status': 'WORKER_COMPLETED_REQUIRES_REVIEW', 'child_exit_code': 0,
                       'protocol_sha256': self.protocol_sha256, 'optimizer_updates': 0,
                       'training_authorized': False, 'deadline_seconds': 600, 'elapsed_parent_seconds': 100.}
        self.seal_journal()
        self.seal_result()

    def seal_journal(self):
        head, lines = '0' * 64, []
        for entry in self.entries:
            entry['previous_record_sha256'] = head
            entry.pop('record_sha256', None)
            head = hashlib.sha256(canonical(entry).encode('ascii')).hexdigest()
            entry['record_sha256'] = head
            lines.append(canonical(entry))
        path = self.run / 'phase_journal.jsonl'
        path.write_bytes(('\n'.join(lines) + '\n').encode('utf-8'))
        self.result.update(phase_journal_head_sha256=head, phase_journal_sha256=sha(path))
        self.parent['phase_journal_head_sha256'] = head

    def seal_result(self):
        write(self.run / 'result.json', self.result)
        self.parent['result_sha256'] = sha(self.run / 'result.json')
        write(self.run / 'parent_receipt.json', self.parent)

    def check(self):
        return _review_validated(self.protocol, self.protocol_path, self.run, self.reference,
                                 cold_reference_path=self.cold)


class CostProbeVerifierChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.packet = Packet(self.temp.name)

    def assert_rejected(self):
        report = self.packet.check()
        self.assertEqual(report['status'], 'FAIL_NOT_VERIFIED', report)
        self.assertTrue(report['failures'])
        self.assertEqual(report['stage0_cases_completed'], 0)
        self.assertFalse(report['training_authorized'])
        return report

    def test_valid_raw_archive_passes_only_local_scope(self):
        report = self.packet.check()
        self.assertEqual(report['status'], 'PASS_LOCAL_OWNERSHIP_COST_PROBE_ONLY', report)
        self.assertEqual(report['failures'], [])
        self.assertEqual(report['observations']['raw_local_jacobian_values_checked'], 82944)
        self.assertEqual(report['observations']['entry_history_reference_max_abs'], 0.)
        self.assertEqual(report['real_stage0_coverage'], {'completed': 3, 'required': 8})
        self.assertFalse(report['training_authorized'])
        self.assertTrue(any('raw parameter gradients' in value for value in report['limitations']))

    def test_import_and_synthetic_review_do_not_import_torch(self):
        command = [sys.executable, '-c',
            'import sys; from assets.verify_v5_rollout_cost_probe import review; '
            "assert 'torch' not in sys.modules"]
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_public_review_requires_protocol_validation(self):
        packet = self.packet
        with patch('assets.prepare_v5_rollout_cost_probe.validate_protocol',
                   return_value=(packet.protocol, {}, packet.root / 'inputs.npz', packet.reference)) as validate:
            report = review(packet.protocol_path, packet.run, root=packet.root)
        validate.assert_called_once_with(packet.protocol_path, root=packet.root)
        self.assertEqual(report['status'], 'PASS_LOCAL_OWNERSHIP_COST_PROBE_ONLY')
        with patch('assets.prepare_v5_rollout_cost_probe.validate_protocol', side_effect=ValueError('bad source')):
            with self.assertRaisesRegex(ValueError, 'bad source'):
                review(packet.protocol_path, packet.run)

    def test_missing_worker_parent_raw_or_journal_fails_closed(self):
        for name in ('result.json', 'parent_receipt.json', 'raw_jacobians.npz', 'phase_journal.jsonl'):
            with self.subTest(name=name):
                path = self.packet.run / name
                value = path.read_bytes()
                path.unlink()
                self.assert_rejected()
                path.write_bytes(value)

    def test_resealed_wrong_scope_state_calls_and_timing_are_rejected(self):
        original = copy.deepcopy(self.packet.result)
        changes = [lambda x: x.update(stage0_cases_completed=1),
                   lambda x: x.update(training_authorized=True),
                   lambda x: x['state_after'].update(adam='a' * 64),
                   lambda x: x.update(adam_parameter_count=551),
                   lambda x: x['counts'].update(raw_local_jacobian_capture=False),
                   lambda x: x['counts'].update(total=2199),
                   lambda x: x['case'].update(seed=244123),
                   lambda x: x['timing_seconds'].update(legacy_total=29.),
                   lambda x: x.update(worker_elapsed_seconds=500.)]
        for change in changes:
            self.packet.result = copy.deepcopy(original)
            change(self.packet.result)
            self.packet.seal_result()
            self.assert_rejected()

    def test_resealed_raw_mask_tamper_rejected_even_when_scalar_l1_is_unchanged(self):
        raw = self.packet.raw
        raw['legacy_local'][0, 0, 20, 0] = 0
        raw['legacy_local'][0, 0, 0, 0] = 1
        self.assertEqual(float(np.abs(raw['legacy_local'][0]).sum()), 1920.)
        np.savez(self.packet.run / 'raw_jacobians.npz', **raw)
        self.packet.result['raw_jacobians']['sha256'] = sha(self.packet.run / 'raw_jacobians.npz')
        self.packet.seal_result()
        report = self.assert_rejected()
        self.assertTrue(any('legacy_local: exact' in value for value in report['failures']))

    def test_resealed_wrong_piece_route_or_probe_scalar_rejected(self):
        self.packet.raw['optimized_routes'] = np.roll(self.packet.raw['optimized_routes'], 1, axis=1)
        np.savez(self.packet.run / 'raw_jacobians.npz', **self.packet.raw)
        self.packet.result['raw_jacobians']['sha256'] = sha(self.packet.run / 'raw_jacobians.npz')
        self.packet.result['probes']['legacy'][0]['extra_field_calls'] = 400
        self.packet.seal_result()
        self.assert_rejected()

    def test_resealed_motion_or_history_change_rejected_by_archived_references(self):
        for name in ('committed', 'entry_history'):
            with self.subTest(name=name):
                path = self.packet.run / (name + '.npy')
                original = path.read_bytes()
                value = np.load(path, allow_pickle=False)
                value[0, 0, 0] += .01
                np.save(path, value, allow_pickle=False)
                self.packet.result['arrays'][name].update(sha256=sha(path), value_sha256=array_value_hash(value))
                self.packet.seal_result()
                report = self.assert_rejected()
                self.assertTrue(any('archived' in text for text in report['failures']))
                path.write_bytes(original)

    def test_nan_arrays_json_constants_and_duplicate_fields_rejected(self):
        value = self.packet.motion.copy(); value[0, 0, 0] = np.nan
        np.save(self.packet.run / 'committed.npy', value, allow_pickle=False)
        self.assert_rejected()
        file = self.packet.root / 'bad.json'
        for encoded in ('{"a":NaN}', '{"a":1,"a":2}', '{"a":Infinity}'):
            file.write_text(encoded, encoding='utf-8')
            with self.assertRaises(ValueError):
                read(file)

    def test_unsafe_and_noncanonical_paths_rejected(self):
        for path in ('../outside.npy', '/outside.npy', 'C:/outside.npy', 'a\\b.npy', './committed.npy'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_file(self.packet.run, path)
        self.packet.result['arrays']['committed']['path'] = '../reference.npy'
        self.packet.seal_result()
        self.assert_rejected()

    def test_journal_truncation_reorder_case_and_trailing_removal_rejected(self):
        path = self.packet.run / 'phase_journal.jsonl'
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        self.assert_rejected()
        path.write_bytes(original)
        expected = self.packet.result['phase_journal_head_sha256']
        path.write_bytes(b'\n'.join(original.splitlines()[:-1]) + b'\n')
        with self.assertRaisesRegex(ValueError, 'trailing records'):
            read_journal(path, self.packet.protocol_sha256, expected)
        self.packet.entries[7]['case_id'] = '4_lawrence_0_108_108/144123/self_history'
        self.packet.seal_journal(); self.packet.seal_result()
        self.assert_rejected()
        self.packet.entries[7]['case_id'] = CASE_ID
        self.packet.entries[7]['stage'] = 'legacy_chunk_1'
        self.packet.seal_journal(); self.packet.seal_result()
        self.assert_rejected()

    def test_failed_parent_timeout_budget_and_unbound_result_rejected(self):
        original = copy.deepcopy(self.packet.parent)
        for changes in ({'child_exit_code': 1}, {'elapsed_parent_seconds': 600.01},
                        {'deadline_seconds': 601}, {'status': 'WORKER_STOPPED_INCOMPLETE'},
                        {'result_sha256': '0' * 64}, {'phase_journal_head_sha256': '0' * 64}):
            self.packet.parent = dict(original, **changes)
            write(self.packet.run / 'parent_receipt.json', self.packet.parent)
            self.assert_rejected()
        write(self.packet.run / 'parent_receipt.json', original)
        write(self.packet.run / 'watchdog_stop.json', {'status': 'STOPPED'})
        self.assert_rejected()


if __name__ == '__main__':
    unittest.main()
