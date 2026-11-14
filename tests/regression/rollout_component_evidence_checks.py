"""Tiny raw-data controls for streaming evidence, without models or GPU use.

The analyzer is isolated in structural tests: its arithmetic has a separate
suite. These controls test actual NPY bytes, seals, shared budgets and topology.
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from assets import rollout_component_evidence as e


PROTOCOL_SHA = '3' * 64
DESCRIPTORS = [
    {'name': 'p', 'shape': [4], 'dtype': 'float32', 'numel': 4},
    {'name': 'zero', 'shape': [2], 'dtype': 'float32', 'numel': 2},
    {'name': 'unused', 'shape': [1], 'dtype': 'float32', 'numel': 1},
    {'name': 'original_only', 'shape': [2], 'dtype': 'float32', 'numel': 2},
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sum_vectors(first, second):
    out = {}
    for name in first:
        left, right = first[name], second[name]
        out[name] = None if left is None and right is None else (
            (left if left is not None else right).copy())
        if left is not None and right is not None:
            np.add(out[name], right, out=out[name])
    return out


def fixture():
    endpoints = {}
    weighted = {row['name']: None for row in DESCRIPTORS}
    for index, component in enumerate(e.COMPONENTS):
        values = {'p': np.array([index + 1, -index - 2, 0.25, 0], dtype=np.float32),
                  'zero': np.zeros(2, dtype=np.float32), 'unused': None, 'original_only': None}
        endpoints[component] = values
        for name, value in values.items():
            if value is not None:
                if weighted[name] is None:
                    weighted[name] = value * np.float32(0.125)
                else:
                    weighted[name] += value * np.float32(0.125)
    old = {'p': np.array([2, 2, 2, 2], np.float32), 'zero': np.zeros(2, np.float32),
           'unused': None, 'original_only': np.array([0.75, -0.75], np.float32)}
    total = sum_vectors(old, weighted)
    banks = {branch: {'original_total': copy.deepcopy(old), 'rollout_weighted': copy.deepcopy(weighted),
                      'total': copy.deepcopy(total)} for branch in e.BRANCHES}
    gates = {name: {'evaluated': True, 'matches': True} for name in (
        'gradient.original_total', 'gradient.rollout_weighted', 'gradient.total',
        'normal_checkpoint_parity', 'generated_bitwise', 'entry_bitwise', 'b1_bitwise',
        'original_loss_exact', 'endpoint_losses_exact', 'field_counts_exact', 'state_unchanged')}
    report = {'schema': 'rollout_combination_diagnostic_case_v1',
              'case': {'case_id': 'synthetic/cold', 'mode': 'cold_start'},
              'status': 'CPU_SYNTHETIC_OBSERVATION', 'passed': True,
              'resource_stopped': False, 'primary_error': None, 'secondary_errors': [],
              'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
              'gates': gates, 'counts_actual': {'total_field_calls': 9600,
                  'cfm_forward_calls_outside_guard': 2, 'cfm_parameter_vjps_outside_guard': 2,
                  'combined_rollout_parameter_vjps': 1, 'reference_rollout_parameter_vjps': 8},
              'field_call_phases': {'normal': 800, 'original_combined': 0, 'original_reference': 0,
                  'combined.forward': 800, 'combined.vjp': 800, 'reference.forward': 800,
                  **{'reference.vjp.' + component: 800 for component in e.COMPONENTS}},
              'tolerances': {'rtol': 1e-4, 'atol': 1e-6},
              'original_loss': {'combined': 1.0, 'reference': 1.0},
              'endpoint_losses_by_path': {branch: {component: float(index) for index, component in
                  enumerate(e.COMPONENTS)} for branch in e.BRANCHES},
              'normal_checkpoint_max_abs_by_path': {branch: [0.0] * 4 for branch in e.BRANCHES},
              'b1_sha256': {branch: '4' * 64 for branch in e.BRANCHES},
              'state_observations': {'evaluated': True, 'unchanged': True,
                  'before': {'model': '5' * 64, 'adam': '6' * 64, 'execution': '7' * 64},
                  'after': {'model': '5' * 64, 'adam': '6' * 64, 'execution': '7' * 64}},
              'gradient_comparison': {stage: {'evaluated': True, 'matches': True} for stage in
                  ('original_total', 'rollout_weighted', 'total')}}
    generated = np.arange(32, dtype=np.float32).reshape(1, 8, 4)
    return endpoints, {'diagnostic_report': report,
                       'raw_gradient_payload': {'parameters': copy.deepcopy(DESCRIPTORS), 'gradients': banks},
                       'outputs_by_path': {branch: {'generated': generated.copy(), 'entry': None,
                           'entry_is_none': True} for branch in e.BRANCHES}}


class ComponentEvidenceChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / 'new_case'
        self.check_calls = 0
        self.endpoints, self.payload = fixture()

    def check(self):
        self.check_calls += 1

    def writer(self, **kwargs):
        return e.ComponentEvidenceWriter(self.directory, protocol_sha256=PROTOCOL_SHA,
            parameters=copy.deepcopy(DESCRIPTORS), check=self.check, **kwargs)

    def observe_all(self, writer):
        for component in e.COMPONENTS:
            writer.observe(component, self.endpoints[component], parameters=DESCRIPTORS, check=self.check)

    def complete(self, **kwargs):
        writer = self.writer(**kwargs)
        self.observe_all(writer)
        writer.finish(self.payload)
        return writer

    def manifest(self):
        return json.loads((self.directory / 'component_manifest.json').read_text())

    def reseal(self, manifest):
        # Deliberately resealing a mutated manifest exercises semantic controls,
        # rather than testing only the outer SHA mismatch.
        manifest['artifact_bytes_before_manifest'] = sum(row['bytes'] for row in manifest['files'].values())
        path = self.directory / 'component_manifest.json'
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
        completion_path = self.directory / 'export_complete.json'
        completion = json.loads(completion_path.read_text())
        completion['manifest_sha256'] = sha(path)
        completion_path.write_text(json.dumps(completion, allow_nan=False), encoding='utf-8')

    def replace_member(self, manifest, identity, data):
        path = self.directory / identity['path']
        path.write_bytes(data)
        identity.update(sha256=sha(path), bytes=path.stat().st_size)
        manifest['files'][identity['path']] = dict(identity)

    def verify(self):
        # Root's arithmetic agent owns real component-sum tests. A structural
        # verifier must supply the analyzer identities for every input array.
        def structural_analyzer(endpoints, combined, fresh, *, identity_validated_inputs,
                                selected_parameters, wall_seconds, rss_limit_bytes,
                                exact_oracle_limit_coordinates=0, resource_check_callback=None):
            self.assertTrue(identity_validated_inputs['validated'])
            self.assertEqual(identity_validated_inputs['protocol_sha256'], PROTOCOL_SHA)
            self.assertEqual(identity_validated_inputs['component_order'], list(e.COMPONENTS))
            self.assertEqual(tuple(identity_validated_inputs['parameter_order']), selected_parameters)
            name = selected_parameters[0]
            for label, value in [('endpoint.' + c, endpoints[c][name]) for c in e.COMPONENTS] + [
                    ('combined_weighted', combined[name]), ('fresh_weighted', fresh[name])]:
                identity = identity_validated_inputs['arrays'][label][name]
                if value is None:
                    self.assertEqual(identity, {'state': 'disconnected'})
                else:
                    self.assertEqual(identity['sha256'], hashlib.sha256(value.tobytes()).hexdigest())
            return {'structural_fixture_only': True, 'parameter': name}
        module = types.ModuleType('assets.rollout_component_accumulation')
        module.analyze_components = structural_analyzer
        with mock.patch.dict(sys.modules, {'assets.rollout_component_accumulation': module}):
            return e.verify_component_evidence(self.directory / 'component_manifest.json',
                protocol_sha256=PROTOCOL_SHA, check=self.check,
                expected_case=self.payload['diagnostic_report']['case'])

    def test_twelve_maps_roundtrip_none_zero_and_derived_total_are_distinct(self):
        writer = self.complete()
        manifest = self.manifest()
        self.assertEqual(manifest['physical_gradient_maps'], 12)
        self.assertFalse(manifest['total_is_saved_raw'])
        self.assertEqual(len(manifest['endpoints']), 8)
        self.assertFalse(any('/total/' in path for path in manifest['files']))
        self.assertEqual(manifest['endpoints'][e.COMPONENTS[0]][2], {'kind': 'disconnected'})
        zero = manifest['endpoints'][e.COMPONENTS[0]][1]
        self.assertEqual(zero['kind'], 'array')
        self.assertTrue(np.array_equal(np.load(self.directory / zero['file']['path']), np.zeros(2, np.float32)))
        actual_bytes = sum(path.stat().st_size for path in self.directory.rglob('*') if path.is_file())
        self.assertEqual(writer.bytes, actual_bytes)
        result = self.verify()
        self.assertTrue(result['artifact_integrity_valid'])
        self.assertTrue(all(result['derived_total_worker_hashes_match'].values()))
        self.assertEqual(result['observed_equivalence'], 'PASSED')
        self.assertFalse(result['scientific_passed'])
        self.assertFalse(result['accepted'])
        self.assertEqual(result['optimizer_updates'], 0)

    def test_missing_endpoint_cell_does_not_become_disconnected(self):
        writer = self.writer()
        missing = dict(self.endpoints[e.COMPONENTS[0]])
        missing.pop('unused')
        with self.assertRaisesRegex(ValueError, 'Missing gradient'):
            writer.observe(e.COMPONENTS[0], missing, parameters=DESCRIPTORS, check=self.check)
        self.assertEqual(writer.endpoints, {})
        self.assertFalse((self.directory / 'export_complete.json').exists())

    def test_endpoint_order_duplicate_and_finish_before_eight_are_rejected(self):
        writer = self.writer()
        with self.assertRaises(ValueError):
            writer.observe(e.COMPONENTS[1], self.endpoints[e.COMPONENTS[1]], parameters=DESCRIPTORS, check=self.check)
        writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=self.check)
        with self.assertRaises(ValueError):
            writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=self.check)
        with self.assertRaises(ValueError):
            writer.finish(self.payload)

    def test_caps_cannot_increase_and_directory_is_exclusive(self):
        for kwargs in ({'max_bytes': e.MAX_BYTES + 1}, {'chunk_bytes': e.CHUNK_BYTES + 1},
                       {'max_bytes': True}, {'chunk_bytes': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.writer(**kwargs)
        writer = self.writer()
        before = (self.directory / 'export.partial').read_bytes()
        with self.assertRaises(ValueError):
            self.writer()
        self.assertEqual((self.directory / 'export.partial').read_bytes(), before)
        self.assertFalse(writer.complete)

    def test_stream_callbacks_cover_chunk_writes_and_hashes(self):
        writer = self.writer(chunk_bytes=32)
        before = self.check_calls
        row = writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]],
                             parameters=DESCRIPTORS, check=self.check)
        self.assertGreaterEqual(self.check_calls - before, 20)
        self.assertEqual(row['shared_export_bytes'], writer.bytes)
        self.assertTrue(row['complete_existing_vjp_observation'])

    def test_shared_endpoint_and_aggregate_cap_is_sticky_without_extension(self):
        writer = self.writer(max_bytes=100000, chunk_bytes=32)
        self.observe_all(writer)
        before = writer.bytes
        writer.max_bytes = before + 40
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.finish(self.payload)
        self.assertTrue(writer.stopped)
        stopped_bytes = writer.bytes
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.finish(self.payload)
        self.assertEqual(writer.bytes, stopped_bytes)
        self.assertEqual(writer.max_bytes, before + 40)
        self.assertFalse(writer.complete)
        self.assertFalse((self.directory / 'export_complete.json').exists())

    def test_callback_stop_sticks_even_when_external_callback_later_recovers(self):
        state = {'stop_once': False}
        def check():
            if state['stop_once']:
                state['stop_once'] = False
                raise e.EvidenceBudgetStop('external transient resource observation')
        writer = e.ComponentEvidenceWriter(self.directory, protocol_sha256=PROTOCOL_SHA,
            parameters=DESCRIPTORS, check=check)
        state['stop_once'] = True
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=check)
        self.assertTrue(writer.stopped)
        before = writer.bytes
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=check)
        self.assertEqual(writer.bytes, before)

    def test_stop_during_file_leaves_partial_suffix_without_complete_destination(self):
        writer = self.writer(max_bytes=256, chunk_bytes=32)
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=self.check)
        self.assertTrue(writer.stopped)
        self.assertFalse((self.directory / 'endpoints' / e.COMPONENTS[0] / 'p0001.npy').exists())
        self.assertTrue((self.directory / 'endpoints' / e.COMPONENTS[0] / 'p0001.npy.partial').exists())
        self.assertTrue(any(path.name.endswith('.partial') for path in self.directory.rglob('*') if path.is_file()))
        self.assertFalse(writer.complete)

    def test_injected_gpu_worker_stop_class_is_used_without_importing_torch(self):
        class WorkerResourceStop(RuntimeError):
            pass
        writer = self.writer(max_bytes=256, chunk_bytes=32, stop_exception=WorkerResourceStop)
        with self.assertRaises(WorkerResourceStop):
            writer.observe(e.COMPONENTS[0], self.endpoints[e.COMPONENTS[0]], parameters=DESCRIPTORS, check=self.check)
        self.assertTrue(writer.stopped)

    def test_file_sha_tamper_and_unsealed_manifest_are_rejected(self):
        self.complete()
        manifest = self.manifest()
        identity = manifest['endpoints'][e.COMPONENTS[0]][0]['file']
        path = self.directory / identity['path']
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'SHA'):
            self.verify()
        path.write_bytes(original)
        (self.directory / 'component_manifest.json').write_bytes(
            (self.directory / 'component_manifest.json').read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'seal'):
            self.verify()

    def test_resealed_file_identity_cannot_override_raw_value_hash(self):
        self.complete()
        manifest = self.manifest()
        cell = manifest['endpoints'][e.COMPONENTS[0]][0]
        path = self.directory / cell['file']['path']
        values = np.load(path)
        values[0] += np.float32(1)
        with path.open('wb') as stream:
            np.save(stream, values, allow_pickle=False)
        cell['file'].update(sha256=sha(path), bytes=path.stat().st_size)
        manifest['files'][cell['file']['path']] = dict(cell['file'])
        self.reseal(manifest)
        with self.assertRaisesRegex(ValueError, 'Raw value SHA'):
            self.verify()

    def test_total_worker_observation_is_checked_against_independent_derivation(self):
        self.complete()
        manifest = self.manifest()
        manifest['worker_total_observations']['combined'][0]['raw_value_sha256'] = 'a' * 64
        self.reseal(manifest)
        with self.assertRaisesRegex(ValueError, 'Derived total'):
            self.verify()

    def test_total_worker_observation_metadata_is_not_ignored(self):
        self.complete()
        manifest = self.manifest()
        manifest['worker_total_observations']['combined'][0]['shape'] = [999]
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()

    def test_actual_unlisted_file_is_rejected_even_under_byte_cap(self):
        self.complete()
        (self.directory / 'unlisted.npy').write_bytes(b'unlisted but within budget')
        with self.assertRaises(ValueError):
            self.verify()

    def test_resealed_paired_output_difference_cannot_claim_gate_agreement(self):
        self.complete()
        manifest = self.manifest()
        identity = manifest['paired']['combined']['generated']['file']
        path = self.directory / identity['path']
        value = np.load(path)
        value.reshape(-1)[0] += np.float32(1)
        with path.open('wb') as stream:
            np.save(stream, value, allow_pickle=False)
        identity.update(sha256=sha(path), bytes=path.stat().st_size)
        manifest['files'][identity['path']] = dict(identity)
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()

    def test_resealed_paired_layout_must_match_actual_array(self):
        self.complete()
        manifest = self.manifest()
        manifest['paired']['combined']['generated']['shape'] = [999]
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()

    def test_resealed_report_gradient_claim_disagreement_is_rejected(self):
        self.complete()
        manifest = self.manifest()
        report_path = self.directory / manifest['diagnostic_report']['path']
        report = json.loads(report_path.read_text())
        report['gates']['gradient.rollout_weighted']['matches'] = False
        self.replace_member(manifest, manifest['diagnostic_report'],
                            json.dumps(report, indent=2, allow_nan=False).encode())
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()

    def test_completion_scope_cannot_be_rewritten_into_scientific_pass(self):
        self.complete()
        path = self.directory / 'export_complete.json'
        value = json.loads(path.read_text())
        value['scientific_passed'] = True
        path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.verify()

    def test_clean_writer_import_does_not_load_torch_model_or_trainers(self):
        root = Path(__file__).resolve().parents[2]
        code = ('import sys; from assets import rollout_component_evidence as e; '
                'assert not any(name.split(".")[0] in {"torch","models","trainers"} '
                'for name in sys.modules)')
        result = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_report_resource_stop_is_sticky_even_if_later_payload_is_changed(self):
        writer = self.writer()
        self.observe_all(writer)
        stopped = copy.deepcopy(self.payload)
        stopped['diagnostic_report']['resource_stopped'] = True
        stopped['diagnostic_report']['primary_error'] = {'type': 'ResourceStop', 'message': 'case deadline',
                                                       'stage': 'compare'}
        before = writer.bytes
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.finish(stopped)
        self.assertTrue(writer.stopped)
        with self.assertRaises(e.EvidenceBudgetStop):
            writer.finish(self.payload)
        self.assertEqual(writer.bytes, before)
        self.assertFalse((self.directory / 'export_complete.json').exists())

    def test_actual_numpy_component_analyzer_integrates_without_model_replay(self):
        self.complete()
        result = e.verify_component_evidence(self.directory / 'component_manifest.json',
            protocol_sha256=PROTOCOL_SHA, check=self.check,
            expected_case=self.payload['diagnostic_report']['case'])
        self.assertTrue(result['artifact_integrity_valid'])
        self.assertEqual(result['observed_equivalence'], 'PASSED')
        self.assertEqual(len(result['component_analyses']), len(DESCRIPTORS))
        p = result['component_analyses'][0]['analysis']['parameters'][0]
        self.assertTrue(p['comparisons']['fresh_vs_combined']['matches'])
        self.assertTrue(p['comparisons']['fresh_vs_exact_sum32']['matches'])
        self.assertFalse(result['scientific_passed'])
        self.assertFalse(result['training_authorized'])

    def test_valid_negative_gradient_evidence_remains_failed_and_not_science(self):
        combined = self.payload['raw_gradient_payload']['gradients']['combined']
        combined['rollout_weighted']['p'][0] += np.float32(0.01)
        combined['total'] = sum_vectors(combined['original_total'], combined['rollout_weighted'])
        for stage in ('rollout_weighted', 'total'):
            self.payload['diagnostic_report']['gates']['gradient.' + stage]['matches'] = False
            self.payload['diagnostic_report']['gradient_comparison'][stage]['matches'] = False
        self.payload['diagnostic_report']['passed'] = False
        self.payload['diagnostic_report']['primary_error'] = {'type': 'RuntimeError',
            'message': 'synthetic frozen equivalence gate failure', 'stage': 'compare'}
        self.complete()
        result = e.verify_component_evidence(self.directory / 'component_manifest.json',
            protocol_sha256=PROTOCOL_SHA, check=self.check,
            expected_case=self.payload['diagnostic_report']['case'])
        self.assertTrue(result['artifact_integrity_valid'])
        self.assertEqual(result['observed_equivalence'], 'FAILED')
        self.assertEqual(result['gradient_comparisons']['rollout_weighted']['failed_parameters'], 1)
        self.assertFalse(result['accepted'])
        self.assertFalse(result['scientific_passed'])

    def test_connected_zero_topology_fails_even_if_numeric_tolerance_allows_tiny_value(self):
        combined = self.payload['raw_gradient_payload']['gradients']['combined']
        combined['rollout_weighted']['zero'][0] = np.float32(1e-8)
        combined['total'] = sum_vectors(combined['original_total'], combined['rollout_weighted'])
        for stage in ('rollout_weighted', 'total'):
            self.payload['diagnostic_report']['gates']['gradient.' + stage]['matches'] = False
            self.payload['diagnostic_report']['gradient_comparison'][stage]['matches'] = False
        self.payload['diagnostic_report']['passed'] = False
        self.complete()
        result = self.verify()
        weighted = result['gradient_comparisons']['rollout_weighted']
        self.assertEqual(weighted['over_tolerance'], 0)
        self.assertEqual(weighted['failed_parameters'], 1)
        self.assertEqual(result['observed_equivalence'], 'FAILED')

    def test_duplicate_or_nonfinite_json_is_rejected_before_use(self):
        self.complete()
        path = self.directory / 'export_complete.json'
        old = path.read_bytes()
        for body in (b'{"status":"first","status":"second"}', b'{"nonfinite":NaN}',
                     b'{"nonfinite":Infinity}'):
            path.write_bytes(body)
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.verify()
        path.write_bytes(old)

    def test_resealed_partial_field_counts_cannot_pass_full_cold_observation(self):
        self.complete()
        manifest = self.manifest()
        report = json.loads((self.directory / manifest['diagnostic_report']['path']).read_text())
        report['counts_actual']['total_field_calls'] = 800
        # Preserving reference_vjps=8 cannot excuse a missing forward/recompute
        # count. This is worker-record agreement, not independent model replay.
        self.replace_member(manifest, manifest['diagnostic_report'],
                            json.dumps(report, indent=2, allow_nan=False).encode())
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()

    def test_resealed_gradient_summary_cannot_contradict_saved_map_and_gate(self):
        self.complete()
        manifest = self.manifest()
        report = json.loads((self.directory / manifest['diagnostic_report']['path']).read_text())
        report['gradient_comparison']['rollout_weighted']['matches'] = False
        self.replace_member(manifest, manifest['diagnostic_report'],
                            json.dumps(report, indent=2, allow_nan=False).encode())
        self.reseal(manifest)
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == '__main__':
    unittest.main()
