"""CPU metadata/inode controls; no native API, GPU, arrays or model calls."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'assets/development_sampling_job_admission_v2.py'
SPEC = importlib.util.spec_from_file_location('_e185_job_admission_cpu_controls_v2', SOURCE)
admission = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(admission)

NOW = 2000000000
HOST = 'a' * 64
BOOT = '00000000-0000-0000-0000-000000000001'
NAMESPACE = 'logs/e185_fixture_cpu_control'
RAW = b'control'


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sample(tick=3100):
    return dict(backend=admission.qpc.BACKEND, host_id=HOST, boot_id=BOOT,
        frequency_hz=1000, tick=tick)


def descriptor(*, target=False):
    start = 1000 if target else 3000
    wall = 60 if target else 900
    return dict(schema=admission.qpc.SCHEMA, backend=admission.qpc.BACKEND,
        host_id=HOST, boot_id=BOOT, frequency_hz=1000,
        owner_nonce=('c' if target else 'd') * 32,
        owner_pid=122 if target else 123,
        owner_create_time=1233.5 if target else 1234.5,
        owner_start_tick=start, owner_deadline_tick=start + wall * 1000,
        wall_seconds=wall)


def binding(rel):
    return dict(path=rel, bytes=len(RAW), sha256=hashlib.sha256(RAW).hexdigest())


def candidate(*, fixture_only=True):
    cluster = binding(NAMESPACE + '/source_cluster_manifest_v1.json')
    proofs = {phase: binding(NAMESPACE + '/current_gpu_proofs/' + phase + '.json')
        for phase in admission.PHASES}
    seals = {phase: binding(NAMESPACE + '/administrative_' + phase + '/dispatch_postpublication_seal.json')
        for phase in admission.PHASES}
    sources = [binding('assets/frozen.py')]
    material = [binding('material/current_material_metadata.json')]
    inputs = [binding('inputs/current_input_metadata.json')]
    rows = sorted([cluster, *proofs.values(), *seals.values(), *sources, *material, *inputs],
        key=lambda row: row['path'])
    request = dict(schema=admission.REQUEST_SCHEMA, fixture_only=fixture_only,
        mode='reference', context_nonce='b' * 32, owner_nonce='d' * 32,
        proof_namespace=NAMESPACE, source_cluster=cluster,
        resource_caps=dict(admission.CAPS), expected_field_calls=6600,
        source_file_bindings=sources, material_file_bindings=material,
        input_file_bindings=inputs,
        required_file_bindings=rows)
    evidence = dict(schema=admission.EVIDENCE_SCHEMA, fixture_only=fixture_only,
        context_nonce='b' * 32, issued_utc=utc(NOW-10), expires_utc=utc(NOW+290),
        target_descriptor=descriptor(target=True), target_final_sample=sample(2000),
        source_cluster=cluster, proof_bindings=proofs, final_outcome_bindings=seals)
    return request, evidence


class MetadataControls(unittest.TestCase):
    def setUp(self):
        self.request, self.evidence = candidate()
        self.owner = dict(pid=123, create_time=1234.5)

    def prepare_metadata(self, **kwargs):
        return admission.validate_entry_metadata(self.request, self.evidence,
            kwargs.get('descriptor', descriptor()), kwargs.get('sample', sample()),
            kwargs.get('owner', self.owner), now_epoch=kwargs.get('now_epoch', NOW))

    def test_fixture_candidate_stays_cpu_pending(self):
        result = self.prepare_metadata()
        self.assertEqual(result['status'], 'PREPARED_FULL_JOB_ENTRY_NOT_CONNECTED')
        self.assertTrue(result['cpu_preparation_only'])
        for key in ('real_backend_admitted', 'execution_ready', 'gpu_capability_issued',
                'native_clock_observed', 'original_final_outcome_authority_verified',
                'model_material_current_verified', 'arrays_decoded', 'training_authorized'):
            self.assertIs(result[key], False)
        for key in ('model_calls', 'cuda_api_calls', 'process_launches', 'optimizer_updates'):
            self.assertEqual(result[key], 0)

    def test_real_flags_do_not_forge_actual_authority(self):
        self.request['fixture_only'] = False
        self.evidence['fixture_only'] = False
        result = self.prepare_metadata()
        self.assertFalse(result['real_backend_admitted'])
        self.assertFalse(result['original_final_outcome_authority_verified'])

    def test_300_freshness_and_original_900_budget_are_separate(self):
        result = self.prepare_metadata()
        self.assertEqual(result['original_target_freshness']['freshness_seconds'], 300)
        self.assertEqual(result['original_job_lifetime']['wall_seconds'], 900)
        self.assertFalse(result['target_evidence_renewed'])
        self.assertEqual(result['original_job_lifetime']['original_deadline_tick'], 903000)

    def test_target_expiry_is_exclusive(self):
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(now_epoch=NOW+290)

    def test_future_target_issue_rejected(self):
        self.evidence['issued_utc'] = utc(NOW+1)
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_widened_target_ttl_rejected(self):
        self.evidence['expires_utc'] = utc(NOW+291)
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_bool_now_rejected(self):
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(now_epoch=True)

    def test_invalid_utc_rejected(self):
        for value in ('2033-99-99T00:00:00Z', '2033-05-18T03:33:20+00:00', True):
            self.evidence['issued_utc'] = value
            with self.subTest(value=value), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_fixture_disguise_rejected(self):
        self.request['fixture_only'] = False
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_exact_fixture_type_rejected(self):
        for value in (0, 1, 'false', None):
            self.request['fixture_only'] = value
            with self.subTest(value=value), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_closed_request_fields_reject_callback(self):
        self.request['admission_validator'] = lambda: True
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_closed_candidate_evidence_fields(self):
        self.evidence['admitted'] = True
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_context_nonce_mismatch(self):
        self.evidence['context_nonce'] = 'e' * 32
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_old_consumed_e183_or_e184_namespace_rejected(self):
        for value in admission.BLOCKED_PROOF_NAMESPACES:
            for namespace in (value, value + '/renewed'):
                self.request['proof_namespace'] = namespace
                with self.subTest(namespace=namespace), self.assertRaises(admission.AdmissionError):
                    self.prepare_metadata()

    def test_namespace_escape_rejected(self):
        for value in ('../logs/fresh', '/logs/fresh', 'logs//fresh', 'logs\\fresh', 'F:/logs/fresh'):
            self.request['proof_namespace'] = value
            with self.subTest(value=value), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_source_cluster_identity_mismatch(self):
        self.evidence['source_cluster'] = {**self.request['source_cluster'], 'sha256': 'f' * 64}
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_missing_final_outcome_phase_rejected(self):
        del self.evidence['final_outcome_bindings']['source_cost']
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_wrong_phase_seal_path_rejected(self):
        self.evidence['final_outcome_bindings']['target'] = binding(NAMESPACE + '/target.json')
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_missing_file_custody_rejected(self):
        self.request['required_file_bindings'] = self.request['required_file_bindings'][1:]
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_every_declared_custody_row_is_mandatory(self):
        original = self.request['required_file_bindings']
        for index, row in enumerate(original):
            self.request['required_file_bindings'] = original[:index] + original[index+1:]
            with self.subTest(path=row['path']), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_source_material_input_declarations_are_required_nonempty(self):
        original = copy.deepcopy(self.request)
        for group in ('source_file_bindings', 'material_file_bindings', 'input_file_bindings'):
            self.request = copy.deepcopy(original); self.request[group] = []
            with self.subTest(group=group), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_declared_source_material_input_bytes_must_match_custody(self):
        original = copy.deepcopy(self.request)
        for group in ('source_file_bindings', 'material_file_bindings', 'input_file_bindings'):
            self.request = copy.deepcopy(original)
            self.request[group][0] = {**self.request[group][0], 'sha256': 'e' * 64}
            with self.subTest(group=group), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_optional_extra_cannot_hide_in_declared_closure(self):
        self.request['required_file_bindings'].append(binding('undeclared/optional.json'))
        self.request['required_file_bindings'].sort(key=lambda row: row['path'])
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_declared_candidate_closure_does_not_claim_trusted_completeness(self):
        result = self.prepare_metadata()
        self.assertTrue(result['declared_file_closure_complete'])
        self.assertFalse(result['trusted_source_closure_verified'])
        self.assertFalse(result['trusted_material_and_inputs_verified'])

    def test_unsorted_or_duplicate_file_list_rejected(self):
        original = self.request['required_file_bindings']
        for value in (list(reversed(original)), original + [original[-1]]):
            self.request['required_file_bindings'] = value
            with self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()

    def test_expanded_or_retyped_caps_rejected(self):
        for key, value in admission.CAPS.items():
            for replacement in (value+1, float(value), True):
                self.request['resource_caps'] = {**admission.CAPS, key: replacement}
                with self.subTest(key=key, replacement=replacement), self.assertRaises(admission.AdmissionError):
                    self.prepare_metadata()

    def test_wrong_owner_pid_birth_nonce_rejected(self):
        for owner in (dict(pid=124, create_time=1234.5), dict(pid=123, create_time=1234.6),
                dict(pid=True, create_time=1234.5), dict(pid=123, create_time=1234)):
            with self.subTest(owner=owner), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata(owner=owner)
        self.request['owner_nonce'] = 'e' * 32
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_wrong_host_boot_frequency_backend_domain_rejected(self):
        for key, value in (('host_id', 'f' * 64), ('boot_id', '00000000-0000-0000-0000-000000000002'),
                ('frequency_hz', 2000), ('backend', 'python_perf_counter')):
            with self.subTest(key=key), self.assertRaises(admission.AdmissionError):
                self.prepare_metadata(sample={**sample(), key: value})

    def test_extended_or_reset_deadline_rejected(self):
        changed = descriptor()
        changed['owner_deadline_tick'] += 1
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(descriptor=changed)
        changed = descriptor()
        changed['wall_seconds'] = 901
        changed['owner_deadline_tick'] += 1000
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(descriptor=changed)

    def test_job_deadline_is_exclusive(self):
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(sample=sample(903000))

    def test_job_cannot_begin_before_target_final(self):
        changed = descriptor()
        changed['owner_start_tick'] = 1900
        changed['owner_deadline_tick'] = 901900
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(descriptor=changed)

    def test_job_cannot_reuse_target_owner_nonce(self):
        self.request['owner_nonce'] = 'c' * 32
        changed = descriptor(); changed['owner_nonce'] = 'c' * 32
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata(descriptor=changed)

    def test_target_owner_deadline_preserved(self):
        self.evidence['target_final_sample']['tick'] = 61000
        with self.assertRaises(admission.AdmissionError):
            self.prepare_metadata()

    def test_timing_mode_fixed_8500_counts(self):
        self.request.update(mode='timing', expected_field_calls=8500)
        self.assertEqual(self.prepare_metadata()['expected_field_calls'], 8500)
        for value in (6600, 10000, True):
            self.request['expected_field_calls'] = value
            with self.assertRaises(admission.AdmissionError):
                self.prepare_metadata()


class FileAndConsumptionControls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.request, self.evidence = candidate()
        self.owner = dict(pid=123, create_time=1234.5)
        for row in self.request['required_file_bindings']:
            path = self.root / row['path']; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(RAW)

    def snapshot(self, **kwargs):
        return admission.capture_file_set(self.request['required_file_bindings'],
            root=self.root, fixture_only=kwargs.get('fixture_only', True))

    def prepared(self, snapshot=None):
        return admission.prepare_job_entry(self.request, self.evidence, descriptor(), sample(),
            self.owner, now_epoch=NOW, file_snapshot=self.snapshot() if snapshot is None else snapshot)

    def test_stable_file_set_is_cpu_observation_only(self):
        snapshot = self.snapshot()
        result = admission.recheck_file_set(snapshot,
            expected_bindings=self.request['required_file_bindings'])
        self.assertEqual(result['schema'], admission.SNAPSHOT_SCHEMA)
        self.assertTrue(result['cpu_observation_only'])
        self.assertFalse(result['gpu_capability_issued'])
        self.assertEqual(len(result['files']), 16)
        self.assertGreater(result['files'][0]['original_inode'], 0)

    def test_changed_bytes_rejected(self):
        snapshot = self.snapshot()
        (self.root / 'assets/frozen.py').write_bytes(b'changed')
        with self.assertRaises(admission.AdmissionError):
            admission.recheck_file_set(snapshot)

    def test_same_byte_replacement_rejected(self):
        snapshot = self.snapshot()
        path = self.root / 'assets/frozen.py'
        replacement = path.with_name('replacement.py'); replacement.write_bytes(RAW)
        replacement.replace(path)
        with self.assertRaises(admission.AdmissionError):
            admission.recheck_file_set(snapshot)

    def test_changed_binding_set_rejected(self):
        snapshot = self.snapshot()
        with self.assertRaises(admission.AdmissionError):
            admission.recheck_file_set(snapshot,
                expected_bindings=self.request['required_file_bindings'][1:])

    def test_bool_callback_serialized_snapshot_rejected(self):
        snapshot = self.snapshot()
        for value in (True, lambda: True, snapshot.receipt(), object.__new__(admission.OriginalFileSet)):
            with self.subTest(type=type(value).__name__), self.assertRaises(admission.AdmissionError):
                admission.recheck_file_set(value)

    def test_public_snapshot_or_entry_constructor_rejected(self):
        for cls in (admission.OriginalFileSet, admission.PreparedJobEntry, admission.JobAdmissionCapability):
            with self.subTest(cls=cls.__name__), self.assertRaises(admission.AdmissionError):
                cls()

    def test_file_set_fixture_provenance_cannot_be_relabeled(self):
        with self.assertRaises(admission.AdmissionError):
            self.prepared(self.snapshot(fixture_only=False))

    def test_prepared_entry_once_never_admits_gpu(self):
        entry = self.prepared()
        result = admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)
        self.assertEqual(result['status'], 'PREPARED_CPU_ENTRY_CONSUMED_NO_GPU_AUTHORITY')
        self.assertFalse(result['real_backend_admitted'])
        self.assertFalse(result['gpu_capability_issued'])
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3300), now_epoch=NOW+2)

    def test_failed_expired_consumption_cannot_retry(self):
        entry = self.prepared()
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+290)
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)

    def test_prepared_tick_regression_rejected_and_consumed(self):
        entry = self.prepared()
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3099), now_epoch=NOW+1)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)

    def test_prepared_utc_regression_rejected_and_consumed(self):
        entry = self.prepared()
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW-1)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)

    def test_failed_changed_file_consumption_cannot_retry(self):
        entry = self.prepared()
        path = self.root / 'assets/frozen.py'; path.write_bytes(b'changed')
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)
        path.write_bytes(RAW)
        with self.assertRaises(admission.AdmissionError):
            admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)

    def test_candidate_copy_mutation_does_not_rewrite_prepared_context(self):
        entry = self.prepared()
        self.evidence['expires_utc'] = utc(NOW+900)
        self.request['resource_caps']['wall_seconds'] = 1800
        result = admission.consume_prepared_entry(entry, sample(3200), now_epoch=NOW+1)
        self.assertEqual(result['original_target_freshness']['expires_epoch'], NOW+290)
        self.assertEqual(result['original_job_lifetime']['wall_seconds'], 900)

    def test_serialized_bool_callback_and_forged_entry_cannot_consume(self):
        entry = self.prepared()
        for value in (True, lambda: entry, entry.receipt(), object.__new__(admission.PreparedJobEntry)):
            with self.subTest(type=type(value).__name__), self.assertRaises(admission.AdmissionError):
                admission.consume_prepared_entry(value, sample(3200), now_epoch=NOW+1)

    def test_bool_callback_json_prepared_and_forged_capability_cannot_admit(self):
        entry = self.prepared()
        for value in (True, lambda: True, dict(status='ADMITTED'), entry,
                object.__new__(admission.JobAdmissionCapability)):
            with self.subTest(type=type(value).__name__), self.assertRaises(admission.AdmissionError):
                admission.require_job_capability(value, descriptor=descriptor(),
                    owner=self.owner, caps=admission.CAPS)

    def test_file_hash_change_during_read_rejected(self):
        path = self.root / 'assets/frozen.py'
        original_open = Path.open
        class ChangingStream:
            def __enter__(self):
                return io.BytesIO(RAW)
            def __exit__(self, *unused):
                with original_open(path, 'wb') as stream:
                    stream.write(b'changed')
        with mock.patch.object(admission.Path, 'open', return_value=ChangingStream()):
            with self.assertRaises(admission.AdmissionError):
                admission._stable_file(self.root, binding('assets/frozen.py'))


class ImportAndDefaultControls(unittest.TestCase):
    def test_import_no_native_file_process_model_or_package_initializer_io(self):
        raw = SOURCE.read_bytes()
        namespace = dict(__name__='_e185_no_io_admission')
        before = {name: sys.modules.get(name) for name in ('torch', 'models', 'datasets', 'utils')}
        with mock.patch('builtins.open', side_effect=AssertionError('explicit file IO')):
            exec(compile(raw, str(SOURCE), 'exec'), namespace)
        self.assertEqual(before, {name: sys.modules.get(name) for name in before})
        self.assertFalse(namespace['REAL_JOB_ADMISSION_IMPLEMENTED'])

    def test_default_cli_claims_only_pending_cpu_preparation(self):
        output = io.StringIO()
        with mock.patch('sys.stdout', output):
            admission.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result['status'], 'NOT_ADMITTED_FULL_JOB_NATIVE_INTEGRATION_PENDING')
        self.assertFalse(result['real_backend_admitted'])
        self.assertFalse(result['target_evidence_renewed'])
        self.assertEqual(result['original_full_job_wall_seconds'], 900)
        self.assertEqual(result['target_ttl_seconds'], 300)

    def test_direct_cli_from_external_cwd_does_not_need_pythonpath(self):
        original_cwd = Path.cwd()
        original_path = list(sys.path)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as current:
            try:
                os.chdir(current)
                sys.path[:] = [entry for entry in original_path
                    if Path(entry).absolute() != ROOT]
                self.assertNotIn(str(ROOT), sys.path)
                with mock.patch.dict(os.environ, {'PYTHONPATH': ''}), mock.patch('sys.stdout', output):
                    result_namespace = runpy.run_path(str(SOURCE), run_name='__main__')
                # Cached imported namespaces cannot mask a broken bootstrap:
                # the script itself must have restored the repository entry.
                self.assertEqual(sys.path[0], str(ROOT))
                self.assertFalse(result_namespace['REAL_JOB_ADMISSION_IMPLEMENTED'])
            finally:
                sys.path[:] = original_path
                os.chdir(original_cwd)
        result = json.loads(output.getvalue())
        self.assertEqual(result['status'], 'NOT_ADMITTED_FULL_JOB_NATIVE_INTEGRATION_PENDING')
        self.assertFalse(result['gpu_capability_issued'])


if __name__ == '__main__':
    unittest.main()
