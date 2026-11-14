"""E189 private CPU grouped-custody checks; no real files/arrays/native/model."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_material_v2 as material

SOURCE = ROOT / 'assets/development_sampling_job_admission_v3.py'
SPEC = importlib.util.spec_from_file_location('_e189_job_entry_controls_v3', SOURCE)
admission = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(admission)
NOW = 2000000000
HOST = 'a' * 64
BOOT = '00000000-0000-0000-0000-000000000001'
RAW = b'private CPU entry file'


def check():
    pass


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sample(tick=3100):
    return dict(backend=admission.previous.qpc.BACKEND, host_id=HOST, boot_id=BOOT,
                frequency_hz=1000, tick=tick)


def descriptor(*, target=False):
    start = 1000 if target else 3000
    wall = 60 if target else 900
    return dict(schema=admission.previous.qpc.SCHEMA, backend=admission.previous.qpc.BACKEND,
        host_id=HOST, boot_id=BOOT, frequency_hz=1000,
        owner_nonce=('c' if target else 'd') * 32, owner_pid=122 if target else 123,
        owner_create_time=1233.5 if target else 1234.5, owner_start_tick=start,
        owner_deadline_tick=start + wall * 1000, wall_seconds=wall)


def binding(relative, raw=RAW):
    return dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def candidate(*, fixture_only=True):
    namespace = admission.NAMESPACE + '/private_fixture_control' if fixture_only else admission.NAMESPACE
    profile = material.trusted_profile()
    if fixture_only:
        profile['fixture_only'] = True
        for row in profile['materials']:
            raw = b'' if row['role'] == 'source_utils_init' else ('private:' + row['role']).encode('ascii')
            row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    cluster = binding(namespace + '/source_cluster_manifest_v1.json')
    proofs = {phase: binding(namespace + '/current_gpu_proofs/' + phase + '.json') for phase in admission.PHASES}
    seals = {phase: binding(namespace + '/administrative_' + phase + '/dispatch_postpublication_seal.json')
             for phase in admission.PHASES}
    sources = [{key: row[key] for key in ('path', 'bytes', 'sha256')}
               for row in profile['materials'] if row['role'].startswith('source_')]
    sources.extend(binding(path) for path in admission.SOURCE_DEPENDENCIES)
    sources.sort(key=lambda row: row['path'])
    rows = sorted([cluster, *sources, *proofs.values(), *seals.values()], key=lambda row: row['path'])
    request = dict(schema=admission.REQUEST_SCHEMA, fixture_only=fixture_only, mode='reference',
        context_nonce='b' * 32, owner_nonce='d' * 32, proof_namespace=namespace,
        source_cluster=cluster, resource_caps=dict(admission.CAPS), expected_field_calls=6600,
        source_file_bindings=sources, material_profile=profile, required_small_file_bindings=rows)
    evidence = dict(schema=admission.EVIDENCE_SCHEMA, fixture_only=fixture_only, context_nonce='b' * 32,
        issued_utc=utc(NOW - 10), expires_utc=utc(NOW + 290), target_descriptor=descriptor(target=True),
        target_final_sample=sample(2000), source_cluster=cluster,
        proof_bindings=proofs, final_outcome_bindings=seals)
    return request, evidence


def install(root, request):
    """Create synthetic small files and fixed logical material paths under temp root."""
    for row in request['material_profile']['materials']:
        raw = b'' if row['role'] == 'source_utils_init' else ('private:' + row['role']).encode('ascii')
        path = root / row['path']; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    material_paths = {row['path'] for row in request['material_profile']['materials']}
    for row in request['required_small_file_bindings']:
        if row['path'] not in material_paths:
            path = root / row['path']; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(RAW)


class MetadataControls(unittest.TestCase):
    def setUp(self):
        self.request, self.evidence = candidate()
        self.owner = dict(pid=123, create_time=1234.5)

    def validate(self, **kwargs):
        return admission.validate_entry_metadata(self.request, self.evidence,
            kwargs.get('descriptor', descriptor()), kwargs.get('sample', sample()),
            kwargs.get('owner', self.owner), now_epoch=kwargs.get('now_epoch', NOW))

    def test_trusted_1878mb_checkpoint_metadata_accepts_separate_raw_budget(self):
        self.request, self.evidence = candidate(fixture_only=False)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Pure metadata must not read')):
            result = self.validate()
        checkpoint = next(row for row in self.request['material_profile']['materials'] if row['role'] == 'checkpoint')
        self.assertEqual(checkpoint['bytes'], 1878148394)
        self.assertGreater(checkpoint['bytes'], result['output_export_max_bytes'])
        self.assertEqual(result['raw_material_pass_max_bytes'], (2 << 30) + (32 << 20))
        self.assertEqual(result['small_closure_max_bytes'], 32 << 20)
        self.assertFalse(result['gpu_capability_issued'])

    def test_fixture_receipt_is_candidate_without_native_authority(self):
        result = self.validate()
        self.assertEqual(result['status'], 'CPU_GROUPED_ENTRY_CANDIDATE_NO_NATIVE_AUTHORITY')
        self.assertTrue(result['candidate_small_closure_complete'])
        for key in ('trusted_native_source_closure_verified', 'native_clock_observed', 'native_job_verified',
                    'gpu_capability_issued', 'execution_ready', 'arrays_decoded', 'model_material_current_verified'):
            self.assertIs(result[key], False)

    def test_fixture_cannot_use_real_namespace(self):
        self.request['proof_namespace'] = admission.NAMESPACE
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_real_cannot_use_private_or_old_namespace(self):
        self.request, self.evidence = candidate(fixture_only=False)
        for name in (admission.NAMESPACE + '/private_fixture_bad', *admission.previous.BLOCKED_PROOF_NAMESPACES):
            self.request['proof_namespace'] = name
            with self.subTest(name=name), self.assertRaises(admission.AdmissionError): self.validate()

    def test_material_provenance_mismatch_rejected(self):
        self.request['material_profile']['fixture_only'] = False
        with self.assertRaises((admission.AdmissionError, material.MaterialError)): self.validate()

    def test_source_material_overlap_hash_mismatch_rejected(self):
        row = next(row for row in self.request['source_file_bindings'] if row['path'] == 'models/transformer.py')
        row['sha256'] = 'f' * 64
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_missing_material_source_overlap_rejected(self):
        self.request['source_file_bindings'] = [row for row in self.request['source_file_bindings']
                                              if row['path'] != 'models/transformer.py']
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_missing_direct_entry_dependency_rejected(self):
        self.request['source_file_bindings'] = [row for row in self.request['source_file_bindings']
                                              if row['path'] != admission.SOURCE_DEPENDENCIES[0]]
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_raw_checkpoint_cannot_be_small_source(self):
        row = next(row for row in self.request['material_profile']['materials'] if row['role'] == 'checkpoint')
        self.request['source_file_bindings'].append({key: row[key] for key in ('path', 'bytes', 'sha256')})
        self.request['source_file_bindings'].sort(key=lambda row: row['path'])
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_missing_proof_and_wrong_seal_paths_rejected(self):
        del self.evidence['proof_bindings']['source_cost']
        with self.assertRaises(admission.AdmissionError): self.validate()
        self.request, self.evidence = candidate()
        self.evidence['final_outcome_bindings']['target']['path'] = self.request['proof_namespace'] + '/wrong.json'
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_small_exact_union_missing_or_extra_rejected(self):
        self.request['required_small_file_bindings'].pop()
        with self.assertRaises(admission.AdmissionError): self.validate()
        self.request, self.evidence = candidate()
        self.request['required_small_file_bindings'].append(binding(self.request['proof_namespace'] + '/extra.json'))
        self.request['required_small_file_bindings'].sort(key=lambda row: row['path'])
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_duplicate_and_unsorted_sources_rejected(self):
        self.request['source_file_bindings'].reverse()
        with self.assertRaises(admission.AdmissionError): self.validate()
        self.request, self.evidence = candidate()
        self.request['source_file_bindings'].insert(0, copy.deepcopy(self.request['source_file_bindings'][0]))
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_target_expiry_future_and_widening_rejected(self):
        for issued, expires, now in ((NOW - 10, NOW + 290, NOW + 290),
                                    (NOW + 1, NOW + 290, NOW), (NOW - 10, NOW + 291, NOW)):
            self.evidence['issued_utc'] = utc(issued); self.evidence['expires_utc'] = utc(expires)
            with self.subTest(issued=issued, expires=expires), self.assertRaises(admission.AdmissionError):
                self.validate(now_epoch=now)

    def test_caps_bools_and_extended_owner_rejected(self):
        self.request['resource_caps']['field_calls'] = True
        with self.assertRaises(admission.AdmissionError): self.validate()
        self.request, self.evidence = candidate()
        changed = descriptor(); changed['owner_deadline_tick'] += 1
        with self.assertRaises(admission.AdmissionError): self.validate(descriptor=changed)

    def test_domain_owner_and_target_origin_rejected(self):
        changed = sample(); changed['boot_id'] = '00000000-0000-0000-0000-000000000002'
        with self.assertRaises(admission.AdmissionError): self.validate(sample=changed)
        with self.assertRaises(admission.AdmissionError): self.validate(owner=dict(pid=124, create_time=1234.5))
        self.evidence['target_final_sample'] = sample(3500)
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_closed_fields_bool_time_and_call_count_rejected(self):
        self.request['admit'] = lambda: True
        with self.assertRaises(admission.AdmissionError): self.validate()
        self.request, self.evidence = candidate()
        with self.assertRaises(admission.AdmissionError): self.validate(now_epoch=True)
        self.request['expected_field_calls'] = 8500
        with self.assertRaises(admission.AdmissionError): self.validate()

    def test_timing_expected_count_and_separate_clocks(self):
        self.request.update(mode='timing', expected_field_calls=8500)
        result = self.validate()
        self.assertEqual(result['original_job_lifetime']['wall_seconds'], 900)
        self.assertEqual(result['original_target_freshness']['freshness_seconds'], 300)
        self.assertFalse(result['original_owner_extended'])

    def test_small_file_and_total_limits_reject_before_io(self):
        with self.assertRaises(admission.AdmissionError): admission.validate_binding(dict(path='assets/a.py', bytes=(1 << 20) + 1, sha256='a' * 64))
        rows = [dict(path='assets/file_%03d.py' % i, bytes=1 << 20, sha256='a' * 64) for i in range(33)]
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Oversize read')):
            with self.assertRaises(admission.AdmissionError): admission.capture_file_set(rows, root=ROOT, fixture_only=True, check=check)


class CustodyControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='e189_grouped_entry_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.request, self.evidence = candidate()
        self.owner = dict(pid=123, create_time=1234.5)
        install(self.root, self.request)
        self.files = admission.capture_file_set(self.request['required_small_file_bindings'],
            root=self.root, fixture_only=True, check=check)
        self.material = material.capture_material_files(self.root, self.request['material_profile'],
            fixture_only=True, check=check)

    def prepare(self, **kwargs):
        return admission.prepare_job_entry(self.request, self.evidence, descriptor(), sample(), self.owner,
            now_epoch=NOW, file_snapshot=kwargs.get('files', self.files),
            material_custody=kwargs.get('material', self.material), check=kwargs.get('check', check))

    def consume(self, entry, **kwargs):
        return admission.consume_prepared_entry(entry, kwargs.get('sample', sample(3200)),
            now_epoch=kwargs.get('now_epoch', NOW + 1), check=kwargs.get('check', check))

    def test_success_has_one_material_recheck_and_no_authority(self):
        entry = self.prepare()
        self.assertEqual(self.material.receipt()['raw_read_passes'], 1)
        result = self.consume(entry)
        self.assertEqual(result['status'], 'CPU_GROUPED_ENTRY_CONSUMED_NO_NATIVE_AUTHORITY')
        self.assertEqual(result['material_custody']['raw_read_passes'], 2)
        self.assertTrue(result['material_custody_verified'])
        self.assertTrue(result['original_small_files_verified'])
        for key in ('native_clock_observed', 'native_job_verified', 'gpu_capability_issued',
                    'execution_ready', 'model_material_current_verified', 'arrays_decoded'):
            self.assertIs(result[key], False)

    def test_success_and_failure_are_single_use(self):
        entry = self.prepare(); self.consume(entry)
        with self.assertRaises(admission.AdmissionError): self.consume(entry)
        entry = self.prepare()
        with self.assertRaises(admission.AdmissionError): self.consume(entry, now_epoch=NOW + 290)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError): self.consume(entry)

    def test_tick_and_utc_regression_consume_before_rejection(self):
        for kwargs in (dict(sample=sample(3099)), dict(now_epoch=NOW - 1)):
            entry = self.prepare()
            with self.subTest(kwargs=kwargs), self.assertRaises(admission.AdmissionError): self.consume(entry, **kwargs)
            self.assertTrue(entry.receipt()['cpu_entry_consumed'])

    def test_budget_error_preserved_and_entry_consumed(self):
        entry = self.prepare(); original = RuntimeError('original CPU observer stop')
        def stop(): raise original
        with self.assertRaises(RuntimeError) as caught: self.consume(entry, check=stop)
        self.assertIs(caught.exception, original)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError): self.consume(entry)

    def test_same_byte_small_inode_replacement_rejected(self):
        entry = self.prepare(); path = self.root / self.request['source_cluster']['path']
        old = path.stat(); replacement = path.with_name('replacement.tmp'); replacement.write_bytes(path.read_bytes())
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns)); os.replace(replacement, path)
        with self.assertRaises(admission.AdmissionError): self.consume(entry)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(admission.AdmissionError): self.files.receipt()

    def test_changed_small_bytes_rejected(self):
        entry = self.prepare(); path = self.root / self.request['source_cluster']['path']
        path.write_bytes(b'changed bytes')
        with self.assertRaises(admission.AdmissionError): self.consume(entry)

    def test_same_byte_checkpoint_inode_replacement_rejected(self):
        entry = self.prepare(); row = next(row for row in self.request['material_profile']['materials'] if row['role'] == 'checkpoint')
        path = self.root / row['path']; replacement = path.with_name('replacement.tmp'); replacement.write_bytes(path.read_bytes())
        old = path.stat(); os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns)); os.replace(replacement, path)
        with self.assertRaises(material.MaterialError): self.consume(entry)
        self.assertTrue(entry.receipt()['cpu_entry_consumed'])
        with self.assertRaises(material.MaterialError): self.material.receipt()

    def test_forged_json_bool_and_unregistered_tokens_reject_before_io(self):
        values = (True, self.files.receipt(), object.__new__(admission.OriginalFileSet))
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Forged token read')):
            for value in values:
                with self.subTest(value=type(value).__name__), self.assertRaises(admission.AdmissionError): self.prepare(files=value)
            for value in (True, self.material.receipt(), object.__new__(material.MaterialCustody)):
                with self.subTest(value=type(value).__name__), self.assertRaises((admission.AdmissionError, material.MaterialError)):
                    self.prepare(material=value)

    def test_cross_registry_material_token_rejected(self):
        foreign_spec = importlib.util.spec_from_file_location('_e189_foreign_material_registry', ROOT / 'assets/development_sampling_full_material_v2.py')
        foreign = importlib.util.module_from_spec(foreign_spec); foreign_spec.loader.exec_module(foreign)
        token = foreign.capture_material_files(self.root, self.request['material_profile'], fixture_only=True, check=check)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Cross registry read')):
            with self.assertRaises(admission.AdmissionError): self.prepare(material=token)

    def test_cross_root_material_token_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e189_other_root_') as directory:
            other = Path(directory); install(other, self.request)
            token = material.capture_material_files(other, self.request['material_profile'], fixture_only=True, check=check)
            with self.assertRaises(admission.AdmissionError): self.prepare(material=token)

    def test_request_evidence_mutation_cannot_change_frozen_entry(self):
        entry = self.prepare()
        self.request['source_file_bindings'].clear(); self.evidence['expires_utc'] = utc(NOW - 1)
        result = self.consume(entry)
        self.assertTrue(result['cpu_entry_consumed'])
        self.assertEqual(result['expected_field_calls'], 6600)

    def test_receipt_mutation_cannot_change_original_custody(self):
        entry = self.prepare()
        snapshot = self.material.receipt(); snapshot['original_files'][0]['identity']['inode'] = 1
        small = self.files.receipt(); small['files'][0]['binding']['sha256'] = 'f' * 64
        self.assertTrue(self.consume(entry)['material_custody_verified'])

    def test_partial_small_capture_checks_fstat_against_path_observation(self):
        row = self.request['required_small_file_bindings'][0]
        original = os.fstat
        def changed(descriptor_number):
            observed = original(descriptor_number)
            values = list(observed); values[1] += 1
            return os.stat_result(values)
        with mock.patch.object(admission.os, 'fstat', side_effect=changed):
            with self.assertRaises(admission.AdmissionError):
                admission.capture_file_set([row], root=self.root, fixture_only=True, check=check)

    def test_recheck_check_failure_invalidates_small_token(self):
        error = RuntimeError('read stop')
        def stop(): raise error
        with self.assertRaises(RuntimeError) as caught:
            admission.recheck_file_set(self.files, expected_bindings=self.request['required_small_file_bindings'], check=stop)
        self.assertIs(caught.exception, error)
        with self.assertRaises(admission.AdmissionError): self.files.receipt()

    def test_no_gpu_capability_from_any_candidate_or_token(self):
        entry = self.prepare()
        with mock.patch.object(Path, 'open', side_effect=AssertionError('Authority refusal must precede read')):
            for value in (entry, self.material, self.files, True, {}, lambda: True, object.__new__(admission.JobAdmissionCapability)):
                with self.subTest(value=type(value).__name__), self.assertRaises(admission.AdmissionError):
                    admission.require_job_capability(value)
        with self.assertRaises(admission.AdmissionError): admission.JobAdmissionCapability()

    def test_default_and_unknown_cli_have_no_io_or_real_execution(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No CLI file I/O')):
            with mock.patch('sys.stdout', new=io.StringIO()) as output:
                self.assertEqual(admission.main([]), 0)
                self.assertFalse(json.loads(output.getvalue())['native_capability_issuer_implemented'])
            self.assertEqual(admission.main(['--gpu']), 2)


if __name__ == '__main__':
    unittest.main()
