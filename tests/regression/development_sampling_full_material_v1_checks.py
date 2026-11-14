"""Fresh private CPU controls for fixed raw material custody; never real inputs."""
from __future__ import annotations

import copy
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_material_v1 as material


def fixture_profile():
    profile = material.trusted_profile(); profile['fixture_only'] = True
    payloads = {}
    for row in profile['materials']:
        raw = b'' if row['role'] == 'source_utils_init' else b'private fixture:' + row['role'].encode('ascii')
        row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest()
        payloads[row['path']] = raw
    return profile, payloads


def role(profile, name):
    return next(row for row in profile['materials'] if row['role'] == name)


def populate(root, payloads):
    for relative, raw in payloads.items():
        target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)


class StreamProxy:
    def __init__(self, stream, read):
        self.stream = stream; self.reader = read
    def __enter__(self):
        self.stream.__enter__(); return self
    def __exit__(self, *args):
        return self.stream.__exit__(*args)
    def fileno(self):
        return self.stream.fileno()
    def read(self, count):
        return self.reader(self.stream, count)


class FullMaterialChecks(unittest.TestCase):
    def test_01_trusted_profile_is_pure_complete_and_real_checkpoint_exceeds_export_cap(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No default file reads')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No default file metadata')):
            profile = material.trusted_profile()
            self.assertEqual(material.validate_profile(profile), profile)
            self.assertEqual(len(profile['materials']), 16)
            self.assertFalse(profile['fixture_only'])
            self.assertEqual(role(profile, 'checkpoint')['bytes'], 1878148394)
            self.assertGreater(role(profile, 'checkpoint')['bytes'], material.OUTPUT_EXPORT_MAX_BYTES)

    def test_02_fixture_keeps_every_original_role_and_path(self):
        profile, _ = fixture_profile()
        self.assertEqual(material.validate_profile(profile), profile)
        self.assertEqual({(r['role'], r['path']) for r in profile['materials']},
                         {(r['role'], r['path']) for r in material.trusted_profile()['materials']})

    def test_03_private_capture_attests_only_raw_cpu_bytes(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            receipt = token.receipt()
            self.assertIs(type(token), material.MaterialCustody)
            self.assertTrue(receipt['raw_checkpoint_bytes_verified'])
            self.assertFalse(receipt['real_checkpoint_bytes_current_verified'])
            self.assertEqual(receipt['raw_bytes_read_this_pass'], sum(map(len, payloads.values())))
            self.assertEqual(receipt['raw_read_passes'], 1)
            for field in ('arrays_decoded', 'encoder_current_verified', 'eval_verified', 'no_grad_verified',
                          'actual_authority', 'gpu_capability_issued', 'real_backend_admitted',
                          'real_reference_admitted', 'execution_ready', 'physical_bank_array_audit_verified',
                          'target_evidence_renewed', 'original_owner_extended', 'native_clock_observed'):
                self.assertIs(receipt[field], False, field)

    def test_04_complete_recheck_rehashes_same_original_files(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            original = token.receipt()
            receipt = material.recheck_material_files(token, expected_profile=profile)
            self.assertEqual(receipt['original_files'], original['original_files'])
            self.assertEqual(receipt['raw_read_passes'], 2)
            self.assertEqual(receipt['cumulative_raw_bytes_read'], 2 * original['raw_bytes_read_this_pass'])

    def test_05_opaque_registration_rejects_constructor_forged_boolean_dict_callback(self):
        with self.assertRaises(material.MaterialError):
            material.MaterialCustody()
        profile, _ = fixture_profile()
        for value in (True, {}, lambda: True, object.__new__(material.MaterialCustody)):
            with self.subTest(value=type(value).__name__), self.assertRaises(material.MaterialError):
                material.recheck_material_files(value, expected_profile=profile)

    def test_06_explicit_capture_fixture_provenance_is_exact(self):
        profile, _ = fixture_profile()
        for provenance in (False, 1, None):
            with self.subTest(value=provenance), mock.patch.object(Path, 'lstat', side_effect=AssertionError('No file read')), \
                 self.assertRaises(material.MaterialError):
                material.capture_material_files(ROOT, profile, fixture_only=provenance)

    def test_07_real_profile_rejects_size_hash_and_extra_material_drift(self):
        profile = material.trusted_profile()
        variants = []
        changed = copy.deepcopy(profile); role(changed, 'checkpoint')['sha256'] = '1' * 64; variants.append(changed)
        changed = copy.deepcopy(profile); role(changed, 'checkpoint')['bytes'] -= 1; variants.append(changed)
        changed = copy.deepcopy(profile); changed['materials'].append(copy.deepcopy(changed['materials'][0])); variants.append(changed)
        for value in variants:
            with self.assertRaises(material.MaterialError): material.validate_profile(value)

    def test_08_synthetic_profile_cannot_masquerade_as_real(self):
        profile, _ = fixture_profile(); profile['fixture_only'] = False
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_09_missing_duplicate_and_unknown_roles_reject(self):
        profile, _ = fixture_profile(); variants = []
        changed = copy.deepcopy(profile); changed['materials'].pop(); variants.append(changed)
        changed = copy.deepcopy(profile); changed['materials'][-1] = copy.deepcopy(changed['materials'][0]); variants.append(changed)
        changed = copy.deepcopy(profile); changed['materials'][0]['role'] = 'caller_checkpoint'; variants.append(changed)
        for value in variants:
            with self.assertRaises(material.MaterialError): material.validate_profile(value)

    def test_10_unsorted_original_paths_reject(self):
        profile, _ = fixture_profile(); profile['materials'].reverse()
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_11_schema_closed_fields_and_fixture_type_reject(self):
        profile, _ = fixture_profile(); variants = []
        for key, value in (('schema', 'old_schema'), ('fixture_only', 1), ('extra', True)):
            changed = copy.deepcopy(profile); changed[key] = value; variants.append(changed)
        changed = copy.deepcopy(profile); changed['materials'][0]['extra'] = True; variants.append(changed)
        for value in variants:
            with self.assertRaises(material.MaterialError): material.validate_profile(value)

    def test_12_raw_byte_counts_reject_bool_float_negative(self):
        profile, _ = fixture_profile()
        for count in (True, 1.0, -1):
            changed = copy.deepcopy(profile); role(changed, 'checkpoint')['bytes'] = count
            with self.assertRaises(material.MaterialError): material.validate_profile(changed)

    def test_13_digest_rejects_uppercase_wrong_length_and_nonstring(self):
        profile, _ = fixture_profile()
        for digest in ('A' * 64, '0' * 63, None):
            changed = copy.deepcopy(profile); role(changed, 'checkpoint')['sha256'] = digest
            with self.assertRaises(material.MaterialError): material.validate_profile(changed)

    def test_14_paths_cannot_escape_alias_or_swap_original_role(self):
        profile, _ = fixture_profile()
        for path in ('../checkpoint.tar', '/checkpoint.tar', 'C:/checkpoint.tar', 'a\\b',
                     'a//b', 'models/transformer.py', 'a/./b', 'a\x00b'):
            changed = copy.deepcopy(profile); role(changed, 'checkpoint')['path'] = path
            with self.assertRaises(material.MaterialError): material.validate_profile(changed)

    def test_15_zero_byte_materials_other_than_known_initializer_reject(self):
        profile, _ = fixture_profile()
        for name in ('checkpoint', 'bank', 'card', 'source_models_init'):
            changed = copy.deepcopy(profile); row = role(changed, name)
            row['bytes'] = 0; row['sha256'] = material.EMPTY_SHA256
            with self.assertRaises(material.MaterialError): material.validate_profile(changed)

    def test_16_known_empty_initializer_requires_exact_empty_digest(self):
        profile, _ = fixture_profile(); role(profile, 'source_utils_init')['sha256'] = '0' * 64
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_17_checkpoint_header_accepts_2gib_and_rejects_next_byte_without_allocation(self):
        profile, _ = fixture_profile(); role(profile, 'checkpoint')['bytes'] = material.CHECKPOINT_MAX_BYTES
        self.assertEqual(material.validate_profile(profile), profile)
        role(profile, 'checkpoint')['bytes'] += 1
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_18_bank_header_rejects_independent_32mib_overflow(self):
        profile, _ = fixture_profile(); role(profile, 'bank')['bytes'] = material.BANK_MAX_BYTES + 1
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_19_small_source_and_metadata_each_have_one_mib_bound(self):
        profile, _ = fixture_profile()
        for name in ('card', 'config', 'legacy_protocol', 'source_models_transformer'):
            changed = copy.deepcopy(profile); role(changed, name)['bytes'] = material.SMALL_FILE_MAX_BYTES + 1
            with self.assertRaises(material.MaterialError): material.validate_profile(changed)

    def test_20_raw_header_exact_total_2gib_plus_32mib_is_not_export(self):
        profile, _ = fixture_profile(); role(profile, 'checkpoint')['bytes'] = material.CHECKPOINT_MAX_BYTES
        others = sum(row['bytes'] for row in profile['materials'] if row['role'] not in ('checkpoint', 'bank'))
        role(profile, 'bank')['bytes'] = material.NONCHECKPOINT_MAX_BYTES - others
        self.assertEqual(sum(row['bytes'] for row in profile['materials']), material.RAW_PASS_MAX_BYTES)
        self.assertEqual(material.validate_profile(profile), profile)
        self.assertEqual(material.OUTPUT_EXPORT_MAX_BYTES, 32 << 20)

    def test_21_noncheckpoint_aggregate_next_byte_rejects(self):
        profile, _ = fixture_profile()
        others = sum(row['bytes'] for row in profile['materials'] if row['role'] not in ('checkpoint', 'bank'))
        role(profile, 'bank')['bytes'] = material.NONCHECKPOINT_MAX_BYTES - others + 1
        self.assertLessEqual(role(profile, 'bank')['bytes'], material.BANK_MAX_BYTES)
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_22_wrong_actual_size_is_rejected_before_open(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            row = role(profile, 'checkpoint'); (root / row['path']).write_bytes(b'short')
            with mock.patch.object(Path, 'open', side_effect=AssertionError('Mismatch must reject before read')), \
                 self.assertRaises(material.MaterialError):
                material._stable_file(root, row)

    def test_23_actual_hash_mismatch_rejects_without_token(self):
        profile, payloads = fixture_profile(); role(profile, 'checkpoint')['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            with self.assertRaises(material.MaterialError):
                material.capture_material_files(root, profile, fixture_only=True)

    def test_24_same_bytes_new_inode_rejects_and_invalidates_original_token(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            target = root / role(profile, 'checkpoint')['path']; old = target.stat()
            replacement = target.with_name('private-replacement.tmp'); replacement.write_bytes(target.read_bytes())
            os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns)); os.replace(replacement, target)
            self.assertNotEqual(target.stat().st_ino, old.st_ino)
            with self.assertRaises(material.MaterialError): material.recheck_material_files(token, expected_profile=profile)
            with self.assertRaises(material.MaterialError): token.receipt()

    def test_25_changed_same_inode_cannot_restore_and_retry_failed_token(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            row = role(profile, 'checkpoint'); target = root / row['path']; original = target.read_bytes()
            target.write_bytes(b'X' * len(original))
            with self.assertRaises(material.MaterialError): material.recheck_material_files(token, expected_profile=profile)
            target.write_bytes(original)
            with self.assertRaises(material.MaterialError): material.recheck_material_files(token, expected_profile=profile)

    def test_26_timestamp_only_change_rejects_original_custody(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            target = root / role(profile, 'card')['path']; old = target.stat()
            os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns + 10000000))
            with self.assertRaises(material.MaterialError): material.recheck_material_files(token, expected_profile=profile)

    def test_27_opened_descriptor_must_join_original_path_inode(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            row = role(profile, 'checkpoint'); target = root / row['path']
            other = root / 'private-other-file.tmp'; other.write_bytes(payloads[row['path']])
            original_open = Path.open
            def swapped_open(path, *args, **kwargs):
                return original_open(other if path == target else path, *args, **kwargs)
            with mock.patch.object(Path, 'open', swapped_open), self.assertRaises(material.MaterialError):
                material._stable_file(root, row)

    def test_28_descriptor_metadata_change_during_stream_rejects(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            row = role(profile, 'checkpoint'); target = root / row['path']; old = target.stat()
            original_open = Path.open
            def changed_read(stream, count):
                value = stream.read(count)
                os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns + 10000000))
                return value
            def guarded_open(path, *args, **kwargs):
                stream = original_open(path, *args, **kwargs)
                return StreamProxy(stream, changed_read) if path == target else stream
            with mock.patch.object(Path, 'open', guarded_open), self.assertRaises(material.MaterialError):
                material._stable_file(root, row)

    def test_29_premature_stream_eof_rejects(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            row = role(profile, 'checkpoint'); target = root / row['path']; original_open = Path.open
            def guarded_open(path, *args, **kwargs):
                stream = original_open(path, *args, **kwargs)
                return StreamProxy(stream, lambda original, count: b'') if path == target else stream
            with mock.patch.object(Path, 'open', guarded_open), self.assertRaises(material.MaterialError):
                material._stable_file(root, row)

    def test_30_chunk_requests_are_bounded_and_no_checkpoint_archive_is_decoded(self):
        profile, payloads = fixture_profile(); row = role(profile, 'checkpoint')
        raw = b'not a checkpoint archive\x00' * 95000
        row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest(); payloads[row['path']] = raw
        self.assertGreater(len(raw), 2 * material.CHUNK_BYTES)
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            target = root / row['path']; original_open = Path.open; requested = []
            def bounded_read(stream, count):
                requested.append(count); self.assertLessEqual(count, material.CHUNK_BYTES); return stream.read(count)
            def guarded_open(path, *args, **kwargs):
                stream = original_open(path, *args, **kwargs)
                return StreamProxy(stream, bounded_read) if path == target else stream
            with mock.patch.object(Path, 'open', guarded_open):
                receipt = material.capture_material_files(root, profile, fixture_only=True).receipt()
            self.assertGreaterEqual(len(requested), 3)
            self.assertFalse(receipt['checkpoint_deserialized'])

    def test_31_symlink_and_ancestor_reparse_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); info = root.lstat()
            with mock.patch.object(Path, 'is_symlink', return_value=True), self.assertRaises(material.MaterialError):
                material._plain_info(root, directory=True)
            redirected = SimpleNamespace(st_file_attributes=0x400, st_mode=info.st_mode, st_ino=info.st_ino)
            with mock.patch.object(Path, 'lstat', return_value=redirected), \
                 mock.patch.object(Path, 'is_symlink', return_value=False), self.assertRaises(material.MaterialError):
                material._root_path(root)

    def test_32_material_directory_cannot_substitute_for_regular_file(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            target = root / role(profile, 'checkpoint')['path']; target.unlink(); target.mkdir()
            with self.assertRaises(material.MaterialError): material.capture_material_files(root, profile, fixture_only=True)

    def test_33_profile_and_receipt_are_deep_frozen_and_expected_profile_is_mandatory(self):
        profile, payloads = fixture_profile(); expected = copy.deepcopy(profile)
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            role(profile, 'checkpoint')['sha256'] = '0' * 64
            receipt = token.receipt(); receipt['original_files'][0]['identity']['inode'] = 0
            receipt['profile']['materials'][0]['sha256'] = '0' * 64
            self.assertEqual(token.receipt()['profile'], expected)
            self.assertGreater(token.receipt()['original_files'][0]['identity']['inode'], 0)
            self.assertEqual(material.recheck_material_files(token, expected_profile=expected)['profile'], expected)
            with self.assertRaises(material.MaterialError): material.recheck_material_files(token, expected_profile=profile)
            with self.assertRaises(material.MaterialError): token.receipt()

    def test_34_every_cli_path_is_describe_or_refusal_without_io(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('No CLI file opens')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('No CLI metadata')), \
             mock.patch.object(os, 'fstat', side_effect=AssertionError('No CLI handles')), \
             mock.patch('sys.stdout', new_callable=io.StringIO):
            self.assertFalse(material.describe()['raw_checkpoint_bytes_verified'])
            self.assertEqual(material.main([]), 0)
            self.assertEqual(material.main(['--describe']), 0)
            self.assertEqual(material.main(['--capture-real']), 2)
            self.assertEqual(material.main(['--execute', '--describe']), 2)

    def test_35_real_capability_gate_always_rejects_including_registered_cpu_token(self):
        profile, payloads = fixture_profile()
        with tempfile.TemporaryDirectory(prefix='e188-material-private-') as directory:
            root = Path(directory); populate(root, payloads)
            token = material.capture_material_files(root, profile, fixture_only=True)
            for value in (token, token.receipt(), True, lambda: True, object.__new__(material.MaterialCustody)):
                with self.subTest(value=type(value).__name__), self.assertRaises(material.MaterialError):
                    material.require_real_capability(value)


if __name__ == '__main__':
    unittest.main()
