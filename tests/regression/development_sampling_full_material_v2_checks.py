"""E189 private CPU controls for guarded raw-material custody; no real arrays."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_material_v2 as material


def fixture_profile():
    profile = material.trusted_profile(); profile['fixture_only'] = True
    payloads = {}
    for row in profile['materials']:
        raw = b'' if row['role'] == 'source_utils_init' else b'e189 private:' + row['role'].encode('ascii')
        row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest()
        payloads[row['path']] = raw
    return profile, payloads


def role(profile, name):
    return next(row for row in profile['materials'] if row['role'] == name)


def populate(root, payloads):
    for relative, raw in payloads.items():
        path = root / relative; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(raw)


def no_stop():
    return None


class PrimaryStop(BaseException):
    pass


class Guard:
    def __init__(self, stop_at=None, error=None):
        self.calls = 0; self.stop_at = stop_at
        self.error = error if error is not None else PrimaryStop('original CPU STOP')
    def __call__(self):
        self.calls += 1
        if self.calls == self.stop_at:
            raise self.error


class StreamProxy:
    def __init__(self, stream, reader):
        self.stream = stream; self.reader = reader
    def __enter__(self):
        self.stream.__enter__(); return self
    def __exit__(self, *args):
        return self.stream.__exit__(*args)
    def fileno(self):
        return self.stream.fileno()
    def read(self, requested):
        return self.reader(self.stream, requested)


class FullMaterialChecks(unittest.TestCase):
    def private(self):
        directory = tempfile.TemporaryDirectory(prefix='e189-guarded-material-')
        self.addCleanup(directory.cleanup)
        root = Path(directory.name); profile, payloads = fixture_profile()
        populate(root, payloads)
        return root, profile, payloads

    def capture(self, root, profile, check=no_stop):
        return material.capture_material_files(root, profile, fixture_only=True, check=check)

    def invalid(self, token):
        with self.assertRaises(material.MaterialError): token.receipt()
        with self.assertRaises(material.MaterialError): material.custody_root(token)

    def test_01_fixed_real_profile_and_describe_are_pure(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('no byte I/O')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('no stat I/O')):
            profile = material.trusted_profile()
            self.assertEqual(material.validate_profile(profile), profile)
            self.assertEqual(len(profile['materials']), 16)
            self.assertEqual(role(profile, 'checkpoint')['bytes'], 1878148394)
            self.assertGreater(role(profile, 'checkpoint')['bytes'], material.OUTPUT_EXPORT_MAX_BYTES)
            self.assertIs(material.describe()['budget_observer_is_execution_authority'], False)

    def test_02_fixture_profile_cannot_remove_or_redirect_material_role(self):
        profile, _ = fixture_profile(); profile['materials'].pop()
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)
        profile, _ = fixture_profile(); role(profile, 'checkpoint')['path'] = 'arbitrary.tar'
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_03_real_profile_rejects_changed_identity(self):
        profile = material.trusted_profile(); role(profile, 'checkpoint')['sha256'] = '1' * 64
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_04_input_checkpoint_budget_is_separate_and_inclusive(self):
        profile, _ = fixture_profile(); role(profile, 'checkpoint')['bytes'] = 2 << 30
        self.assertEqual(material.validate_profile(profile), profile)
        role(profile, 'checkpoint')['bytes'] += 1
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_05_bank_and_small_aggregate_caps_reject_oversize(self):
        profile, _ = fixture_profile(); role(profile, 'bank')['bytes'] = 32 << 20
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)
        profile, _ = fixture_profile(); role(profile, 'card')['bytes'] = (1 << 20) + 1
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_06_exact_boolean_integer_and_empty_source_contracts(self):
        profile, _ = fixture_profile(); profile['fixture_only'] = 1
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)
        profile, _ = fixture_profile(); role(profile, 'checkpoint')['bytes'] = True
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)
        profile, _ = fixture_profile(); role(profile, 'source_utils_init')['sha256'] = '2' * 64
        with self.assertRaises(material.MaterialError): material.validate_profile(profile)

    def test_07_capture_attests_bytes_and_guards_but_no_execution(self):
        root, profile, payloads = self.private(); guard = Guard()
        token = self.capture(root, profile, guard); receipt = token.receipt()
        self.assertEqual(material.custody_root(token), root)
        self.assertEqual(receipt['raw_bytes_read_this_pass'], sum(map(len, payloads.values())))
        self.assertGreater(guard.calls, 32)
        self.assertIs(receipt['explicit_cpu_budget_observation'], True)
        for field in ('arrays_decoded', 'checkpoint_deserialized', 'model_imported',
                      'encoder_current_verified', 'physical_bank_array_audit_verified',
                      'actual_authority', 'gpu_capability_issued', 'execution_ready',
                      'training_authorized', 'native_clock_observed'):
            self.assertIs(receipt[field], False)

    def test_08_complete_recheck_preserves_originals_and_counts_second_pass(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        before = token.receipt()
        after = material.recheck_material_files(token, expected_profile=profile, check=no_stop)
        self.assertEqual(before['original_files'], after['original_files'])
        self.assertEqual(after['raw_read_passes'], 2)
        self.assertEqual(after['cumulative_raw_bytes_read'], 2 * before['raw_bytes_read_this_pass'])

    def test_09_narrow_bank_verify_reads_only_original_bank(self):
        root, profile, _ = self.private(); token = self.capture(root, profile); reads = []
        original_open = Path.open
        def observed(path, *args, **kwargs):
            if args and args[0] == 'rb': reads.append(path)
            return original_open(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', observed):
            result = material.verify_file(token, 'bank', root=root, check=no_stop)
        self.assertEqual(reads, [root / role(profile, 'bank')['path']])
        self.assertEqual(result['binding'], role(profile, 'bank'))
        self.assertEqual(token.receipt()['raw_read_passes'], 1)
        self.assertEqual(token.receipt()['raw_narrow_verification_count'], 1)
        self.assertEqual(token.receipt()['narrow_raw_bytes_read'], role(profile, 'bank')['bytes'])

    def test_10_narrow_empty_source_still_observes_guard_boundaries(self):
        root, profile, _ = self.private(); token = self.capture(root, profile); guard = Guard()
        result = material.verify_file(token, 'source_utils_init', root=root, check=guard)
        self.assertEqual(result['binding']['bytes'], 0)
        self.assertGreater(guard.calls, 64)

    def test_11_receipt_is_deepcopy_and_pure_registry_access(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        with mock.patch.object(Path, 'open', side_effect=AssertionError('no byte I/O')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('no stat I/O')):
            receipt = token.receipt(); receipt['profile']['materials'].clear()
            receipt['original_files'].clear()
            self.assertEqual(len(token.receipt()['original_files']), 16)
            self.assertEqual(material.custody_root(token), root)

    def test_12_constructor_forgery_and_json_bool_callbacks_reject_before_guard(self):
        with self.assertRaises(material.MaterialError): material.MaterialCustody()
        values = [object.__new__(material.MaterialCustody), True, {}, no_stop]
        for value in values:
            guard = Guard()
            with self.assertRaises(material.MaterialError):
                material.verify_file(value, 'bank', root=ROOT, check=guard)
            self.assertEqual(guard.calls, 0)

    def test_13_duplicate_loaded_module_registry_refuses_canonical_token(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        duplicate = ModuleType('_e189_private_material_registry')
        duplicate.__file__ = material.__file__
        raw = Path(material.__file__).read_bytes()
        exec(compile(raw, material.__file__, 'exec'), duplicate.__dict__)
        with self.assertRaises(duplicate.MaterialError): duplicate.custody_root(token)
        self.assertEqual(material.custody_root(token), root)

    def test_14_capture_stop_precedes_any_filesystem_read_and_preserves_exception(self):
        stop = PrimaryStop('entry STOP'); guard = Guard(1, stop)
        with mock.patch.object(Path, 'lstat', side_effect=AssertionError('no stat')):
            with self.assertRaises(PrimaryStop) as caught:
                material.capture_material_files(ROOT, material.trusted_profile(), fixture_only=False, check=guard)
        self.assertIs(caught.exception, stop)

    def test_15_recheck_stop_invalidates_original_token_without_retry(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        stop = PrimaryStop('recheck STOP')
        with self.assertRaises(PrimaryStop) as caught:
            material.recheck_material_files(token, expected_profile=profile, check=Guard(1, stop))
        self.assertIs(caught.exception, stop); self.invalid(token)
        with self.assertRaises(material.MaterialError):
            material.recheck_material_files(token, expected_profile=profile, check=no_stop)

    def test_16_narrow_guard_stop_and_missing_observer_invalidate(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        stop = RuntimeError('original observer failure')
        with self.assertRaises(RuntimeError) as caught:
            material.verify_file(token, 'card', root=root, check=Guard(1, stop))
        self.assertIs(caught.exception, stop); self.invalid(token)
        token = self.capture(root, profile)
        with self.assertRaises(material.MaterialError):
            material.verify_file(token, 'card', root=root, check=None)
        self.invalid(token)

    def test_17_wrong_root_or_role_invalidates_without_byte_read(self):
        root, profile, _ = self.private()
        for bad_role, bad_root in [('unknown', root), ('bank', root.parent)]:
            token = self.capture(root, profile)
            with mock.patch.object(Path, 'open', side_effect=AssertionError('no byte read')):
                with self.assertRaises(material.MaterialError):
                    material.verify_file(token, bad_role, root=bad_root, check=no_stop)
            self.invalid(token)

    def test_18_changed_expected_profile_invalidates_original_token(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        changed = copy.deepcopy(profile); role(changed, 'card')['sha256'] = '0' * 64
        with self.assertRaises(material.MaterialError):
            material.recheck_material_files(token, expected_profile=changed, check=no_stop)
        self.invalid(token)

    def test_19_same_byte_inode_replacement_rejected(self):
        root, profile, payloads = self.private(); token = self.capture(root, profile)
        row = role(profile, 'bank'); path = root / row['path']; old = path.stat()
        replacement = path.with_suffix('.replacement')
        replacement.write_bytes(payloads[row['path']]); os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        os.replace(replacement, path)
        with self.assertRaises(material.MaterialError):
            material.verify_file(token, 'bank', root=root, check=no_stop)
        self.invalid(token)

    def test_20_fstat_rejects_swap_between_path_stat_and_open(self):
        root, profile, payloads = self.private(); target = root / role(profile, 'bank')['path']
        original_open = Path.open; replaced = []
        def switched(path, *args, **kwargs):
            if path == target and args == ('rb',) and not replaced:
                replacement = target.with_suffix('.replacement'); old = target.stat()
                replacement.write_bytes(payloads[role(profile, 'bank')['path']])
                os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns)); os.replace(replacement, target)
                replaced.append(True)
            return original_open(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', switched):
            with self.assertRaises(material.MaterialError): self.capture(root, profile)
        self.assertEqual(replaced, [True])

    def test_21_mid_read_byte_mutation_rejected(self):
        root, profile, _ = self.private(); target = root / role(profile, 'checkpoint')['path']
        original_open = Path.open; mutated = []
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == target and args == ('rb',):
                def read(inner, requested):
                    value = inner.read(requested)
                    with original_open(target, 'r+b') as writer: writer.write(b'!')
                    mutated.append(True); return value
                return StreamProxy(stream, read)
            return stream
        with mock.patch.object(Path, 'open', opened):
            with self.assertRaises(material.MaterialError): self.capture(root, profile)
        self.assertEqual(mutated, [True])

    def test_22_every_raw_chunk_is_bounded_and_bracketed_by_observer(self):
        root, profile, payloads = self.private(); row = role(profile, 'checkpoint')
        raw = b'z' * ((2 << 20) + 17); row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest()
        target = root / row['path']; target.write_bytes(raw)
        original_open = Path.open; guard = Guard(); observations = []
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == target and args == ('rb',):
                def read(inner, requested):
                    observations.append((requested, guard.calls)); return inner.read(requested)
                return StreamProxy(stream, read)
            return stream
        with mock.patch.object(Path, 'open', opened): token = self.capture(root, profile, guard)
        self.assertEqual([row[0] for row in observations], [1 << 20, 1 << 20, 17])
        self.assertTrue(all(right[1] - left[1] == 2 for left, right in zip(observations, observations[1:])))
        self.assertGreater(guard.calls, observations[-1][1])
        self.assertEqual(token.receipt()['profile'], profile)

    def test_23_guard_stop_after_first_chunk_prevents_second_read(self):
        root, profile, _ = self.private(); row = role(profile, 'checkpoint')
        raw = b'q' * ((1 << 20) + 7); row['bytes'] = len(raw); row['sha256'] = hashlib.sha256(raw).hexdigest()
        target = root / row['path']; target.write_bytes(raw)
        original_open = Path.open; reads = []; stop = PrimaryStop('first chunk STOP')
        def observer():
            if reads: raise stop
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == target and args == ('rb',):
                def read(inner, requested):
                    reads.append(requested); return inner.read(requested)
                return StreamProxy(stream, read)
            return stream
        with mock.patch.object(Path, 'open', opened):
            with self.assertRaises(PrimaryStop) as caught: self.capture(root, profile, observer)
        self.assertIs(caught.exception, stop); self.assertEqual(reads, [1 << 20])

    def test_24_short_stream_and_oversized_return_are_rejected(self):
        root, profile, _ = self.private(); target = root / role(profile, 'checkpoint')['path']
        original_open = Path.open
        for answer in (b'', b'x' * 1024):
            def opened(path, *args, **kwargs):
                stream = original_open(path, *args, **kwargs)
                return StreamProxy(stream, lambda inner, requested: answer) if path == target and args == ('rb',) else stream
            with mock.patch.object(Path, 'open', opened):
                with self.assertRaises(material.MaterialError): self.capture(root, profile)

    def test_25_earlier_file_mutation_during_later_file_read_is_rejected(self):
        root, profile, _ = self.private(); first = root / profile['materials'][0]['path']
        later = root / profile['materials'][-1]['path']; original_open = Path.open; mutations = []
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == later and args == ('rb',):
                def read(inner, requested):
                    value = inner.read(requested)
                    with original_open(first, 'r+b') as writer: writer.write(b'!')
                    mutations.append(True); return value
                return StreamProxy(stream, read)
            return stream
        with mock.patch.object(Path, 'open', opened):
            with self.assertRaises(material.MaterialError): self.capture(root, profile)
        self.assertEqual(mutations, [True])

    def test_26_reparse_ancestor_is_rejected_before_open(self):
        root, profile, _ = self.private(); ancestor = root / 'bvh_output'
        original_lstat = Path.lstat
        def observed(path):
            result = original_lstat(path)
            if path == ancestor:
                return SimpleNamespace(st_mode=result.st_mode, st_ino=result.st_ino, st_file_attributes=0x400)
            return result
        with mock.patch.object(Path, 'lstat', observed), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('no open before reparse rejection')):
            with self.assertRaises(material.MaterialError): self.capture(root, profile)

    def test_27_narrow_verify_detects_other_material_inode_change(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        path = root / role(profile, 'source_models_init')['path']; old = path.stat()
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1000000))
        with self.assertRaises(material.MaterialError):
            material.verify_file(token, 'bank', root=root, check=no_stop)
        self.invalid(token)

    def test_28_all_actual_capability_claims_refuse_even_live_registered_token(self):
        root, profile, _ = self.private(); token = self.capture(root, profile)
        for value in (token, token.receipt(), object.__new__(material.MaterialCustody), True, no_stop):
            with mock.patch.object(Path, 'open', side_effect=AssertionError('no read on refused real gate')):
                with self.assertRaises(material.MaterialError): material.require_real_capability(value)

    def test_29_cli_describe_and_unknown_args_do_not_read(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('no byte I/O')), \
             mock.patch.object(Path, 'lstat', side_effect=AssertionError('no stat I/O')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(material.main(['--describe']), 0)
            self.assertEqual(material.main(['--actual']), 2)

    def test_30_guard_failure_during_final_closure_prevents_token_issue(self):
        root, profile, _ = self.private(); observed = []; original_final = material._final_identities
        stop = PrimaryStop('final closure STOP')
        def final(original_root, files, check):
            observed.append(True); raise stop
        with mock.patch.object(material, '_final_identities', final):
            with self.assertRaises(PrimaryStop) as caught: self.capture(root, profile)
        self.assertIs(caught.exception, stop); self.assertEqual(observed, [True])

    def test_31_checkpoint_and_other_full_only_roles_refuse_narrow_before_file_io(self):
        root, profile, _ = self.private()
        self.assertEqual(len(material.NARROW_ROLES), 11)
        for role_name in ('checkpoint', 'config', 'legacy_protocol', 'e176_protocol', 'e176_final'):
            token = self.capture(root, profile)
            with mock.patch.object(material, '_stable_file', side_effect=AssertionError('no narrow full-file read')), \
                 mock.patch.object(Path, 'lstat', side_effect=AssertionError('no role-refusal filesystem metadata')):
                with self.assertRaises(material.MaterialError):
                    material.verify_file(token, role_name, root=root, check=no_stop)
            self.invalid(token)


if __name__ == '__main__':
    unittest.main(verbosity=2)
