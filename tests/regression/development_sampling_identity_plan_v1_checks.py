"""Eight new CPU controls for immutable lexical identity declarations.

Only temporary synthetic files and metadata mocks are used. No original raw
custody, native entry, model, GPU, or old regression control is executed.
Compilation and every pass remain metadata observations without authority.
"""
import builtins
import copy
import hashlib
import io
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from assets import development_sampling_identity_pass_v1 as original
from assets import development_sampling_identity_plan_v1 as implementation


class IdentityPlanChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='identity_plan_cpu_fixture_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).absolute()
        self.source_names = ['src/a.py', 'src/nested/b.py', 'utils/__init__.py']
        self.runtime_names = sorted(list(original.RUNTIME_RELATIVE_FILES) + [
            str(self.root / 'base/bin/python.exe'), str(self.root / 'base/bin/python39.dll')])
        self.sources, self.runtime, self.payloads = [], [], {}
        for kind, names in (('source', self.source_names), ('runtime', self.runtime_names)):
            for name in names:
                path = Path(name) if Path(name).is_absolute() else self.root / name
                raw = b'' if name == 'utils/__init__.py' else b'E203 synthetic metadata fixture\n'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                self.payloads[path] = raw
                info = path.lstat()
                binding = dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                identity = dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                                mtime_ns=info.st_mtime_ns)
                if kind == 'source':
                    identity['ctime_ns'] = info.st_ctime_ns
                    self.sources.append(dict(binding=binding, identity=identity))
                else:
                    self.runtime.append(dict(binding=binding, path=name, **identity))

    def compile(self):
        return implementation.compile_plan(self.sources, self.runtime, root=self.root)

    def altered(self, info, **changes):
        values = {name: getattr(info, name) for name in (
            'st_mode', 'st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}
        values['st_file_attributes'] = getattr(info, 'st_file_attributes', 0)
        values.update(changes)
        return SimpleNamespace(**values)

    def test_compile_freezes_declarations_without_observing_files(self):
        inputs = copy.deepcopy((self.sources, self.runtime))
        denied = AssertionError('Pure compiler must not inspect a file')
        with mock.patch.object(Path, 'lstat', side_effect=denied), \
                mock.patch.object(Path, 'stat', side_effect=denied), \
                mock.patch.object(Path, 'open', side_effect=denied):
            plan = self.compile()
            receipt = plan.receipt()
        self.assertEqual((self.sources, self.runtime), inputs)
        saved = copy.deepcopy(receipt)
        self.sources[0]['binding']['path'] = 'changed.py'
        self.sources[0]['binding']['sha256'] = '0' * 64
        self.sources[0]['identity']['inode'] += 10
        self.runtime.clear()
        receipt['declarations'][0]['identity'].clear()
        receipt['declarations'].clear()
        self.assertEqual(plan.receipt(), saved)
        self.assertEqual(saved['root'], str(self.root))
        self.assertIs(saved['observed_metadata_stored'], False)
        self.assertIs(saved['actual_authority'], False)
        self.assertIs(saved['raw_sha256_verified'], False)
        with self.assertRaises(AttributeError):
            plan.cached_stat = object()
        checked = implementation.check_plan(plan)
        self.assertEqual((checked['source_files'], checked['runtime_files']), (3, 8))

    def test_original_schema_caps_paths_and_fixed_runtime_validation_precede_io(self):
        variants = []
        bad = copy.deepcopy(self.sources)
        bad[-1]['identity']['ctime_ns'] = True
        variants.append((bad, self.runtime, self.root))
        bad = copy.deepcopy(self.sources)
        bad[0]['binding']['path'] = '../escape.py'
        variants.append((bad, self.runtime, self.root))
        bad = copy.deepcopy(self.sources)
        bad[0]['binding']['bytes'] = original.SOURCE_FILE_CAP + 1
        bad[0]['identity']['size'] = bad[0]['binding']['bytes']
        variants.append((bad, self.runtime, self.root))
        large = []
        for index in range(17):
            row = copy.deepcopy(self.sources[0])
            row['binding'].update(path='large/file%02d.py' % index, bytes=original.SOURCE_FILE_CAP)
            row['identity']['size'] = original.SOURCE_FILE_CAP
            large.append(row)
        variants.append((large, self.runtime, self.root))
        variants.append((self.sources, self.runtime[:-1], self.root))
        bad = copy.deepcopy(self.runtime)
        relative = next(row for row in bad if row['path'] == '.venv/pyvenv.cfg')
        relative['path'] = relative['binding']['path'] = '.venv/unknown.cfg'
        bad.sort(key=lambda row: row['path'])
        variants.append((self.sources, bad, self.root))
        bad = copy.deepcopy(self.runtime)
        image = next(row for row in bad if Path(row['path']).is_absolute())
        image['binding']['bytes'] = image['size'] = original.RUNTIME_IMAGE_CAP + 1
        variants.append((self.sources, bad, self.root))
        bad = copy.deepcopy(self.runtime)
        bad[-1]['extra'] = 'not a closed runtime field'
        variants.append((self.sources, bad, self.root))
        callbacks = []
        class CallbackRoot:
            def __fspath__(self):
                callbacks.append(True)
                raise AssertionError('PathLike callback forbidden')
        variants.append((self.sources, self.runtime, CallbackRoot()))
        with mock.patch.object(Path, 'lstat', side_effect=AssertionError('Validate before filesystem')) as denied:
            for sources, runtime, root in variants:
                with self.subTest(source_count=len(sources), runtime_count=len(runtime), root_type=type(root).__name__):
                    with self.assertRaises(original.IdentityPassError):
                        implementation.compile_plan(sources, runtime, root=root)
            denied.assert_not_called()
        self.assertEqual(callbacks, [])
        with mock.patch.object(original, '_validated_plan', wraps=original._validated_plan) as validation:
            self.compile()
            validation.assert_called_once_with(self.sources, self.runtime, self.root)

    def test_compiled_pass_keeps_original_first_use_order_and_two_file_observations(self):
        plan = self.compile()
        before = copy.deepcopy((self.sources, self.runtime))
        files = [self.root / row['binding']['path'] for row in self.sources] + [
            Path(row['path']) if Path(row['path']).is_absolute() else self.root / row['path']
            for row in self.runtime]
        seen, expected = set(), []
        for path in files:
            for parent in reversed(path.parents):
                if parent not in seen:
                    expected.append(parent)
                    seen.add(parent)
            expected.extend((path, path))
        saved_lstat = Path.lstat
        calls = []
        def observed(path):
            calls.append(path)
            return saved_lstat(path)
        with mock.patch.object(Path, 'lstat', observed):
            first = implementation.check_plan(plan)
            first_calls = list(calls)
            calls.clear()
            second = implementation.check_plan(plan)
        self.assertEqual(first_calls, expected)
        self.assertEqual(calls, expected)
        self.assertEqual(first, second)
        self.assertEqual((self.sources, self.runtime), before)
        self.assertEqual(first['file_lstat_calls'], 22)
        self.assertEqual(first['directory_lstat_calls'], len(seen))
        self.assertEqual(first['total_lstat_calls'], len(expected))
        self.assertEqual(first['declared_source_bytes'], sum(row['binding']['bytes'] for row in self.sources))
        self.assertEqual(first['source_identity_fields'], list(original.SOURCE_FIELDS))
        self.assertEqual(first['runtime_identity_fields'], list(original.RUNTIME_FIELDS))
        self.assertEqual(first['directory_cache_scope'], 'CURRENT_PASS_ONLY')

    def test_forged_or_subclass_plan_is_rejected_before_any_observation(self):
        class Subclass(implementation.IdentityPlan):
            pass
        with mock.patch.object(Path, 'lstat', side_effect=AssertionError('No observation for fake plan')), \
                mock.patch.object(original, '_validated_plan', side_effect=AssertionError('No compilation from fake plan')):
            with self.assertRaises(original.IdentityPassError):
                implementation.IdentityPlan()
            with self.assertRaises(original.IdentityPassError):
                Subclass()
            for forged in ({}, True, object(), object.__new__(implementation.IdentityPlan), object.__new__(Subclass)):
                with self.subTest(type=type(forged).__name__):
                    with self.assertRaises(original.IdentityPassError):
                        implementation.check_plan(forged)
            with self.assertRaises(original.IdentityPassError):
                object.__new__(implementation.IdentityPlan).receipt()

    def test_later_pass_detects_same_byte_inode_replacement_without_recompilation(self):
        plan = self.compile()
        implementation.check_plan(plan)
        path = self.root / self.source_names[0]
        before = path.lstat()
        replacement = path.with_name('replacement.py')
        replacement.write_bytes(self.payloads[path])
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertNotEqual(replacement.lstat().st_ino, before.st_ino)
        os.replace(replacement, path)
        with mock.patch.object(original, '_validated_plan', side_effect=AssertionError('No pass recompile')):
            with self.assertRaisesRegex(original.IdentityPassError, 'source identity before'):
                implementation.check_plan(plan)
        self.assertIs(plan.receipt()['observed_metadata_stored'], False)

    def test_each_pass_reobserves_directories_and_rejects_links_reparse_or_kind(self):
        plan = self.compile()
        implementation.check_plan(plan)
        saved_lstat = Path.lstat
        directory = self.root / 'src'
        file = self.root / self.source_names[0]
        for target, changes in (
                (directory, dict(st_mode=stat.S_IFLNK | 0o777)),
                (directory, dict(st_file_attributes=0x400)),
                (directory, dict(st_mode=stat.S_IFREG | 0o600)),
                (file, dict(st_mode=stat.S_IFLNK | 0o777)),
                (file, dict(st_file_attributes=0x400)),
                (file, dict(st_mode=stat.S_IFDIR | 0o700))):
            with self.subTest(target=str(target), changes=changes):
                def altered(path):
                    info = saved_lstat(path)
                    return self.altered(info, **changes) if path == target else info
                with mock.patch.object(Path, 'lstat', altered):
                    with self.assertRaises(original.IdentityPassError):
                        implementation.check_plan(plan)

    def test_source_five_runtime_four_fields_keep_independent_final_checks(self):
        plan = self.compile()
        source = self.root / self.source_names[0]
        runtime = self.root / '.venv/pyvenv.cfg'
        saved_lstat = Path.lstat
        for position in (1, 2):
            count = [0]
            def source_ctime(path):
                info = saved_lstat(path)
                if path == source:
                    count[0] += 1
                    if count[0] == position:
                        return self.altered(info, st_ctime_ns=info.st_ctime_ns + 1)
                return info
            with self.subTest(source_observation=position), mock.patch.object(Path, 'lstat', source_ctime):
                with self.assertRaises(original.IdentityPassError):
                    implementation.check_plan(plan)
            self.assertEqual(count[0], position)
        def runtime_ctime(path):
            info = saved_lstat(path)
            return self.altered(info, st_ctime_ns=info.st_ctime_ns + 1) if path == runtime else info
        with mock.patch.object(Path, 'lstat', runtime_ctime):
            receipt = implementation.check_plan(plan)
        self.assertEqual(receipt['runtime_identity_fields'], ['device', 'inode', 'size', 'mtime_ns'])
        count = [0]
        def runtime_final_mtime(path):
            info = saved_lstat(path)
            if path == runtime:
                count[0] += 1
                if count[0] == 2:
                    return self.altered(info, st_mtime_ns=info.st_mtime_ns + 1)
            return info
        with mock.patch.object(Path, 'lstat', runtime_final_mtime):
            with self.assertRaisesRegex(original.IdentityPassError, 'runtime final identity'):
                implementation.check_plan(plan)
        self.assertEqual(count[0], 2)

    def test_pass_does_not_revalidate_rebuild_paths_or_read_raw_hashes(self):
        plan = self.compile()
        denied = AssertionError('Only fresh lstat observations are permitted in a compiled pass')
        with mock.patch.object(original, '_validated_plan', side_effect=denied), \
                mock.patch.object(Path, '__new__', side_effect=denied), \
                mock.patch.object(Path, 'parents', new_callable=mock.PropertyMock, side_effect=denied), \
                mock.patch.object(Path, 'open', side_effect=denied), \
                mock.patch.object(builtins, 'open', side_effect=denied), \
                mock.patch.object(io, 'open', side_effect=denied), \
                mock.patch.object(hashlib, 'sha256', side_effect=denied):
            first = implementation.check_plan(plan)
            second = implementation.check_plan(plan)
            description = implementation.describe()
            declarations = plan.receipt()
        self.assertEqual(first, second)
        self.assertIs(first['raw_sha256_verified'], False)
        self.assertIs(first['actual_authority'], False)
        self.assertIs(first['execution_ready'], False)
        self.assertIs(description['raw_hashes_are_declarations_only'], True)
        self.assertIs(description['observed_metadata_stored'], False)
        self.assertIs(description['private_registry_is_sandbox'], False)
        self.assertEqual(description['file_lstat_calls_per_file'], 2)
        self.assertEqual(declarations['status'], 'COMPILED_DECLARATIONS_ONLY')


if __name__ == '__main__':
    unittest.main()
