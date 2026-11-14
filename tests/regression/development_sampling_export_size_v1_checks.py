"""Ten fresh CPU controls for the unconnected metadata-size candidate.

Temporary directories and synthetic stat rows grant no native/model authority.
No scientific array is read or decoded and no old control is run by this file.
The candidate intentionally reduces repeated directory observations only.
"""
import builtins
import io
import os
from pathlib import Path
import stat
import tempfile
import types
import unittest
from unittest import mock

from assets import development_sampling_export_size_v1 as size


def info(mode=stat.S_IFREG | 0o600, byte_count=7, attributes=0):
    return types.SimpleNamespace(st_mode=mode, st_size=byte_count,
                                 st_file_attributes=attributes)


class ExportSizeChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='export_size_cpu_fixture_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).absolute()
        self.file = self.root / 'one.raw'

    def file_metadata(self, first, second, final, operation=None):
        """Observe one synthetic file, with already-observed parent directories."""
        events = []
        def lstat(path):
            self.assertEqual(path, self.file)
            events.append('lstat')
            return first
        def nonfollowing(path, *, follow_symlinks):
            self.assertEqual(path, self.file)
            self.assertIs(follow_symlinks, False)
            events.append('second')
            return second
        def final_stat(path):
            self.assertEqual(path, self.file)
            events.append('final')
            if isinstance(final, BaseException):
                raise final
            return final
        with mock.patch.object(Path, 'lstat', lstat), \
                mock.patch.object(size.os, 'stat', nonfollowing), \
                mock.patch.object(Path, 'stat', final_stat), \
                mock.patch.object(Path, 'is_symlink', side_effect=AssertionError('Extra lstat forbidden')):
            result = (operation or size._file)(self.file, set(self.file.parents))
        return result, events

    def test_nested_enumeration_counts_all_file_bytes_including_pending(self):
        nested = self.root / 'nested'
        nested.mkdir()
        (self.root / 'zero').write_bytes(b'')
        (self.root / 'one.raw').write_bytes(b'abc')
        (nested / 'publication.pending').write_bytes(b'12345')
        deeper = nested / 'deeper'
        deeper.mkdir()
        (deeper / 'tail').write_bytes(b'12')
        self.assertEqual(size.export_bytes(self.root), 10)
        self.assertEqual(size.export_bytes(str(self.root)), 10)

    def test_file_observations_keep_fresh_three_step_order(self):
        result, events = self.file_metadata(info(byte_count=7), info(byte_count=11), info(byte_count=23))
        self.assertEqual(events, ['lstat', 'second', 'final'])
        self.assertEqual(result.st_size, 23)

    def test_fresh_second_observation_rejects_link_before_final_read(self):
        with self.assertRaisesRegex(size.ExportSizeError, 'Fresh second'):
            self.file_metadata(info(), info(stat.S_IFLNK | 0o777),
                               AssertionError('Final metadata must not be read'))

    def test_directory_links_and_reparse_points_are_rejected(self):
        directory = info(stat.S_IFDIR | 0o700)
        link = info(stat.S_IFLNK | 0o777)
        reparse = info(stat.S_IFDIR | 0o700, attributes=0x400)
        for first, second in ((link, directory), (directory, link),
                              (reparse, directory), (directory, reparse)):
            with self.subTest(first=first.st_mode, second=second.st_mode,
                              first_attributes=first.st_file_attributes,
                              second_attributes=second.st_file_attributes):
                with mock.patch.object(Path, 'lstat', return_value=first), \
                        mock.patch.object(size.os, 'stat', return_value=second), \
                        mock.patch.object(Path, 'stat', side_effect=AssertionError('Rejected before final stat')):
                    with self.assertRaises(size.ExportSizeError):
                        size._directory(self.root, set(self.root.parents))
        for rejected in (link, reparse):
            with self.subTest(ancestor_mode=rejected.st_mode,
                              ancestor_attributes=rejected.st_file_attributes):
                def ancestry_first(path):
                    return rejected if path == self.root.parent else directory
                with mock.patch.object(Path, 'lstat', ancestry_first), \
                        mock.patch.object(size.os, 'stat', return_value=directory), \
                        mock.patch.object(Path, 'stat', side_effect=AssertionError('Rejected ancestry precedes final stat')):
                    with self.assertRaises(size.ExportSizeError):
                        size._directory(self.root, set())

    def test_regular_file_kind_and_reparse_checks_reject_special_files(self):
        for first, second, final in (
                (info(attributes=0x400), info(), info()),
                (info(), info(attributes=0x400), info()),
                (info(), info(), info(stat.S_IFDIR | 0o700)),
                (info(), info(), info(stat.S_IFIFO | 0o600))):
            with self.subTest(first_attributes=first.st_file_attributes,
                              second_attributes=second.st_file_attributes, final_mode=final.st_mode):
                with self.assertRaises(size.ExportSizeError):
                    self.file_metadata(first, second, final)
        with mock.patch.object(Path, 'lstat', return_value=info()), \
                mock.patch.object(size.os, 'stat', return_value=info()), \
                mock.patch.object(Path, 'stat', return_value=info()):
            with self.assertRaisesRegex(size.ExportSizeError, 'directory'):
                size._directory(self.root, set(self.root.parents))

    def test_final_size_is_used_for_growing_and_shrinking_files(self):
        for final_bytes in (41, 3):
            with self.subTest(final_bytes=final_bytes):
                result, events = self.file_metadata(info(byte_count=27), info(byte_count=29),
                                                   info(byte_count=final_bytes))
                self.assertEqual(result.st_size, final_bytes)
                self.assertEqual(events, ['lstat', 'second', 'final'])

    def test_pending_disappearance_is_only_filename_exception(self):
        (self.root / 'retained').write_bytes(b'1234')
        original = size._file
        def current(path, seen):
            if path.name == 'native.pending.json':
                raise FileNotFoundError(str(path))
            return original(path, seen)
        with mock.patch.object(size.os, 'walk', return_value=[
                (str(self.root), [], ['native.pending.json', 'retained'])]) as walk, \
                mock.patch.object(size, '_file', current):
            self.assertEqual(size.export_bytes(self.root), 4)
            walk.assert_called_once_with(self.root, followlinks=False)

    def test_directory_and_nonpending_disappearance_are_fatal(self):
        with mock.patch.object(size.os, 'walk', return_value=[(str(self.root), ['gone.pending'], [])]):
            with self.assertRaises(FileNotFoundError):
                size.export_bytes(self.root)
        with mock.patch.object(size.os, 'walk', return_value=[(str(self.root), [], ['gone.raw'])]):
            with self.assertRaisesRegex(size.ExportSizeError, 'Only journal pending'):
                size.export_bytes(self.root)
        with self.assertRaises(FileNotFoundError):
            size.export_bytes(self.root / 'missing.pending')

    def test_directory_cache_is_one_call_only_and_never_deduplicates_files(self):
        self.file.write_bytes(b'abc')
        original_lstat, original_nonfollowing, original_final = Path.lstat, os.stat, Path.stat
        counts = dict(root=0, first=0, second=0, final=0)
        def first(path):
            if path == self.root:
                counts['root'] += 1
            if path == self.file:
                counts['first'] += 1
            return original_lstat(path)
        def second(path, *args, **kwargs):
            if Path(path) == self.file and kwargs.get('follow_symlinks') is False:
                counts['second'] += 1
            return original_nonfollowing(path, *args, **kwargs)
        def final(path, *args, **kwargs):
            if path == self.file and kwargs.get('follow_symlinks', True):
                counts['final'] += 1
            return original_final(path, *args, **kwargs)
        with mock.patch.object(Path, 'lstat', first), \
                mock.patch.object(size.os, 'stat', second), \
                mock.patch.object(Path, 'stat', final), \
                mock.patch.object(size.os, 'walk', side_effect=lambda *args, **kwargs: iter([
                    (str(self.root), [], ['one.raw', 'one.raw'])])):
            self.assertEqual(size.export_bytes(self.root), 6)
            self.assertEqual(size.export_bytes(self.root), 6)
        self.assertEqual(counts, dict(root=2, first=4, second=4, final=4))
        with mock.patch.object(Path, 'lstat', return_value=info(stat.S_IFDIR | 0o700, attributes=0x400)):
            with self.assertRaises(size.ExportSizeError):
                size.export_bytes(self.root)

    def test_explicit_directory_and_default_description_have_no_authority_or_io(self):
        source = Path(size.__file__).read_bytes()
        namespace = {'__name__': 'synthetic_export_size_default_import'}
        denied = AssertionError('Default import/description must not observe resources')
        with mock.patch.object(builtins, 'open', side_effect=denied), \
                mock.patch.object(io, 'open', side_effect=denied), \
                mock.patch.object(Path, 'lstat', side_effect=denied), \
                mock.patch.object(Path, 'stat', side_effect=denied), \
                mock.patch.object(os, 'stat', side_effect=denied), \
                mock.patch.object(os, 'walk', side_effect=denied):
            exec(compile(source, 'export_size_cpu_source', 'exec'), namespace)
            receipt = namespace['describe']()
            with self.assertRaises(TypeError):
                namespace['export_bytes']()
        self.assertIs(receipt['actual_authority'], False)
        self.assertIs(receipt['production_wired'], False)
        self.assertIs(receipt['persistent_cache'], False)
        self.assertIs(receipt['repeated_directory_observation_equivalent'], False)
        self.assertEqual((receipt['model_calls'], receipt['gpu_calls'], receipt['process_launches']), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
