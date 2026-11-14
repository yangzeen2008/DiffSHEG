"""Metadata/file custody controls; no complete job, GPU or native supervisor."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import stat
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import probe_development_sampling_full_cpu_v2 as probe


class ProbeChecks(unittest.TestCase):
    def test_windows_permission_projection_keeps_file_identity_and_type(self):
        values = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_ctime_ns=5)
        path_info = types.SimpleNamespace(**values, st_mode=stat.S_IFREG | 0o777)
        handle_info = types.SimpleNamespace(**values, st_mode=stat.S_IFREG | 0o666)
        self.assertEqual(probe.stable(path_info), probe.stable(handle_info))
        directory = types.SimpleNamespace(**values, st_mode=stat.S_IFDIR | 0o666)
        self.assertNotEqual(probe.stable(path_info), probe.stable(directory))

    def test_projection_keeps_inode_size_mtime_and_creation_time(self):
        values = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_ctime_ns=5, st_mode=stat.S_IFREG | 0o666)
        original = types.SimpleNamespace(**values)
        for name in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'):
            changed = dict(values)
            changed[name] += 1
            self.assertNotEqual(probe.stable(original), probe.stable(types.SimpleNamespace(**changed)))

    def test_current_interpreter_regular_file_binding_succeeds(self):
        row = probe.binding(Path(sys.executable))
        self.assertGreater(row['bytes'], 0)
        self.assertEqual(len(row['sha256']), 64)
        self.assertTrue(row['path'].startswith('.venv/'))

    def test_default_no_file_io_native_or_heavy_import(self):
        source = (ROOT / 'assets/probe_development_sampling_full_cpu_v2.py').read_bytes()
        original_import = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'torch', 'ctypes', 'psutil', 'subprocess', 'paramiko'):
                raise AssertionError('default import ' + name)
            return original_import(name, *args, **kwargs)
        namespace = {'__name__': 'probe_default_control', '__file__': str(ROOT / 'assets/probe_development_sampling_full_cpu_v2.py')}
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
                mock.patch.object(builtins, 'open', side_effect=AssertionError('default open')), \
                mock.patch.object(Path, 'lstat', side_effect=AssertionError('default lstat')), \
                mock.patch.object(Path, 'stat', side_effect=AssertionError('default stat')), \
                mock.patch.object(Path, 'resolve', side_effect=AssertionError('default resolve')), \
                contextlib.redirect_stdout(output):
            exec(compile(source, '<CPU probe>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
        self.assertEqual(json.loads(output.getvalue())['status'], 'DESCRIBE_ONLY_NO_IO')


if __name__ == '__main__':
    unittest.main()
