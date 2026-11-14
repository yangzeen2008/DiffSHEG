"""One corrected default-import harness, without repeating 52 passed controls."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_backend_v2 as full


class CorrectedDefaultImportCheck(unittest.TestCase):
    def test_default_import_and_cli_have_no_framework_or_file_work(self):
        path = ROOT/'assets/development_sampling_full_backend_v2.py'
        source = path.read_bytes()
        original = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'psutil', 'ctypes', 'subprocess', 'models', 'datasets', 'paramiko'):
                raise AssertionError('Forbidden default import')
            return original(name, *args, **kwargs)
        namespace = {'__name__': 'cpu_source_import', '__file__': str(path)}
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
             mock.patch.object(builtins, 'open', side_effect=AssertionError('No IO')), \
             contextlib.redirect_stdout(output):
            exec(compile(source, str(path), 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertFalse(json.loads(output.getvalue())['execution_ready'])
        self.assertFalse(json.loads(output.getvalue())['gpu_capability_issued'])


if __name__ == '__main__':
    unittest.main()
