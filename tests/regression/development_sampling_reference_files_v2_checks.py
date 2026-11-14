"""Fresh test-only correction over the unconsumed frozen 39-case v1 suite.

The loader compares frozen source bytes and compiles those bytes explicitly.
Only the derived TestCase is exported for unittest discovery, so inherited
controls and the complete synthetic roundtrip each execute exactly once.
"""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
V1_PATH = ROOT / 'tests/regression/development_sampling_reference_files_v1_checks.py'
V1_SHA256 = 'e0a4ec49c20e7e08022f663c48b7a611ba045284c3b7014e44b83f20c5958f62'
_raw_v1 = V1_PATH.read_bytes()
if hashlib.sha256(_raw_v1).hexdigest() != V1_SHA256:
    raise RuntimeError('The original frozen reference v1 controls changed')
_spec = importlib.util.spec_from_file_location('_e188_frozen_reference_files_v1_checks', V1_PATH)
_v1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _v1
exec(compile(_raw_v1, str(V1_PATH), 'exec'), _v1.__dict__)
del _raw_v1

E188_PRIVATE_FIXTURE_ARCHIVE = None
E188_ROUNDTRIP_EVIDENCE = None
EXPECTED_RUNTIME_CONTROL_COUNT = 39


class ReferenceFilesV2Checks(_v1.ReferenceFilesChecks):
    def test_39_owner_deadline_renewal_rejects_before_original_file_read(self):
        with tempfile.TemporaryDirectory(prefix='e188-v2-renewal-') as temp:
            token, journal = self.token(temp)
            guard = journal.monitor.guard
            values = list(guard._descriptor)
            index = tuple(guard.descriptor).index('owner_deadline_tick')
            values[index] += 1000000
            guard._descriptor = tuple(values)
            # qpc.clock_module compiles a separate hash-bound namespace for this
            # original Monitor. Use that namespace's exact exception class.
            original_error = guard.check.__func__.__globals__['OwnedClockError']
            self.assertEqual(original_error.__name__, 'OwnedClockError')
            with mock.patch.object(_v1.files, '_read_original', side_effect=AssertionError('Renewed owner file IO')) as reads:
                with self.assertRaisesRegex(original_error, 'Immutable original integer deadline required'):
                    _v1.files.load_fixture_reference(token)
                reads.assert_not_called()

    def test_38_once_full_reference_file_reload_timing_and_bad_last_window_gate(self):
        global E188_ROUNDTRIP_EVIDENCE
        _v1.E188_PRIVATE_FIXTURE_ARCHIVE = E188_PRIVATE_FIXTURE_ARCHIVE
        _v1.E188_ROUNDTRIP_EVIDENCE = None
        super().test_38_once_full_reference_file_reload_timing_and_bad_last_window_gate()
        E188_ROUNDTRIP_EVIDENCE = copy.deepcopy(_v1.E188_ROUNDTRIP_EVIDENCE)


if __name__ == '__main__':
    unittest.main(verbosity=2)
