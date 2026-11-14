"""Pure CLI and original close-identity rejection checks; no native launch."""
import contextlib
import io
from pathlib import Path
import unittest
from unittest import mock
from assets import probe_development_sampling_live_stop_v1 as probe


class ProbeChecks(unittest.TestCase):
    def test_describe_and_unknown_arguments_never_read_or_launch(self):
        with mock.patch.object(Path, 'read_bytes', side_effect=AssertionError('No IO')), \
             mock.patch.object(Path, 'exists', side_effect=AssertionError('No IO')), \
             mock.patch.object(probe, 'cpu_once', side_effect=AssertionError('No native')), \
             mock.patch.object(probe, 'cpu_role', side_effect=AssertionError('No process')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main([]), 0)
            self.assertEqual(probe.main(['--describe']), 0)
            for args in (['--cpu-once'], ['--cpu-once','foreign'], ['--cpu-once','wall','--describe'], ['--execute','rss']):
                self.assertEqual(probe.main(args), 2)

    def test_physical_close_without_same_original_birth_is_rejected(self):
        binding = dict(pid=1, popen_object_id=2, handle_object_id=3, handle_value=4, native_create_time_100ns=5)
        observation = dict(status='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED', physical_handle_closed=True,
            original_process=dict(binding, native_create_time_100ns=6),
            calls=[{} for _ in range(7)]+[dict(return_value=0,last_error=6)])
        with self.assertRaisesRegex(RuntimeError, 'native_create_time_100ns'):
            probe.join_close(observation, binding)

    def test_public_closed_flag_cannot_replace_physical_native_failure(self):
        observation = dict(status='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED', physical_handle_closed=False,
            python_handle_closed_after=True)
        with self.assertRaisesRegex(RuntimeError, 'Physical'):
            probe.join_close(observation, {})

    def test_wrong_final_native_error_cannot_pass_close(self):
        observation = dict(status='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED', physical_handle_closed=True,
            calls=[{} for _ in range(7)]+[dict(return_value=0,last_error=5)])
        with self.assertRaisesRegex(RuntimeError, 'INVALID_HANDLE'):
            probe.join_close(observation, {})

    def test_tighter_cpu_limits_never_claim_full_gpu_proofs(self):
        value = probe.describe()
        self.assertEqual(value['cases']['wall']['wall_seconds'], 2)
        self.assertEqual(value['cases']['rss']['host_rss_bytes'], 64 << 20)
        self.assertFalse(value['actual_gpu_proof_issued'])
        self.assertEqual(value['maximum_attempts_per_case'], 1)


if __name__ == '__main__': unittest.main()
