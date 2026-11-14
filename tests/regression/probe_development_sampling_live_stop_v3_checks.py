"""Pure CLI and original close-identity rejection checks; no native launch."""
import contextlib
import io
from pathlib import Path
import unittest
from unittest import mock
from assets import probe_development_sampling_live_stop_v3 as probe


class ProbeChecks(unittest.TestCase):
    def test_failed_identity_join_preserves_original_physical_observation(self):
        original = dict(pid=1, popen_object_id=2, handle_object_id=3, handle_value=4, native_create_time_100ns=5)
        observation = dict(status='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED', physical_handle_closed=True,
            original_process=dict(original, native_create_time_100ns=6),
            calls=[{} for _ in range(7)]+[dict(return_value=0,last_error=6)])
        process = mock.Mock(returncode=None)
        errors = []
        physical = mock.Mock(return_value=observation)
        with self.assertRaisesRegex(RuntimeError, 'native_create_time_100ns') as caught:
            probe.close_original_process(process, original=original,
                registered_binding=lambda: dict(original), physical_close=physical,
                remember=lambda stage, error: errors.append((stage, error)))
        physical.assert_called_once_with(process)
        self.assertIs(caught.exception.popen_close_observation, observation)
        self.assertEqual(errors, [])

    def test_failed_original_registration_does_not_skip_physical_close(self):
        original_error = RuntimeError('registration failed')
        physical = mock.Mock(return_value={'observed': 'physical close'})
        errors = []
        process = object()
        joined, observation = probe.close_original_process(process, original=None,
            registered_binding=mock.Mock(side_effect=original_error), physical_close=physical,
            remember=lambda stage, error: errors.append((stage, error)))
        physical.assert_called_once_with(process)
        self.assertIsNone(joined)
        self.assertEqual(observation, {'observed': 'physical close'})
        self.assertIs(errors[0][1], original_error)

    def run_stop(self, process, attached):
        errors = []
        used = probe.stop_original_process(process, attached=attached,
            owner_check=lambda: dict(tick=10), deadline_tick=910, frequency_hz=1,
            remember=lambda stage, error: errors.append((stage, error)))
        return used, errors

    def test_unassigned_suspended_original_is_killed_and_waited(self):
        process = mock.Mock()
        process.poll.return_value = None
        used, errors = self.run_stop(process, False)
        self.assertTrue(used)
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=2)
        self.assertEqual(errors, [])

    def test_assigned_successful_job_stop_preserves_exit_without_direct_kill(self):
        process = mock.Mock()
        used, errors = self.run_stop(process, True)
        self.assertFalse(used)
        process.kill.assert_not_called()
        process.wait.assert_called_once_with(timeout=2)
        self.assertEqual(errors, [])

    def test_failed_original_wait_attempts_kill_and_keeps_first_error(self):
        original = RuntimeError('original wait failed')
        secondary = RuntimeError('fallback wait failed')
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.side_effect = [original, secondary]
        used, errors = self.run_stop(process, True)
        self.assertTrue(used)
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)
        self.assertIs(errors[0][1], original)
        self.assertIs(errors[1][1], secondary)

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
