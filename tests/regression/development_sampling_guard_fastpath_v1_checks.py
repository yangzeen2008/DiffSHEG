"""Small CPU integration controls; mocked component observations only."""
import unittest
from pathlib import Path
from unittest import mock

from assets import development_sampling_guard_fastpath_v1 as guard
from assets import development_sampling_identity_plan_v1 as identities
from assets import development_sampling_process_observer_v1 as processes
from assets import development_sampling_export_size_v1 as exports


class GuardFastpathChecks(unittest.TestCase):
    def plan(self):
        root = Path.cwd().absolute()
        with mock.patch.object(identities, 'compile_plan', return_value=object()) as compile_plan:
            plan = guard.compile_guard([], [], root=root, export_directory=root/'logs/e201_native_model_init_20261011')
            self.assertEqual(compile_plan.call_count, 1)
        return plan

    def test_fake_plan_and_bad_pid_rejected_before_observation(self):
        with mock.patch.object(identities, 'check_plan') as check:
            with self.assertRaises(ValueError):
                guard.check_components(object.__new__(guard.GuardPlan), None, None, 42)
            plan = self.plan()
            for pid in (True, 0, -1, 1 << 32):
                with self.assertRaises(ValueError):
                    guard.check_components(plan, None, None, pid)
            check.assert_not_called()

    def test_fresh_order_and_borrowed_handle_handover(self):
        plan = self.plan()
        calls = []
        def identity(_): calls.append('identity'); return {'status': 'metadata'}
        def process(psutil, api, pid, *, handle=None):
            calls.append('process'); self.assertEqual((psutil, api, pid, handle), ('ps', 'api', 42, 99))
            return ({'pid': 42}, ['python'], 123), {'parent_pid': 1}
        def export(_): calls.append('export'); return 456
        with mock.patch.object(identities, 'check_plan', side_effect=identity), mock.patch.object(processes, 'observe_process_with_receipt', side_effect=process), mock.patch.object(exports, 'export_bytes', side_effect=export):
            for _ in range(2):
                facts = guard.check_components(plan, 'ps', 'api', 42, handle=99)
                self.assertEqual((facts['export_bytes'], facts['rss_bytes']), (456, 123))
                self.assertFalse(facts['actual_authority'])
                self.assertFalse(facts['qpc_or_stop_or_job_checked'])
        self.assertEqual(calls, ['identity', 'process', 'export'] * 2)

    def test_identity_failure_blocks_process_and_preserves_primary(self):
        plan = self.plan(); primary = RuntimeError('identity changed')
        with mock.patch.object(identities, 'check_plan', side_effect=primary), mock.patch.object(processes, 'observe_process_with_receipt') as process:
            with self.assertRaises(RuntimeError) as caught:
                guard.check_components(plan, None, None, 42)
            self.assertIs(caught.exception, primary)
            self.assertIsNone(primary.guard_fastpath_partial_receipt['process_identity'])
            process.assert_not_called()

    def test_export_failure_retains_returned_process_without_retry(self):
        plan = self.plan(); primary = RuntimeError('directory changed')
        with mock.patch.object(identities, 'check_plan', return_value={}), mock.patch.object(processes, 'observe_process_with_receipt', return_value=(({'pid': 42}, [], 123), {})) as process, mock.patch.object(exports, 'export_bytes', side_effect=primary) as export:
            with self.assertRaises(RuntimeError) as caught:
                guard.check_components(plan, None, None, 42)
            self.assertIs(caught.exception, primary)
            self.assertEqual(primary.guard_fastpath_partial_receipt['process_identity'], {'pid': 42})
            self.assertEqual((process.call_count, export.call_count), (1, 1))


if __name__ == '__main__':
    unittest.main()
