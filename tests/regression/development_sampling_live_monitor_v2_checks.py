"""Hook lifecycle and first-error controls; synthetic clocks, no model/GPU."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_live_monitor_v2 as live
from tests.regression.development_sampling_live_monitor_v1_checks import Clock, CpuModel, Resources


class LifecycleChecks(unittest.TestCase):
    def setup_monitor(self):
        clock = Clock()
        resources = Resources()
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                               resource_reader=resources, host_rss_reader=lambda: 32 << 20)
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        return clock, resources, monitor, model, hook

    def test_normal_cleanup_and_post_cleanup_check(self):
        _, _, monitor, model, hook = self.setup_monitor()
        model()
        self.assertEqual((monitor.field_calls, model.body_calls), (1, 1))
        monitor.close_registered_backend(model, hook, hook.remove)
        monitor.check('backend_cleanup_complete')
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')
        self.assertEqual(monitor.cleanup_attempts, 1)
        self.assertTrue(monitor.receipt()['original_hook_removed'])
        self.assertFalse(monitor.receipt()['forwards_allowed'])

    def test_forward_after_begin_cleanup_is_forbidden(self):
        _, _, monitor, model, hook = self.setup_monitor()
        caught = []
        def close():
            try:
                model()
            except live.MonitorError as error:
                caught.append(error)
            hook.remove()
        with self.assertRaises(live.MonitorError) as error:
            monitor.close_registered_backend(model, hook, close)
        self.assertIs(error.exception, caught[0])
        self.assertEqual((monitor.field_calls, model.body_calls), (0, 0))
        self.assertTrue(monitor.original_hook_removed)

    def test_direct_callback_after_closed_forbidden(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.close_registered_backend(model, hook, hook.remove)
        with self.assertRaises(live.MonitorError):
            monitor.before_forward(model, ())
        self.assertEqual(monitor.field_calls, 0)

    def test_cleanup_entry_resource_callback_cannot_reenter_forward(self):
        _, _, monitor, model, hook = self.setup_monitor()
        def reader():
            if monitor.stage == 'backend_cleanup_entry':
                model()
            return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        monitor.resource_reader = reader
        with self.assertRaises(live.MonitorError) as error:
            monitor.close_registered_backend(model, hook, hook.remove)
        self.assertIn('Forward forbidden', str(error.exception))
        self.assertEqual((monitor.field_calls, model.body_calls), (0, 0))
        self.assertEqual(monitor.cleanup_attempts, 1)
        self.assertTrue(monitor.original_hook_removed)

    def test_cleanup_attempt_cannot_repeat(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.close_registered_backend(model, hook, hook.remove)
        operation = mock.Mock()
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, operation)
        operation.assert_not_called()
        self.assertEqual(monitor.cleanup_attempts, 1)

    def test_wrong_identity_cannot_start_cleanup(self):
        _, _, monitor, model, hook = self.setup_monitor()
        operation = mock.Mock()
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(CpuModel(), hook, operation)
        operation.assert_not_called()
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_undeclared_removal_stays_tampering(self):
        _, _, monitor, model, hook = self.setup_monitor()
        hook.remove()
        with self.assertRaises(live.MonitorError) as first:
            monitor.check('premature_hook_removal')
        with self.assertRaises(live.MonitorError) as last:
            monitor.close_registered_backend(model, hook, lambda: None)
        self.assertIs(first.exception, last.exception)
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')
        self.assertIsNotNone(monitor.receipt()['primary_failure'])

    def test_replaced_hook_detected_before_cleanup(self):
        _, _, monitor, model, hook = self.setup_monitor()
        model._forward_pre_hooks[hook.id] = lambda *args: None
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, hook.remove)
        self.assertTrue(monitor.original_hook_removed)
        self.assertFalse(monitor.receipt()['forwards_allowed'])

    def test_missing_removal_rejects_success(self):
        _, _, monitor, model, hook = self.setup_monitor()
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, lambda: None)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')

    def test_reinserting_original_hook_after_close_detected(self):
        _, _, monitor, model, hook = self.setup_monitor()
        callback = model._forward_pre_hooks[hook.id]
        monitor.close_registered_backend(model, hook, hook.remove)
        model._forward_pre_hooks[hook.id] = callback
        with self.assertRaises(live.MonitorError):
            monitor.check('tampered_after_close')

    def test_primary_error_preserved_cleanup_error_secondary(self):
        _, _, monitor, model, hook = self.setup_monitor()
        primary = ValueError('sample original')
        secondary = OSError('close secondary')
        monitor.failure_facts(primary)
        def close():
            hook.remove()
            raise secondary
        with self.assertRaises(ValueError) as last:
            monitor.close_registered_backend(model, hook, close)
        self.assertIs(last.exception, primary)
        self.assertIn(secondary, primary.job_monitor_secondary_failures)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assertTrue(monitor.original_hook_removed)

    def test_expired_deadline_still_removes_hook_without_renewal(self):
        clock, _, monitor, model, hook = self.setup_monitor()
        descriptor = monitor.descriptor
        clock.tick = descriptor['owner_deadline_tick']
        with self.assertRaises(live.ResourceStop) as error:
            monitor.close_registered_backend(model, hook, hook.remove)
        self.assertEqual(error.exception.reason, 'WALL_LIMIT')
        self.assertEqual(monitor.descriptor, descriptor)
        self.assertTrue(monitor.original_hook_removed)
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')

    def test_cleanup_callback_failure_no_retry(self):
        _, _, monitor, model, hook = self.setup_monitor()
        secondary = OSError('physical cleanup failed')
        operation = mock.Mock(side_effect=secondary)
        with self.assertRaises(OSError) as error:
            monitor.close_registered_backend(model, hook, operation)
        self.assertIs(error.exception, secondary)
        operation.assert_called_once_with()
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')

    def test_registered_model_required(self):
        clock = Clock()
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                               host_rss_reader=lambda: 0)
        operation = mock.Mock()
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(None, None, operation)
        operation.assert_not_called()

    def test_nonfixture_refuses_before_callbacks(self):
        reader = mock.Mock(side_effect=AssertionError('no read'))
        with self.assertRaises(Exception):
            live.Monitor(descriptor={}, sample_reader=reader, host_rss_reader=reader,
                         fixture_only=False, capability={'ready': True})
        reader.assert_not_called()

    def test_default_no_io_or_heavy_import(self):
        source = (ROOT / 'assets/development_sampling_live_monitor_v2.py').read_bytes()
        original_import = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'torch', 'ctypes', 'psutil', 'subprocess', 'paramiko'):
                raise AssertionError('default import ' + name)
            return original_import(name, *args, **kwargs)
        namespace = {'__name__': 'cpu_import_control'}
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
                mock.patch.object(builtins, 'open', side_effect=AssertionError('default IO')), \
                contextlib.redirect_stdout(output):
            exec(compile(source, '<new monitor>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertFalse(json.loads(output.getvalue())['actual_ready'])


if __name__ == '__main__':
    unittest.main()
