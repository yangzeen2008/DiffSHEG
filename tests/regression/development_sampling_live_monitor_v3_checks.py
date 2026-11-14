"""CPU ownership, phase ordering and failure controls; no device/model imports."""
import builtins
import contextlib
import gc
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock
import weakref

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_live_monitor_v3 as live
from tests.regression.development_sampling_live_monitor_v1_checks import Clock, CpuModel, Resources


class LifecycleChecks(unittest.TestCase):
    def setup_monitor(self):
        clock, resources, model = Clock(), Resources(), CpuModel()
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                               resource_reader=resources, host_rss_reader=lambda: 32 << 20)
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        return clock, resources, monitor, model, hook

    def assert_detached(self, monitor):
        self.assertTrue(monitor.hook_refs_detached)
        self.assertTrue(all(getattr(monitor, name) is None for name in
                            ('hook_model', 'hook_handle', '_hook_dict', '_hook_callback')))

    def test_phases_detach_before_collection_and_finish(self):
        _, _, monitor, model, hook = self.setup_monitor()
        model()
        self.assertEqual((monitor.field_calls, model.body_calls), (1, 1))
        model_ref, hook_ref = weakref.ref(model), weakref.ref(hook)
        monitor.begin_cleanup(model, hook)
        hook.remove()
        self.assertTrue(monitor.detach_removed_hook(model, hook))
        self.assert_detached(monitor)
        del model, hook
        gc.collect()
        self.assertIsNone(model_ref())
        self.assertIsNone(hook_ref())
        self.assertEqual(monitor.backend_lifecycle, 'CLOSING')
        monitor.finish_cleanup(True)
        monitor.check('after_collected')
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')
        self.assertFalse(monitor.receipt()['weak_model_alive'])
        self.assertFalse(monitor.receipt()['cuda_release_verified'])

    def test_compatibility_cleanup_releases_monitor_ownership(self):
        _, _, monitor, model, hook = self.setup_monitor()
        reference = weakref.ref(model)
        monitor.close_registered_backend(model, hook, hook.remove)
        self.assert_detached(monitor)
        del model, hook
        gc.collect()
        self.assertIsNone(reference())
        monitor.check('normal_complete')

    def test_live_external_model_alias_keeps_absence_validation(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.close_registered_backend(model, hook, hook.remove)
        del hook
        gc.collect()
        monitor.check('handle_collected_model_survives')
        self.assertTrue(monitor.receipt()['weak_model_alive'])
        self.assertFalse(monitor.receipt()['weak_handle_alive'])

    def test_original_hook_reinsertion_rejected_after_detach(self):
        _, _, monitor, model, hook = self.setup_monitor()
        callback = model._forward_pre_hooks[hook.id]
        monitor.close_registered_backend(model, hook, hook.remove)
        model._forward_pre_hooks[hook.id] = callback
        with self.assertRaises(live.MonitorError):
            monitor.check('reinserted_original')

    def test_replacing_original_hook_dict_rejected_after_detach(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.close_registered_backend(model, hook, hook.remove)
        original = model._forward_pre_hooks
        model._forward_pre_hooks = {}
        self.assertIsNot(original, model._forward_pre_hooks)
        with self.assertRaises(live.MonitorError):
            monitor.check('replaced_original_dict')

    def test_surviving_handle_id_tampering_rejected(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.close_registered_backend(model, hook, hook.remove)
        hook.id += 1
        with self.assertRaises(live.MonitorError):
            monitor.check('changed_handle_id')

    def test_reinserted_hook_between_detach_and_finish_never_closed(self):
        _, _, monitor, model, hook = self.setup_monitor()
        callback = model._forward_pre_hooks[hook.id]
        monitor.begin_cleanup(model, hook)
        hook.remove()
        monitor.detach_removed_hook(model, hook)
        model._forward_pre_hooks[hook.id] = callback
        with self.assertRaises(live.MonitorError) as caught:
            monitor.finish_cleanup(True)
        self.assertIs(caught.exception, monitor.primary_failure)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assertFalse(monitor.receipt()['cleanup_integrity_verified'])
        self.assertEqual(caught.exception.job_monitor_receipt['backend_lifecycle'], 'CLEANUP_FAILED')
        self.assert_detached(monitor)

    def test_final_resource_check_failure_never_closed(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.begin_cleanup(model, hook)
        hook.remove()
        monitor.detach_removed_hook(model, hook)
        original = OSError('final resource observation failed')
        def reader():
            raise original
        monitor.resource_reader = reader
        with self.assertRaises(OSError) as caught:
            monitor.finish_cleanup(True)
        self.assertIs(caught.exception, original)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assertTrue(monitor.original_hook_removed)
        self.assertEqual(original.job_monitor_receipt['backend_lifecycle'], 'CLEANUP_FAILED')
        self.assert_detached(monitor)

    def test_primary_object_and_cleanup_secondary_retained(self):
        _, _, monitor, model, hook = self.setup_monitor()
        primary, secondary = ValueError('sample original'), OSError('cleanup secondary')
        monitor.failure_facts(primary)
        def cleanup():
            hook.remove()
            raise secondary
        with self.assertRaises(ValueError) as caught:
            monitor.close_registered_backend(model, hook, cleanup)
        self.assertIs(caught.exception, primary)
        self.assertIn(secondary, primary.job_monitor_secondary_failures)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assert_detached(monitor)

    def test_active_finally_error_preserved_without_coordinator(self):
        _, _, monitor, model, hook = self.setup_monitor()
        original, cleanup_error = ValueError('active sample'), OSError('close second')
        def execute():
            try:
                raise original
            finally:
                def cleanup():
                    hook.remove()
                    raise cleanup_error
                monitor.close_registered_backend(model, hook, cleanup)
        with self.assertRaises(ValueError) as caught:
            execute()
        self.assertIs(caught.exception, original)
        self.assertIn(cleanup_error, original.job_monitor_secondary_failures)

    def test_cleanup_entry_reader_cannot_reenter_forward(self):
        _, _, monitor, model, hook = self.setup_monitor()
        def reader():
            if monitor.stage == 'backend_cleanup_entry':
                model()
            return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        monitor.resource_reader = reader
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, hook.remove)
        self.assertEqual((monitor.cleanup_attempts, monitor.field_calls, model.body_calls), (1, 0, 0))
        self.assertTrue(monitor.original_hook_removed)
        self.assert_detached(monitor)

    def test_cleanup_reentry_not_retried(self):
        _, _, monitor, model, hook = self.setup_monitor()
        operation = mock.Mock()
        def cleanup():
            hook.remove()
            monitor.close_registered_backend(model, hook, operation)
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, cleanup)
        operation.assert_not_called()
        self.assertEqual(monitor.cleanup_attempts, 1)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')

    def test_direct_forward_after_begin_cleanup_stopped(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.begin_cleanup(model, hook)
        with self.assertRaises(live.MonitorError) as caught:
            model()
        hook.remove()
        monitor.detach_removed_hook(model, hook)
        with self.assertRaises(live.MonitorError) as last:
            monitor.finish_cleanup(True)
        self.assertIs(last.exception, caught.exception)
        self.assertEqual((monitor.field_calls, model.body_calls), (0, 0))

    def test_expired_wall_still_detaches_without_budget_renewal(self):
        clock, _, monitor, model, hook = self.setup_monitor()
        descriptor = monitor.descriptor
        clock.tick = descriptor['owner_deadline_tick']
        with self.assertRaises(live.ResourceStop) as caught:
            monitor.close_registered_backend(model, hook, hook.remove)
        self.assertEqual(caught.exception.reason, 'WALL_LIMIT')
        self.assertEqual(monitor.descriptor, descriptor)
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')
        self.assert_detached(monitor)

    def test_missing_removal_detaches_refs_but_never_closed(self):
        _, _, monitor, model, hook = self.setup_monitor()
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, lambda: None)
        self.assertFalse(monitor.original_hook_removed)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assert_detached(monitor)

    def test_replaced_callback_before_cleanup_cannot_be_closed(self):
        _, _, monitor, model, hook = self.setup_monitor()
        model._forward_pre_hooks[hook.id] = lambda *args: None
        cleanup = mock.Mock(side_effect=hook.remove)
        with self.assertRaises(live.MonitorError):
            monitor.close_registered_backend(model, hook, cleanup)
        cleanup.assert_called_once_with()
        self.assertTrue(monitor.original_hook_removed)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assert_detached(monitor)

    def test_wrong_identity_cannot_consume_cleanup(self):
        _, _, monitor, _, hook = self.setup_monitor()
        with self.assertRaises(live.MonitorError):
            monitor.begin_cleanup(CpuModel(), hook)
        self.assertEqual(monitor.cleanup_attempts, 0)
        self.assertEqual(monitor.backend_lifecycle, 'ACTIVE')

    def test_each_phase_must_be_called_once_in_order(self):
        _, _, monitor, model, hook = self.setup_monitor()
        with self.assertRaises(live.MonitorError):
            monitor.finish_cleanup(True)
        monitor.begin_cleanup(model, hook)
        hook.remove()
        monitor.detach_removed_hook(model, hook)
        with self.assertRaises(live.MonitorError):
            monitor.detach_removed_hook(model, hook)
        monitor.finish_cleanup(True)
        with self.assertRaises(live.MonitorError):
            monitor.finish_cleanup(True)
        self.assertEqual(monitor.cleanup_attempts, 1)

    def test_false_return_without_error_cannot_complete(self):
        _, _, monitor, model, hook = self.setup_monitor()
        monitor.begin_cleanup(model, hook)
        hook.remove()
        monitor.detach_removed_hook(model, hook)
        with self.assertRaises(live.MonitorError):
            monitor.finish_cleanup(False)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')

    def test_wrong_bound_callback_refused(self):
        clock, resources, monitor, model, _ = self.setup_monitor()
        other = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                             resource_reader=resources, host_rss_reader=lambda: 0)
        with self.assertRaises(live.MonitorError):
            other.bind_registered_model_hook(model, model.register_forward_pre_hook(monitor.before_forward))
        self.assertIsNone(other.hook_model)

    def test_nonfixture_refuses_before_any_reader(self):
        reader = mock.Mock(side_effect=AssertionError('no read'))
        with self.assertRaises(Exception):
            live.Monitor(descriptor={}, sample_reader=reader, host_rss_reader=reader,
                         fixture_only=False, capability={'ready': True})
        reader.assert_not_called()

    def test_default_no_io_or_heavy_import(self):
        source = (ROOT / 'assets/development_sampling_live_monitor_v3.py').read_bytes()
        original_import = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'torch', 'ctypes', 'psutil', 'subprocess', 'paramiko'):
                raise AssertionError('default import ' + name)
            return original_import(name, *args, **kwargs)
        namespace, output = {'__name__': 'cpu_import_control'}, io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
                mock.patch.object(builtins, 'open', side_effect=AssertionError('default IO')), \
                contextlib.redirect_stdout(output):
            exec(compile(source, '<new monitor>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertFalse(json.loads(output.getvalue())['actual_ready'])


if __name__ == '__main__':
    unittest.main()
