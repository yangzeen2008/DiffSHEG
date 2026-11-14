"""Standard-library synthetic clock/resources/hooks; no native/model/data run."""
import builtins
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_live_monitor_v1 as live
from assets import development_sampling_qpc_contract_v1 as qpc


class Clock:
    def __init__(self):
        self.tick = 10000000
        self.host = 'a' * 64
        self.boot = '12345678-1234-1234-1234-123456789abc'
        self.frequency = 1000000
        self.calls = 0

    def sample(self):
        self.calls += 1
        return dict(backend=qpc.BACKEND, host_id=self.host, boot_id=self.boot,
                    frequency_hz=self.frequency, tick=self.tick)

    def descriptor(self):
        return dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id=self.host, boot_id=self.boot,
                    frequency_hz=self.frequency, owner_nonce='b' * 32, owner_pid=101,
                    owner_create_time=10.0, owner_start_tick=10000000,
                    owner_deadline_tick=910000000, wall_seconds=900)


class Resources:
    def __init__(self):
        self.values = dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=32 << 20)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return dict(self.values)


class Hook:
    def __init__(self, hooks, number):
        self.hooks = hooks
        self.id = number

    def remove(self):
        self.hooks.pop(self.id, None)


class CpuModel:
    def __init__(self):
        self._forward_pre_hooks = {}
        self.body_calls = 0

    def register_forward_pre_hook(self, callback):
        number = len(self._forward_pre_hooks) + 1
        self._forward_pre_hooks[number] = callback
        return Hook(self._forward_pre_hooks, number)

    def __call__(self, *inputs):
        for callback in tuple(self._forward_pre_hooks.values()):
            callback(self, inputs)
        self.body_calls += 1


class LiveMonitorChecks(unittest.TestCase):
    def setup_monitor(self, **kwargs):
        clock = Clock()
        resources = Resources()
        tree = [32 << 20]
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            resource_reader=resources, host_rss_reader=lambda: tree[0], **kwargs)
        return clock, resources, tree, monitor

    def assert_stop(self, reason, action):
        with self.assertRaises(live.ResourceStop) as caught:
            action()
        self.assertEqual(caught.exception.reason, reason)
        return caught.exception

    def test_import_and_default_cli_no_io_native_or_heavy_import(self):
        source = (ROOT / 'assets/development_sampling_live_monitor_v1.py').read_bytes()
        original_import = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'psutil', 'ctypes', 'subprocess', 'models', 'datasets', 'paramiko'):
                raise AssertionError('Forbidden default import ' + name)
            return original_import(name, *args, **kwargs)
        namespace = {'__name__': 'synthetic_import'}
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
             mock.patch.object(builtins, 'open', side_effect=AssertionError('No default file I/O')), \
             mock.patch.object(qpc, 'clock_module', side_effect=AssertionError('No default clock load')), \
             contextlib.redirect_stdout(output):
            exec(compile(source, '<bound monitor source>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertEqual(json.loads(output.getvalue())['native_calls'], 0)

    def test_nonfixture_refuses_before_clock_loader_and_all_callbacks(self):
        reader = mock.Mock(side_effect=AssertionError('Must not observe'))
        with mock.patch.object(qpc, 'clock_module', side_effect=AssertionError('Must not load clock')):
            with self.assertRaises(Exception) as caught:
                live.Monitor(descriptor={}, sample_reader=reader, host_rss_reader=reader,
                             resource_reader=reader, stop_reader=reader, fixture_only=False, capability={})
        self.assertNotIsInstance(caught.exception, AssertionError)
        reader.assert_not_called()

    def test_returning_true_admission_patch_never_opens_actual_monitor(self):
        from assets import development_sampling_job_admission_v1 as admission
        reader = mock.Mock(side_effect=AssertionError('Must not observe'))
        with mock.patch.object(admission, 'require_job_capability', return_value=True), \
             mock.patch.object(qpc, 'clock_module', side_effect=AssertionError('Must not load clock')):
            with self.assertRaises(live.MonitorError):
                live.Monitor(descriptor={}, sample_reader=reader, host_rss_reader=reader, fixture_only=False)
        reader.assert_not_called()

    def test_fixed_full_caps_and_parent_seal_reserve(self):
        _, _, _, monitor = self.setup_monitor()
        self.assertEqual(live.CAPS, dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
                                        host_rss_bytes=8 << 30, raw_export_bytes=32 << 20))
        self.assertEqual(monitor.raw_export_bytes, 256 << 10)
        self.assertEqual(monitor.receipt()['parent_seal_reservation_bytes'], 256 << 10)

    def test_cpu_defaults_and_owner_derived_from_original_descriptor(self):
        clock = Clock()
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample, host_rss_reader=lambda: 5)
        self.assertEqual(monitor.owner, dict(pid=101, create_time=10.0))
        self.assertEqual(monitor.peaks['host_rss_bytes'], 5)
        self.assertEqual(monitor.field_calls, 0)

    def test_owner_birth_mismatch_refuses_before_callbacks(self):
        reader = mock.Mock()
        with self.assertRaises(live.MonitorError):
            live.Monitor(descriptor=Clock().descriptor(), owner=dict(pid=101, create_time=11.0),
                         sample_reader=reader, host_rss_reader=reader)
        reader.assert_not_called()

    def test_original_descriptor_remains900_with_cpu_sublimits(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2, host_rss_bytes=64 << 20))
        self.assertEqual(monitor.descriptor, clock.descriptor())
        self.assertEqual(monitor.remaining_seconds(), 2.0)
        copy_descriptor = monitor.descriptor
        copy_descriptor['owner_deadline_tick'] += 100
        self.assertEqual(monitor.descriptor, clock.descriptor())

    def test_diagnostic_caps_cannot_widen_or_use_boolean(self):
        for caps in (dict(wall_seconds=901), dict(wall_seconds=True), dict(wall_seconds=0),
                     dict(host_rss_bytes=(8 << 30) + 1), dict(host_rss_bytes=True), dict(field_calls=2)):
            with self.subTest(caps=caps), self.assertRaises(live.MonitorError):
                self.setup_monitor(diagnostic_caps=caps)

    def test_original_shortened_descriptor_rejected_without_new_owner(self):
        descriptor = Clock().descriptor()
        descriptor['wall_seconds'] = 2
        descriptor['owner_deadline_tick'] = descriptor['owner_start_tick'] + 2000000
        reader = mock.Mock()
        with self.assertRaises(live.MonitorError):
            live.Monitor(descriptor=descriptor, sample_reader=reader, host_rss_reader=reader)
        reader.assert_not_called()

    def test_wall_equality_stops_at_original_diagnostic_tick(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        clock.tick = monitor.diagnostic_deadline_tick
        error = self.assert_stop('WALL_LIMIT', monitor.check)
        self.assertIs(monitor.primary_failure, error)
        self.assertEqual(monitor.last_sample['tick'], clock.tick)
        self.assertEqual(monitor.descriptor['wall_seconds'], 900)

    def test_action_side_effect_then_timeout_is_entered_and_never_retried(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        effects = []
        def side_effect():
            effects.append('once')
            clock.tick = monitor.diagnostic_deadline_tick
        self.assert_stop('WALL_LIMIT', lambda: monitor.action('side_effect', side_effect))
        self.assertEqual(effects, ['once'])
        rows = monitor.receipt()['pending_or_failed_guard_events']
        self.assertTrue(any(row.get('label') == 'side_effect' and row.get('status') == 'RETURNED' for row in rows))

    def test_resource_callback_return_time_is_included(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        def delayed_resource():
            clock.tick = monitor.diagnostic_deadline_tick
            return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        monitor.resource_reader = delayed_resource
        self.assert_stop('WALL_LIMIT', monitor.check)

    def test_independent_tree_callback_return_time_is_included(self):
        clock = Clock()
        late = [False]
        def tree_reader():
            if late[0]:
                clock.tick = clock.descriptor()['owner_start_tick'] + 2000000
            return 0
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            host_rss_reader=tree_reader, diagnostic_caps=dict(wall_seconds=2))
        late[0] = True
        self.assert_stop('WALL_LIMIT', monitor.check)

    def test_resource_reassignment_cannot_hide_job_tree_rss(self):
        _, _, tree, monitor = self.setup_monitor(diagnostic_caps=dict(host_rss_bytes=64 << 20))
        monitor.resource_reader = lambda: dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=1)
        tree[0] = (64 << 20) + 1
        self.assert_stop('HOST_RSS_LIMIT', monitor.check)
        self.assertEqual(monitor.peaks['host_rss_bytes'], tree[0])
        self.assertEqual(monitor.receipt()['last_resources']['worker_rss_bytes'], 1)

    def test_independent_tree_reader_property_has_no_setter(self):
        _, _, _, monitor = self.setup_monitor()
        with self.assertRaises(AttributeError):
            monitor.host_rss_reader = lambda: 0

    def test_worker_rss_can_also_trigger_larger_than_tree(self):
        _, resources, tree, monitor = self.setup_monitor(diagnostic_caps=dict(host_rss_bytes=64 << 20))
        tree[0] = 1
        resources.values['host_rss_bytes'] = (64 << 20) + 1
        self.assert_stop('HOST_RSS_LIMIT', monitor.check)

    def test_rss_boundary_equality_accepted_then_next_byte_stops(self):
        _, resources, tree, monitor = self.setup_monitor()
        resources.values['host_rss_bytes'] = tree[0] = live.CAPS['host_rss_bytes']
        monitor.check()
        tree[0] += 1
        self.assert_stop('HOST_RSS_LIMIT', monitor.check)

    def test_cuda_allocated_boundary_and_reserved_highwater(self):
        _, resources, _, monitor = self.setup_monitor()
        resources.values.update(cuda_allocated_bytes=2 << 30, cuda_reserved_bytes=3 << 30)
        monitor.check()
        resources.values['cuda_allocated_bytes'] += 1
        self.assert_stop('CUDA_LIMIT', monitor.check)
        self.assertEqual(monitor.peaks['cuda_allocated_bytes'], (2 << 30) + 1)

    def test_resource_fields_and_types_are_closed(self):
        for update in ({'host_rss_bytes': True}, {'cuda_allocated_bytes': 1}, {'extra': 0}):
            with self.subTest(update=update):
                _, resources, _, monitor = self.setup_monitor()
                resources.values.update(update)
                with self.assertRaises(live.MonitorError):
                    monitor.check()

    def test_tree_rss_boolean_is_rejected(self):
        _, _, tree, monitor = self.setup_monitor()
        tree[0] = True
        with self.assertRaises(live.MonitorError):
            monitor.check()

    def test_export_reserves_parent_seal_and_stops_before_next_byte(self):
        _, _, _, monitor = self.setup_monitor()
        monitor.reserve_export(live.CAPS['raw_export_bytes'] - (256 << 10))
        self.assertEqual(monitor.raw_export_bytes, live.CAPS['raw_export_bytes'])
        self.assert_stop('EXPORT_LIMIT', lambda: monitor.reserve_export(1))
        self.assertEqual(monitor.raw_export_bytes, live.CAPS['raw_export_bytes'])

    def test_stop_true_is_direct_typed_and_no_action_enters(self):
        stopped = [False]
        _, _, _, monitor = self.setup_monitor(stop_reader=lambda: stopped[0])
        stopped[0] = True
        operation = mock.Mock()
        self.assert_stop('OWNED_STOP', lambda: monitor.action('never_enter', operation))
        operation.assert_not_called()

    def test_stop_nonboolean_rejected_and_callback_time_included(self):
        stopped = [False]
        _, _, _, monitor = self.setup_monitor(stop_reader=lambda: stopped[0])
        stopped[0] = 1
        with self.assertRaises(live.MonitorError):
            monitor.check()
        clock = Clock()
        late = [False]
        def slow_stop():
            if late[0]:
                clock.tick = clock.descriptor()['owner_start_tick'] + 2000000
            return False
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            host_rss_reader=lambda: 0, stop_reader=slow_stop, diagnostic_caps=dict(wall_seconds=2))
        late[0] = True
        self.assert_stop('WALL_LIMIT', monitor.check)

    def test_synthetic10000_count_and10001_prevented(self):
        _, _, _, monitor = self.setup_monitor()
        for _ in range(10000):
            monitor.before_forward()
        self.assertEqual(monitor.field_calls, 10000)
        self.assert_stop('FIELD_CALL_LIMIT', monitor.before_forward)
        receipt = monitor.receipt()
        self.assertEqual((receipt['synthetic_field_calls'], receipt['actual_model_calls'], receipt['model_calls']), (10000, 0, 0))
        self.assertLessEqual(len(receipt['critical_guard_events']), 64)

    def test_registered_cpu_hook_counts_before_body(self):
        _, _, _, monitor = self.setup_monitor()
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        model('synthetic')
        self.assertEqual((monitor.field_calls, model.body_calls), (1, 1))
        monitor.field_calls = 10000
        self.assert_stop('FIELD_CALL_LIMIT', lambda: model('never_body'))
        self.assertEqual(model.body_calls, 1)

    def test_hook_removed_is_rejected_before_new_entry(self):
        _, _, _, monitor = self.setup_monitor()
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        hook.remove()
        with self.assertRaises(live.MonitorError):
            monitor.check()
        self.assertEqual(monitor.field_calls, 0)

    def test_hook_replaced_callback_or_map_is_rejected(self):
        for replace_map in (False, True):
            with self.subTest(replace_map=replace_map):
                _, _, _, monitor = self.setup_monitor()
                model = CpuModel()
                hook = model.register_forward_pre_hook(monitor.before_forward)
                monitor.bind_registered_model_hook(model, hook)
                if replace_map:
                    model._forward_pre_hooks = dict(model._forward_pre_hooks)
                else:
                    model._forward_pre_hooks[hook.id] = lambda *args: None
                with self.assertRaises(live.MonitorError):
                    monitor.check()

    def test_foreign_hook_or_second_binding_rejected(self):
        _, _, _, monitor = self.setup_monitor()
        model = CpuModel()
        hook = model.register_forward_pre_hook(lambda *args: None)
        with self.assertRaises(live.MonitorError):
            monitor.bind_registered_model_hook(model, hook)
        _, _, _, monitor = self.setup_monitor()
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        with self.assertRaises(live.MonitorError):
            monitor.bind_registered_model_hook(model, hook)

    def test_original_action_exception_identity_and_clock_secondary_preserved(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        original = RuntimeError('original callback failure')
        def fail():
            clock.tick = monitor.diagnostic_deadline_tick
            raise original
        with self.assertRaises(RuntimeError) as caught:
            monitor.action('fail_once', fail)
        self.assertIs(caught.exception, original)
        self.assertIs(monitor.primary_failure, original)
        self.assertTrue(any(isinstance(error, live.ResourceStop) for error in original.job_monitor_secondary_failures))
        self.assertTrue(monitor.receipt()['secondary_failures'])

    def test_resource_exception_identity_and_post_callback_clock_failure(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        original = OSError('original resource reader failure')
        calls = []
        def fail():
            calls.append(1)
            clock.tick = monitor.diagnostic_deadline_tick
            raise original
        monitor.resource_reader = fail
        with self.assertRaises(OSError) as caught:
            monitor.check()
        self.assertIs(caught.exception, original)
        self.assertEqual(calls, [1])
        self.assertTrue(original.job_monitor_secondary_failures)

    def test_stop_reader_exception_remains_original_with_secondary_clock_failure(self):
        clock = Clock()
        fail_now = [False]
        original = RuntimeError('original STOP reader failure')
        def reader():
            if fail_now[0]:
                clock.tick = clock.descriptor()['owner_start_tick'] + 2000000
                raise original
            return False
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            host_rss_reader=lambda: 0, stop_reader=reader, diagnostic_caps=dict(wall_seconds=2))
        fail_now[0] = True
        with self.assertRaises(RuntimeError) as caught:
            monitor.check()
        self.assertIs(caught.exception, original)
        self.assertTrue(original.job_monitor_secondary_failures)

    def test_first_failure_is_sticky_and_new_operation_never_enters(self):
        _, _, tree, monitor = self.setup_monitor(diagnostic_caps=dict(host_rss_bytes=64 << 20))
        tree[0] = (64 << 20) + 1
        original = self.assert_stop('HOST_RSS_LIMIT', monitor.check)
        side_effect = mock.Mock()
        with self.assertRaises(live.ResourceStop) as caught:
            monitor.action('later_attempt', side_effect)
        self.assertIs(caught.exception, original)
        side_effect.assert_not_called()

    def test_clock_domain_drift_and_regression_are_rejected(self):
        for key, value in (('host', 'c' * 64), ('boot', '87654321-1234-1234-1234-123456789abc'),
                           ('frequency', 1000001), ('tick', 9999999)):
            with self.subTest(key=key):
                clock, _, _, monitor = self.setup_monitor()
                setattr(clock, key, value)
                with self.assertRaises(Exception):
                    monitor.check()

    def test_last_primary_stop_sample_not_overwritten_by_secondary_observation(self):
        clock, _, _, monitor = self.setup_monitor(diagnostic_caps=dict(wall_seconds=2))
        def crossing():
            clock.tick = monitor.diagnostic_deadline_tick
            return 'effect-returned'
        original_reader = monitor.sample_reader
        def advancing():
            result = original_reader()
            clock.tick += 1
            return result
        monitor.sample_reader = advancing
        self.assert_stop('WALL_LIMIT', lambda: monitor.action('crossing', crossing))
        self.assertEqual(monitor.last_sample['tick'], monitor.diagnostic_deadline_tick)
        self.assertGreater(monitor.last_observed_sample['tick'], monitor.last_sample['tick'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
