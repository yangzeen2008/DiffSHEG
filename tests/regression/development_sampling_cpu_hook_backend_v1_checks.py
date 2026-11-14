"""CPU synthetic containers and independent registered-hook/body observations."""
import unittest

import numpy as np
from assets import development_sampling_cpu_hook_backend_v1 as cpu
from assets import development_sampling_live_monitor_v2 as live
from assets import development_sampling_qpc_contract_v1 as qpc


class Clock:
    def __init__(self):
        self.tick = 10000000

    def sample(self):
        return dict(backend=qpc.BACKEND, host_id='a' * 64,
            boot_id='12345678-1234-1234-1234-123456789abc',
            frequency_hz=1000000, tick=self.tick)

    def descriptor(self):
        return dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id='a' * 64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000,
            owner_nonce='b' * 32, owner_pid=101, owner_create_time=10.0,
            owner_start_tick=10000000, owner_deadline_tick=910000000, wall_seconds=900)


class CpuBackendChecks(unittest.TestCase):
    def setup_backend(self):
        clock = Clock()
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            host_rss_reader=lambda: 0)
        backend = cpu.CpuHookBackend(monitor)
        return clock, monitor, backend

    def test_nonfixture_and_nonboolean_construction_refuses_before_monitor_use(self):
        for value in (False, 1, None, 'true'):
            with self.subTest(value=value), self.assertRaises(cpu.CpuBackendError):
                cpu.CpuHookBackend(object(), fixture_only=value)

    def test_cold_conditions_have_all_sources_and_no_history_or_gt(self):
        _, monitor, backend = self.setup_backend()
        prepared = backend.prepare(0, None)
        self.assertTrue(prepared['fixture_only'])
        self.assertFalse(prepared['gt_used'])
        self.assertEqual(prepared['mel'].shape, (4, 34, 128))
        self.assertEqual(prepared['hubert'].shape, (4, 34, 1024))
        self.assertEqual(prepared['context'].shape, cpu.SHAPE)
        self.assertFalse(prepared['context'].any())
        self.assertFalse(prepared['mask'].any())
        self.assertTrue(np.array_equal(prepared['speaker'], np.arange(4, dtype=np.int32)))
        self.assertEqual(monitor.field_calls, 0)
        backend.close()

    def test_all_later_windows_keep_all192_history_bits_and_bank_unchanged(self):
        _, _, backend = self.setup_backend()
        prefix = np.arange(4 * 20 * 192, dtype=np.float32).reshape(4, 20, 192)
        bank_before = {name: value.tobytes() for name, value in backend.bank.items()}
        original = prefix.tobytes()
        for wi in range(1, 16):
            prepared = backend.prepare(wi, prefix)
            self.assertEqual(prepared['context'][:, :20].tobytes(), original)
            self.assertTrue(prepared['mask'][:, :20].all())
            self.assertFalse(prepared['mask'][:, 20:].any())
        self.assertEqual(prefix.tobytes(), original)
        self.assertEqual({name: value.tobytes() for name, value in backend.bank.items()}, bank_before)
        backend.close()

    def test_wrong_source_speaker_rejected_before_model_body(self):
        _, monitor, backend = self.setup_backend()
        backend.bank['speaker'][1, 4, 0] = 0
        with self.assertRaises(Exception) as failed_prepare:
            backend.prepare(4, np.zeros((4, 20, 192), dtype=np.float32))
        self.assertEqual((monitor.field_calls, backend.body_calls), (0, 0))
        with self.assertRaises(type(failed_prepare.exception)) as failed_cleanup:
            backend.close()
        self.assertIs(failed_cleanup.exception, failed_prepare.exception)
        self.assertEqual(backend.close_count, 1)
        self.assertTrue(backend.closed)
        self.assertNotIn(backend.hook.id, backend.model._forward_pre_hooks)

    def test_paired_seed_and_prepare_are_required_before_body(self):
        _, _, backend = self.setup_backend()
        with self.assertRaises(Exception):
            backend.seed(144123)
        prepared = backend.prepare(0, None)
        with self.assertRaises(cpu.CpuBackendError):
            backend.sample(50, prepared)
        with self.assertRaises(Exception):
            backend.seed(144124)
        self.assertEqual(backend.body_calls, 0)
        backend.close()

    def test_sample_uses_registered_hook_and_independent_exact_body_counts(self):
        _, monitor, backend = self.setup_backend()
        for steps, expected in ((50, 200), (25, 300), (50, 500)):
            prepared = backend.prepare(0, None)
            backend.seed(144123)
            value = backend.sample(steps, prepared)
            self.assertEqual(value.shape, cpu.SHAPE)
            self.assertEqual(value.dtype, np.float32)
            self.assertEqual((monitor.field_calls, backend.body_calls), (expected, expected))
            self.assertEqual(backend.cpu_body_calls, expected)
        backend.close()

    def test_step50_is_seed_deterministic_and_step25_can_differ(self):
        _, _, backend = self.setup_backend()
        outputs = []
        for steps in (50, 50, 25):
            prepared = backend.prepare(0, None)
            backend.seed(244123)
            outputs.append(backend.sample(steps, prepared))
        self.assertEqual(outputs[0].tobytes(), outputs[1].tobytes())
        self.assertNotEqual(outputs[0].tobytes(), outputs[2].tobytes())
        backend.close()

    def test_sample_preserves_own_history_bitwise_even_for_step25(self):
        _, _, backend = self.setup_backend()
        prefix = np.arange(4 * 20 * 192, dtype=np.float32).reshape(4, 20, 192)
        prefix[0, 0, 0] = np.float32(-0.0)
        for steps in (50, 25):
            prepared = backend.prepare(9, prefix)
            backend.seed(144132)
            result = backend.sample(steps, prepared)
            self.assertEqual(result[:, :20].tobytes(), prefix.tobytes())
        backend.close()

    def test_state_hash_covers_parameters_and_buffers_and_excludes_body_count(self):
        _, _, backend = self.setup_backend()
        initial = backend.state_hash()
        prepared = backend.prepare(0, None)
        backend.seed(144123)
        backend.sample(50, prepared)
        self.assertEqual(backend.state_hash(), initial)
        parameter = backend.model.named_cpu_parameters['field_scale']
        parameter.values[0] += 1
        self.assertNotEqual(backend.state_hash(), initial)
        parameter.values[0] -= 1
        self.assertEqual(backend.state_hash(), initial)
        backend.model.named_cpu_buffers['normalization_offset'][0] += 1
        self.assertNotEqual(backend.state_hash(), initial)
        backend.close()

    def test_training_gradients_and_updates_rejected_without_body_entry(self):
        for fault in ('training', 'requires_grad', 'grad', 'gradient_flag', 'updates'):
            with self.subTest(fault=fault):
                _, _, backend = self.setup_backend()
                parameter = next(iter(backend.model.parameters()))
                if fault == 'training': backend.model.training = True
                elif fault == 'requires_grad': parameter.requires_grad = True
                elif fault == 'grad': parameter.grad = [1.0]
                elif fault == 'gradient_flag': backend.gradients = True
                else: backend.optimizer_updates = 1
                with self.assertRaises(cpu.CpuBackendError):
                    backend.assert_readonly()
                self.assertEqual(backend.body_calls, 0)
                backend.close()

    def test_to_numpy_is_validated_independent_copy(self):
        _, _, backend = self.setup_backend()
        value = np.zeros(cpu.SHAPE, dtype=np.float32)
        copied = backend.to_numpy(value)
        copied[0, 0, 0] = 5
        self.assertEqual(value[0, 0, 0], 0)
        for invalid in (value.astype(np.float64), value[:, :1], np.full(cpu.SHAPE, np.nan, dtype=np.float32)):
            with self.assertRaises(cpu.CpuBackendError):
                backend.to_numpy(invalid)
        backend.close()

    def test_normal_close_removes_original_hook_once_and_allows_resource_check(self):
        _, monitor, backend = self.setup_backend()
        hook_id = backend.hook.id
        self.assertIn(hook_id, backend.model._forward_pre_hooks)
        backend.close()
        self.assertTrue(backend.closed)
        self.assertTrue(backend.model.closed)
        self.assertEqual(backend.close_count, 1)
        self.assertNotIn(hook_id, backend.model._forward_pre_hooks)
        monitor.check('cpu_test:after_legal_close')
        backend.close()
        self.assertEqual(backend.close_count, 1)

    def test_closed_backend_cannot_prepare_seed_sample_or_forward(self):
        _, monitor, backend = self.setup_backend()
        prepared = backend.prepare(0, None)
        backend.seed(144123)
        backend.close()
        actions = (lambda: backend.prepare(0, None), lambda: backend.seed(144123),
                   lambda: backend.sample(50, prepared), lambda: backend.model(),
                   monitor.before_forward)
        for action in actions:
            with self.assertRaises(Exception):
                action()
        self.assertEqual((monitor.field_calls, backend.body_calls), (0, 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
