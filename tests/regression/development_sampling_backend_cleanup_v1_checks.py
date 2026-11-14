"""Synthetic cleanup ownership controls; no Torch, CUDA or native execution.

Weak references observe Python object ownership only. Fake allocator calls do
not prove CUDA reclamation, and every receipt must retain that distinction.
"""
import builtins
import contextlib
import gc
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_backend_cleanup_v1 as cleanup
from assets import development_sampling_live_monitor_v2 as old_live
from assets import development_sampling_live_monitor_v3 as live
from tests.regression.development_sampling_live_monitor_v1_checks import Clock, CpuModel, Resources


class Token:
    pass


class FakeCuda:
    def __init__(self, events):
        self.events = events
        self.failures = {}
        self.current_allocated = 11
        self.current_reserved = 31
        self.peak_allocated = 21
        self.peak_reserved = 41
        self.model_ref = None
        self.model_alive_at_cache = None
        self.model_alive_at_sync = None

    def memory_allocated(self, device):
        self.events.append(('memory_allocated', device))
        return self.current_allocated

    def memory_reserved(self, device):
        self.events.append(('memory_reserved', device))
        return self.current_reserved

    def max_memory_allocated(self, device):
        self.events.append(('max_memory_allocated', device))
        return self.peak_allocated

    def max_memory_reserved(self, device):
        self.events.append(('max_memory_reserved', device))
        return self.peak_reserved

    def empty_cache(self):
        self.events.append('empty_cache')
        if self.model_ref is not None:
            self.model_alive_at_cache = self.model_ref() is not None
        if 'empty_cache' in self.failures:
            raise self.failures['empty_cache']

    def synchronize(self, device):
        self.events.append(('synchronize', device))
        if self.model_ref is not None:
            self.model_alive_at_sync = self.model_ref() is not None
        if 'synchronize' in self.failures:
            raise self.failures['synchronize']


class FakeProcess:
    def __init__(self):
        self.rss = 12345
        self.calls = 0

    def memory_info(self):
        self.calls += 1
        return SimpleNamespace(rss=self.rss)


class CleanupOwnershipChecks(unittest.TestCase):
    def setup_owner(self, *, prepared=None, bank=None):
        clock, resources, events = Clock(), Resources(), []
        monitor = live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            resource_reader=resources, host_rss_reader=lambda: 32 << 20)
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        original_remove = hook.remove

        def remove():
            events.append('remove')
            return original_remove()

        hook.remove = remove
        cuda = FakeCuda(events)
        cuda.model_ref = weakref.ref(model)
        core = SimpleNamespace(fixture_only=True, model=model, diffusion=Token(),
            mel=Token(), hubert=Token(), speaker=Token(), hook=hook, monitor=monitor,
            opt=Token(), torch=SimpleNamespace(cuda=cuda), device='cuda:fixture')
        owner = cleanup.create_fixture_cleanup_owner(core, monitor, prepared=prepared, bank=bank)
        # This helper's frame is gone before close, so it cannot itself keep the
        # original model alive during the allocator checks.
        return clock, monitor, core, owner, cuda, events

    def close_with_gc_observation(self, owner, events, *, failure=None):
        real_collect = gc.collect

        def collect():
            events.append('gc.collect')
            if failure is not None:
                raise failure
            return real_collect()

        with mock.patch.object(cleanup.gc, 'collect', side_effect=collect):
            return owner.close()

    def assert_release_receipt(self, owner, *, model_alive):
        receipt = owner.receipt()
        self.assertIs(receipt['owned_refs_released'], True)
        self.assertIs(receipt['original_model_weak_alive'], model_alive)
        self.assertEqual(receipt['close_attempts'], 1)
        self.assertIs(receipt['cuda_reclamation_verified'], False)
        self.assertIsInstance(receipt['stages'], list)
        self.assertTrue(receipt['stages'])
        return receipt

    def assert_all_reclamation_attempts(self, events):
        self.assertEqual(events.count('remove'), 1)
        self.assertEqual(events.count('gc.collect'), 1)
        self.assertEqual(events.count('empty_cache'), 1)
        self.assertEqual(events.count(('synchronize', 'cuda:fixture')), 1)
        self.assertLess(events.index('remove'), events.index('gc.collect'))
        self.assertLess(events.index('gc.collect'), events.index('empty_cache'))
        self.assertLess(events.index('empty_cache'), events.index(('synchronize', 'cuda:fixture')))

    def test_owned_model_is_dead_before_allocator_cleanup(self):
        _, monitor, core, owner, cuda, events = self.setup_owner()
        self.close_with_gc_observation(owner, events)
        self.assertFalse(cuda.model_alive_at_cache)
        self.assertFalse(cuda.model_alive_at_sync)
        self.assert_release_receipt(owner, model_alive=False)
        self.assert_all_reclamation_attempts(events)
        for name in ('model', 'diffusion', 'mel', 'hubert', 'speaker', 'hook',
                     'monitor', 'opt', 'torch', 'device'):
            self.assertIsNone(getattr(core, name, None), name)
        self.assertFalse(monitor.receipt()['forwards_allowed'])

    def test_external_model_owner_is_reported_alive(self):
        _, _, core, owner, cuda, events = self.setup_owner()
        external_model = core.model
        self.close_with_gc_observation(owner, events)
        self.assertIs(cuda.model_ref(), external_model)
        self.assertTrue(cuda.model_alive_at_cache)
        self.assertTrue(cuda.model_alive_at_sync)
        self.assert_release_receipt(owner, model_alive=True)

    def test_both_prepared_dicts_clear_their_tensor_roots(self):
        condition, kwargs = {'gt': Token(), 'outpainting_mask': Token()}, {
            'audio_emb': Token(), 'add_cond': {'pretrain_aud_feat': Token()}}
        refs = [weakref.ref(condition['gt']), weakref.ref(condition['outpainting_mask']),
                weakref.ref(kwargs['audio_emb']), weakref.ref(kwargs['add_cond']['pretrain_aud_feat'])]
        prepared = dict(condition=condition, kwargs=kwargs)
        _, _, _, owner, _, events = self.setup_owner(prepared=prepared)
        self.close_with_gc_observation(owner, events)
        self.assertEqual(condition, {})
        self.assertEqual(kwargs, {})
        self.assertTrue(all(ref() is None for ref in refs))
        self.assert_release_receipt(owner, model_alive=False)

    def test_bank_root_is_released_without_mutating_callers_bank(self):
        value = Token()
        value_ref = weakref.ref(value)
        bank = {'mel': value}
        _, _, _, owner, _, events = self.setup_owner(bank=bank)
        self.close_with_gc_observation(owner, events)
        self.assertIs(bank['mel'], value)
        del value, bank
        self.assertIsNone(value_ref())
        self.assert_release_receipt(owner, model_alive=False)

    def test_detached_reader_does_not_capture_core(self):
        events = []
        core = Token()
        core.torch = SimpleNamespace(cuda=FakeCuda(events))
        core.device = 'cuda:fixture'
        process = FakeProcess()
        core_ref = weakref.ref(core)
        reader = cleanup.DetachedCudaResources(core.torch, core.device, process)
        del core
        gc.collect()
        self.assertIsNone(core_ref())
        value = reader()
        self.assertEqual(value, dict(cuda_allocated_bytes=21, cuda_reserved_bytes=41,
                                     host_rss_bytes=12345))
        self.assertEqual(process.calls, 1)
        self.assertEqual(events, [('memory_allocated', 'cuda:fixture'),
            ('memory_reserved', 'cuda:fixture'), ('max_memory_allocated', 'cuda:fixture'),
            ('max_memory_reserved', 'cuda:fixture')])

    def test_detached_reader_retains_native_allocator_highwater(self):
        cuda, process = FakeCuda([]), FakeProcess()
        reader = cleanup.DetachedCudaResources(SimpleNamespace(cuda=cuda), 'cuda:fixture', process)
        first = reader()
        cuda.current_allocated = cuda.current_reserved = 0
        process.rss = 7
        second = reader()
        self.assertEqual(first['cuda_allocated_bytes'], second['cuda_allocated_bytes'])
        self.assertEqual(second['cuda_reserved_bytes'], 41)
        self.assertEqual(second['host_rss_bytes'], 7)

    def test_cleanup_can_only_be_attempted_once(self):
        _, _, _, owner, _, events = self.setup_owner()
        self.close_with_gc_observation(owner, events)
        first_events = list(events)
        with self.assertRaises(Exception):
            owner.close()
        self.assertEqual(events, first_events)
        self.assertEqual(owner.receipt()['close_attempts'], 1)

    def test_existing_first_error_identity_survives_successful_cleanup(self):
        _, monitor, _, owner, cuda, events = self.setup_owner()
        primary = ValueError('existing sample failure')
        monitor.failure_facts(primary)
        with self.assertRaises(ValueError) as caught:
            self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, primary)
        self.assertIs(monitor.primary_failure, primary)
        self.assert_all_reclamation_attempts(events)
        self.assertFalse(cuda.model_alive_at_cache)
        self.assert_release_receipt(owner, model_alive=False)

    def test_remove_failure_still_attempts_gc_cache_and_sync(self):
        _, monitor, core, owner, _, events = self.setup_owner()
        first = OSError('original remove failure')

        def remove():
            events.append('remove')
            raise first

        core.hook.remove = remove
        with self.assertRaises(OSError) as caught:
            self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, first)
        self.assertIs(monitor.primary_failure, first)
        self.assert_all_reclamation_attempts(events)
        self.assertIs(owner.receipt()['cuda_reclamation_verified'], False)

    def test_gc_failure_still_attempts_cache_and_sync(self):
        _, monitor, _, owner, _, events = self.setup_owner()
        first = OSError('gc failure')
        with self.assertRaises(OSError) as caught:
            self.close_with_gc_observation(owner, events, failure=first)
        self.assertIs(caught.exception, first)
        self.assertIs(monitor.primary_failure, first)
        self.assert_all_reclamation_attempts(events)

    def test_cache_failure_still_attempts_sync(self):
        _, monitor, _, owner, cuda, events = self.setup_owner()
        first = OSError('cache failure')
        cuda.failures['empty_cache'] = first
        with self.assertRaises(OSError) as caught:
            self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, first)
        self.assertIs(monitor.primary_failure, first)
        self.assert_all_reclamation_attempts(events)

    def test_sync_failure_preserves_original_object(self):
        _, monitor, _, owner, cuda, events = self.setup_owner()
        first = OSError('sync failure')
        cuda.failures['synchronize'] = first
        with self.assertRaises(OSError) as caught:
            self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, first)
        self.assertIs(monitor.primary_failure, first)
        self.assert_all_reclamation_attempts(events)

    def test_all_secondary_cleanup_errors_attach_to_original_failure(self):
        _, monitor, core, owner, cuda, events = self.setup_owner()
        primary, remove_error = ValueError('sample first'), OSError('remove second')
        gc_error, cache_error, sync_error = OSError('gc third'), OSError('cache fourth'), OSError('sync fifth')
        monitor.failure_facts(primary)

        def remove():
            events.append('remove')
            raise remove_error

        core.hook.remove = remove
        cuda.failures.update(empty_cache=cache_error, synchronize=sync_error)
        with self.assertRaises(ValueError) as caught:
            self.close_with_gc_observation(owner, events, failure=gc_error)
        self.assertIs(caught.exception, primary)
        errors = primary.job_monitor_secondary_failures
        for expected in (remove_error, gc_error, cache_error, sync_error):
            self.assertTrue(any(error is expected for error in errors))
        self.assertLess(errors.index(gc_error), errors.index(cache_error))
        self.assertLess(errors.index(cache_error), errors.index(sync_error))
        self.assert_all_reclamation_attempts(events)

    def test_replaced_core_pair_still_cleans_original_monitor_pair(self):
        _, monitor, core, owner, _, events = self.setup_owner()
        original_model, original_hook = core.model, core.hook
        replacement_model = CpuModel()
        replacement_hook = replacement_model.register_forward_pre_hook(lambda *args: None)
        core.model, core.hook = replacement_model, replacement_hook
        with mock.patch.object(monitor, 'begin_cleanup', wraps=monitor.begin_cleanup) as begin, \
             mock.patch.object(monitor, 'detach_removed_hook', wraps=monitor.detach_removed_hook) as detach:
            with self.assertRaises(cleanup.CleanupError) as caught:
                self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, monitor.primary_failure)
        begin.assert_called_once_with(original_model, original_hook)
        detach.assert_called_once_with(original_model, original_hook)
        self.assertNotIn(original_hook.id, original_model._forward_pre_hooks)
        self.assertIn(replacement_hook.id, replacement_model._forward_pre_hooks)
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assert_all_reclamation_attempts(events)
        self.assertIs(owner.receipt()['owned_refs_released'], True)

    def test_begin_error_survives_finalize_error_and_later_cleanup_runs(self):
        _, monitor, _, owner, _, events = self.setup_owner()
        original = OSError('begin cleanup original failure')
        with mock.patch.object(monitor, 'begin_cleanup', side_effect=original) as begin, \
             mock.patch.object(monitor, 'finish_cleanup', wraps=monitor.finish_cleanup) as finish:
            with self.assertRaises(OSError) as caught:
                self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, original)
        self.assertIs(monitor.primary_failure, original)
        begin.assert_called_once()
        finish.assert_called_once()
        self.assertTrue(original.job_monitor_secondary_failures)
        self.assertNotEqual(monitor.backend_lifecycle, 'CLOSED')
        self.assert_all_reclamation_attempts(events)
        self.assertIs(owner.receipt()['owned_refs_released'], True)
        self.assertIs(owner.receipt()['cuda_reclamation_verified'], False)

    def test_malformed_kwargs_still_clears_condition_and_prepared_envelope(self):
        condition = {'gt': Token()}
        tensor_ref = weakref.ref(condition['gt'])
        prepared = {'condition': condition, 'kwargs': object()}
        _, monitor, _, owner, _, events = self.setup_owner(prepared=prepared)
        with self.assertRaises(cleanup.CleanupError) as caught:
            self.close_with_gc_observation(owner, events)
        self.assertIs(caught.exception, monitor.primary_failure)
        self.assertIn('dictionary', str(caught.exception))
        self.assertEqual(condition, {})
        self.assertEqual(prepared, {})
        self.assertIsNone(tensor_ref())
        self.assertEqual(monitor.backend_lifecycle, 'CLEANUP_FAILED')
        self.assert_all_reclamation_attempts(events)
        self.assertIs(owner.receipt()['owned_refs_released'], True)

    def test_nonfixture_core_rejected_without_starting_cleanup(self):
        _, monitor, core, _, _, events = self.setup_owner()
        core.fixture_only = False
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(events, [])
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_truthy_scope_is_not_fixture_authority(self):
        _, monitor, core, _, _, events = self.setup_owner()
        core.fixture_only = 1
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(events, [])
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_wrong_original_model_rejected_before_cleanup(self):
        _, monitor, core, _, _, events = self.setup_owner()
        core.model = CpuModel()
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(events, [])
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_wrong_original_hook_rejected_before_cleanup(self):
        _, monitor, core, _, _, events = self.setup_owner()
        core.hook = CpuModel().register_forward_pre_hook(lambda *args: None)
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(events, [])
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_different_core_monitor_rejected_before_cleanup(self):
        _, monitor, core, _, _, events = self.setup_owner()
        core.monitor = object()
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(events, [])
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_old_strong_reference_monitor_rejected(self):
        clock, resources = Clock(), Resources()
        monitor = old_live.Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
            resource_reader=resources, host_rss_reader=lambda: 0)
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        core = SimpleNamespace(fixture_only=True, model=model, hook=hook, monitor=monitor,
            torch=SimpleNamespace(cuda=FakeCuda([])), device='cuda:fixture')
        with self.assertRaises(Exception):
            cleanup.create_fixture_cleanup_owner(core, monitor)
        self.assertEqual(monitor.cleanup_attempts, 0)

    def test_default_description_avoids_io_and_heavy_imports(self):
        source = (ROOT / 'assets/development_sampling_backend_cleanup_v1.py').read_bytes()
        original_import = builtins.__import__

        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'psutil', 'ctypes', 'subprocess', 'paramiko'):
                raise AssertionError('unexpected default import ' + name)
            return original_import(name, *args, **kwargs)

        output, namespace = io.StringIO(), {'__name__': 'cleanup_import_control'}
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
             mock.patch.object(builtins, 'open', side_effect=AssertionError('unexpected default IO')), \
             contextlib.redirect_stdout(output):
            exec(compile(source, '<cleanup source>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertIs(json.loads(output.getvalue())['actual_ready'], False)


if __name__ == '__main__':
    unittest.main()
