"""CPU protocol doubles for real-factory refusal and adapter ownership."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_backend_v2 as full
from assets import development_sampling_backend_cleanup_v1 as cleanup
from assets import development_sampling_job_admission_v3 as admission
from assets.development_sampling_live_monitor_v3 import Monitor
from tests.regression.development_sampling_live_monitor_v1_checks import Clock, CpuModel, Resources
from tests.regression.development_sampling_backend_cleanup_v1_checks import FakeCuda, FakeProcess, Token


class FullBackendChecks(unittest.TestCase):
    def setup_adapter(self, *, after_bind_failure=None):
        clock, resources, events = Clock(), Resources(), []
        monitor = Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                          resource_reader=resources, host_rss_reader=lambda: 32 << 20)
        cuda = FakeCuda(events)
        class CpuCore:
            fixture_only = True
            def initialize(self, permission, bank, proxy, *, root):
                self.monitor = proxy
                self.torch, self.device = SimpleNamespace(cuda=cuda), 'cuda:fixture'
                proxy.resource_reader = lambda: self
                self.model = CpuModel()
                self.hook = self.model.register_forward_pre_hook(proxy.before_forward)
                cuda.model_ref = weakref.ref(self.model)
                self.diffusion, self.mel, self.hubert, self.speaker, self.opt = (Token() for _ in range(5))
        core, backend = CpuCore(), object.__new__(full._FullTorchBackend)
        if after_bind_failure is not None:
            original_check = monitor.check
            def checked(stage=None):
                if stage == 'hook_bind:after':
                    raise after_bind_failure
                return original_check(stage)
            monitor.check = checked
        with mock.patch.dict(sys.modules, {'psutil': SimpleNamespace(Process=lambda pid: FakeProcess())}):
            try:
                backend.__init__(core, {}, {}, monitor, root=ROOT)
            except BaseException as error:
                self.assertIs(error, after_bind_failure)
                full._cleanup_failed_initialization(backend, core, monitor, {}, error)
        return backend, core, monitor, cuda, events

    def test_real_factory_refuses_all_candidate_labels_before_callbacks(self):
        reader = mock.Mock(side_effect=AssertionError('No caller callback'))
        for candidate in (None, True, False, {}, {'actual_ready': True}, object()):
            with self.subTest(candidate=type(candidate).__name__):
                with self.assertRaises(admission.AdmissionError):
                    full.build_real_backend(candidate, reader, reader)
        reader.assert_not_called()

    def test_returning_true_or_dictionary_gate_cannot_make_typed_authority(self):
        original = builtins.__import__
        def checked(name, *args, **kwargs):
            if 'source_cost' in name or name.split('.')[0] in ('torch', 'numpy', 'psutil', 'subprocess'):
                raise AssertionError('Authority must precede heavy import')
            return original(name, *args, **kwargs)
        for result in (True, {}, {'identity': {}, 'material': {}}):
            with self.subTest(result=result), mock.patch.object(admission, 'require_job_capability', return_value=result), \
                 mock.patch.object(builtins, '__import__', side_effect=checked):
                with self.assertRaises(full.frozen.BackendError):
                    full.build_real_backend(object(), {}, object())

    def test_default_import_and_cli_have_no_framework_or_file_work(self):
        source = (ROOT/'assets/development_sampling_full_backend_v2.py').read_bytes()
        original = builtins.__import__
        def checked(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'psutil', 'ctypes', 'subprocess', 'models', 'datasets', 'paramiko'):
                raise AssertionError('Forbidden default import')
            return original(name, *args, **kwargs)
        namespace = {'__name__': 'cpu_source_import'}
        output = io.StringIO()
        with mock.patch.object(builtins, '__import__', side_effect=checked), \
             mock.patch.object(builtins, 'open', side_effect=AssertionError('No IO')), \
             contextlib.redirect_stdout(output):
            exec(compile(source, '<full backend v2>', 'exec'), namespace)
            self.assertEqual(namespace['main']([]), 0)
            self.assertEqual(namespace['main'](['--unknown']), 2)
        self.assertFalse(json.loads(output.getvalue())['execution_ready'])

    def test_initializer_intercepts_core_closure_without_retaining_core(self):
        clock, resources = Clock(), Resources()
        monitor = Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                          resource_reader=resources, host_rss_reader=lambda: 0)
        core = SimpleNamespace(torch=object(), device='CPU_PROTOCOL_ONLY')
        process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0))
        fake_module = SimpleNamespace(Process=mock.Mock(return_value=process))
        proxy = full._InitializationMonitor(monitor, core)
        with mock.patch.dict(sys.modules, {'psutil': fake_module}):
            proxy.resource_reader = lambda: core
        self.assertIs(type(monitor.resource_reader), cleanup.DetachedCudaResources)
        self.assertIs(monitor.resource_reader.process, process)
        self.assertFalse(hasattr(monitor.resource_reader, 'core'))
        fake_module.Process.assert_called_once()

    def test_unregistered_initializer_failure_still_releases_after_hook_error(self):
        first, cache_failure = RuntimeError('remove'), RuntimeError('cache')
        events = []
        def remove():
            events.append('remove')
            raise first
        def cache():
            events.append('cache')
            raise cache_failure
        cuda = SimpleNamespace(empty_cache=cache, synchronize=lambda device: events.append('sync'))
        core = SimpleNamespace(model=CpuModel(), hook=SimpleNamespace(remove=remove),
            diffusion=object(), mel=object(), hubert=object(), speaker=object(), monitor=object(),
            torch=SimpleNamespace(cuda=cuda), device='CPU_PROTOCOL_ONLY', opt=object())
        model_ref = weakref.ref(core.model)
        with mock.patch.object(cleanup.gc, 'collect', side_effect=lambda: events.append('gc')):
            failures = full._construction_cleanup(core)
        self.assertEqual(events, ['remove', 'gc', 'cache', 'sync'])
        self.assertEqual(failures, [first, cache_failure])
        self.assertTrue(core.closed)
        self.assertFalse(any(hasattr(core, name) for name in cleanup.CORE_ROOTS))
        self.assertIsNone(model_ref())

    def test_normal_full_adapter_owns_prepared_and_releases_its_roots(self):
        backend, core, monitor, cuda, _ = self.setup_adapter()
        prepared = dict(condition={'gt': Token()}, kwargs={'audio_emb': Token()})
        refs = [weakref.ref(prepared['condition']['gt']), weakref.ref(prepared['kwargs']['audio_emb'])]
        with mock.patch.object(full.frozen._FullTorchBackend, 'prepare', return_value=prepared):
            self.assertIs(backend.prepare(0, None), prepared)
        backend.close()
        self.assertFalse(cuda.model_alive_at_cache)
        self.assertEqual(prepared, {})
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertTrue(all(getattr(backend, name) is None for name in ('core', 'bank', 'torch', '_active_prepared')))
        self.assertEqual(monitor.backend_lifecycle, 'CLOSED')
        with self.assertRaises(full.frozen.BackendError):
            backend.close()

    def test_hook_bind_after_check_failure_still_detaches_monitor_roots(self):
        original = OSError('bind after resource check')
        backend, core, monitor, cuda, _ = self.setup_adapter(after_bind_failure=original)
        self.assertIs(monitor.primary_failure, original)
        self.assertTrue(monitor.hook_refs_detached)
        self.assertEqual(monitor.cleanup_attempts, 1)
        self.assertTrue(all(getattr(monitor, name) is None for name in ('hook_model', 'hook_handle', '_hook_dict', '_hook_callback')))
        self.assertFalse(any(hasattr(core, name) for name in cleanup.CORE_ROOTS))
        self.assertTrue(backend.closed)
        self.assertEqual(original.full_backend_cleanup_receipt['close_attempts'], 1)
        self.assertFalse(original.full_backend_cleanup_receipt['cuda_reclamation_verified'])

    def test_unbound_failure_helper_does_not_certify_monitor_cleanup(self):
        clock = Clock()
        monitor = Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
                          resource_reader=Resources(), host_rss_reader=lambda: 0)
        backend = object.__new__(full._FullTorchBackend)
        core = SimpleNamespace(model=CpuModel(), hook=None, torch=None, device=None)
        original = ValueError('before bind')
        full._cleanup_failed_initialization(backend, core, monitor, {}, original)
        self.assertIs(monitor.primary_failure, original)
        self.assertFalse(original.full_backend_cleanup_receipt['monitor_cleanup_certified'])
        self.assertEqual(monitor.cleanup_attempts, 0)
        self.assertIsNone(backend.core)


if __name__ == '__main__':
    unittest.main()
