"""Owned backend roots and single-attempt cleanup, with no admission issuer.

The fixture factory permits CPU protocol doubles only. Production callers
must obtain authority before constructing a model; cleanup itself must remain
available after that authority's budget expires. No reader here captures the
cold backend. Weak liveness reports Python reachability, never freed VRAM.
"""
from __future__ import annotations

import gc
import json
import sys
import weakref

SCHEMA = 'development_sampling_backend_cleanup_v1'
_FACTORY = object()
CORE_ROOTS = ('model', 'diffusion', 'mel', 'hubert', 'speaker', 'hook',
              'monitor', 'opt', 'torch', 'device')


class CleanupError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise CleanupError(message)


class DetachedCudaResources:
    """Independent reader retains the runtime/device/process, never a core."""
    __slots__ = ('torch', 'device', 'process')

    def __init__(self, torch, device, process):
        self.torch, self.device, self.process = torch, device, process

    def __call__(self):
        cuda = self.torch.cuda
        current = int(cuda.memory_allocated(self.device))
        reserved = int(cuda.memory_reserved(self.device))
        peak = int(cuda.max_memory_allocated(self.device))
        peak_reserved = int(cuda.max_memory_reserved(self.device))
        rss = int(self.process.memory_info().rss)
        require(0 <= current <= peak and 0 <= reserved <= peak_reserved
                and reserved >= current and peak_reserved >= peak and rss >= 0,
                'Current allocator observations must join retained high-water marks')
        return dict(cuda_allocated_bytes=peak, cuda_reserved_bytes=peak_reserved,
                    host_rss_bytes=rss)


class CleanupOwner:
    """Release only known owned roots; external references remain observable.

    Every stage is attempted once, including after an earlier error. The
    original Monitor owns the first exception object and its secondary facts.
    No callback restarts its clock or resets allocator high-water marks.
    """
    def __init__(self, core, monitor, *, prepared=None, bank=None, _key=None):
        require(_key is _FACTORY, 'Use an explicit typed factory')
        self.core, self.monitor = core, monitor
        self.prepared, self.bank = prepared, bank
        self.close_attempts = 0
        self.stages = []
        self.owned_refs_released = False
        self.operation_returned = False
        self._model_ref = weakref.ref(monitor.hook_model)
        self._handle_ref = weakref.ref(monitor.hook_handle)
        self._local_failures = []

    def _remember(self, error):
        self._local_failures.append(error)
        self.monitor.failure_facts(error)

    def _attempt(self, stage, operation):
        row = dict(stage=stage, returned=False)
        self.stages.append(row)
        try:
            operation()
            row['returned'] = True
        except BaseException as error:
            self._remember(error)

    def _detach_hook(self):
        # This entire frame must return before collecting model/cache roots.
        model, handle = self._model_ref(), self._handle_ref()
        if (getattr(self.core, 'model', None) is not model
                or getattr(self.core, 'hook', None) is not handle):
            self._remember(CleanupError('Owned core changed its original model/hook pair'))
        self._attempt('begin_monitor_cleanup', lambda: self.monitor.begin_cleanup(model, handle))
        self._attempt('remove_original_hook', handle.remove)
        self._attempt('detach_monitor_hook',
                      lambda: self.monitor.detach_removed_hook(model, handle))

    def _release_owned(self):
        prepared = self.prepared
        if prepared is not None:
            if type(prepared) is not dict:
                self._remember(CleanupError('Owned prepared envelope must be a dictionary'))
            else:
                # Each known container gets its own attempt; a damaged sibling
                # cannot prevent releasing the others or clearing the envelope.
                for name in ('kwargs', 'condition'):
                    def release_container(name=name):
                        item = prepared.get(name)
                        if item is not None:
                            require(type(item) is dict, 'Owned prepared tensor container must be a dictionary')
                            item.clear()
                    self._attempt('release_prepared_' + name, release_container)
                self._attempt('release_prepared_envelope', prepared.clear)
        self.prepared = self.bank = None
        core = self.core
        for name in CORE_ROOTS:
            if hasattr(core, name):
                self._attempt('release_core_' + name, lambda name=name: delattr(core, name))
        core.closed = True
        self.core = None
        self.owned_refs_released = not any(hasattr(core, name) for name in CORE_ROOTS)

    def close(self):
        require(self.close_attempts == 0, 'Owned cleanup cannot be retried')
        self.close_attempts = 1
        core = self.core
        # Keep only the independent runtime/device needed for allocator work.
        torch, device = getattr(core, 'torch', None), getattr(core, 'device', None)
        del core
        self._attempt('detach_registered_hook', self._detach_hook)
        self._attempt('release_owned_roots', self._release_owned)
        self._attempt('python_gc', gc.collect)
        if torch is not None and device is not None:
            self._attempt('cuda_empty_cache', torch.cuda.empty_cache)
            self._attempt('cuda_synchronize', lambda: torch.cuda.synchronize(device))
        self.operation_returned = not self._local_failures and self.owned_refs_released
        try:
            self.monitor.finish_cleanup(self.operation_returned)
        except BaseException as error:
            # finish may simply rethrow a prior sample failure. Its own
            # resource/integrity failure belongs to the Monitor receipt.
            self.monitor.failure_facts(error)
            original = self.monitor.primary_failure
            original.backend_cleanup_receipt = self.receipt()
            raise original
        return self.receipt()

    def receipt(self):
        return dict(schema=SCHEMA, close_attempts=self.close_attempts,
            stages=[dict(row) for row in self.stages],
            operation_returned=self.operation_returned,
            owned_refs_released=self.owned_refs_released,
            monitor_hook_roots_detached=self.monitor.hook_refs_detached,
            original_model_weak_alive=None if self._model_ref is None else self._model_ref() is not None,
            cuda_reclamation_verified=False, external_tensor_references_verified=False,
            native_process_cleanup_verified=False, fixture_only=self.monitor.fixture_only,
            gpu_capability_issued=False, optimizer_updates=0,
            local_cleanup_failure_count=len(self._local_failures))


def create_fixture_cleanup_owner(core, monitor, *, prepared=None, bank=None):
    from assets.development_sampling_live_monitor_v3 import Monitor
    require(type(getattr(core, 'fixture_only', None)) is bool and core.fixture_only is True
            and type(monitor) is Monitor and monitor.fixture_only is True,
            'Explicit CPU core and canonical fixture Monitor required')
    require(core.model is monitor.hook_model and core.hook is monitor.hook_handle
            and core.monitor is monitor,
            'Original CPU model/hook pair must be joined before cleanup')
    return CleanupOwner(core, monitor, prepared=prepared, bank=bank, _key=_FACTORY)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        owned_cleanup_implemented=True, actual_ready=False,
        model_calls=0, native_calls=0, gpu_capability_issued=False,
        cuda_reclamation_verified=False, optimizer_updates=0)


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
