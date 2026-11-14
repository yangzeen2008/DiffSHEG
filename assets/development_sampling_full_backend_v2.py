"""Full-window backend with owned cleanup; the real issuer remains pending.

Import/default CLI is standard-library metadata only. The concrete v3 gate
precedes material work, framework imports, device queries and all callbacks.
CPU tests exercise cleanup through the separate explicit fixture factory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from assets import development_sampling_full_backend_v1 as frozen
from assets import development_sampling_backend_cleanup_v1 as cleanup

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_full_backend_v2'


class _InitializationMonitor:
    """Intercept the frozen initializer's core-capturing resource closure."""
    def __init__(self, monitor, core):
        self.monitor, self.core = monitor, core

    def __getattr__(self, name):
        return getattr(self.monitor, name)

    @property
    def resource_reader(self):
        return self.monitor.resource_reader

    @resource_reader.setter
    def resource_reader(self, unused_core_closure):
        # This occurs in the source-bound cold initializer, before model
        # construction. Retain an independent current process, never the core.
        import psutil
        process = self.monitor.action('full_independent_resource_process',
                                      lambda: psutil.Process(os.getpid()))
        self.monitor.resource_reader = cleanup.DetachedCudaResources(
            self.core.torch, self.core.device, process)


class _FullTorchBackend(frozen._FullTorchBackend):
    def __init__(self, core, permission, bank, monitor, *, root):
        self.core, self.monitor, self.bank = core, monitor, bank
        self.wi, self.closed, self._active_prepared = None, False, None
        self.cleanup_owner = None
        core.initialize(permission, bank, _InitializationMonitor(monitor, core), root=root)
        monitor.bind_registered_model_hook(core.model, core.hook)
        self.torch = core.torch
        self.cleanup_owner = cleanup.CleanupOwner(core, monitor, bank=bank, _key=cleanup._FACTORY)

    def prepare(self, wi, prefix):
        frozen.require(not self.closed, 'Cannot prepare a closed backend')
        self._active_prepared = super().prepare(wi, prefix)
        self.cleanup_owner.prepared = self._active_prepared
        return self._active_prepared

    def close(self):
        frozen.require(not self.closed, 'Full backend cleanup may be attempted only once')
        self.closed = True
        try:
            return self.cleanup_owner.close()
        finally:
            self.core = self.bank = self.torch = self._active_prepared = None
            self.wi = None


def _construction_cleanup(core):
    """Best effort for an initializer that failed before original hook binding.

    No successful Monitor cleanup or full job is certified on this path.
    Known core roots are removed even when hook removal or cache work fails.
    Tracebacks and callers may retain other tensors until worker exit.
    """
    failures = []
    torch, device = getattr(core, 'torch', None), getattr(core, 'device', None)
    def attempt(operation):
        try:
            operation()
        except BaseException as error:
            failures.append(error)
    if getattr(core, 'hook', None) is not None:
        attempt(core.hook.remove)
    for name in cleanup.CORE_ROOTS:
        if hasattr(core, name):
            attempt(lambda name=name: delattr(core, name))
    core.closed = True
    attempt(cleanup.gc.collect)
    if torch is not None and device is not None:
        attempt(torch.cuda.empty_cache)
        attempt(lambda: torch.cuda.synchronize(device))
    return failures


def _cleanup_failed_initialization(backend, core, monitor, bank, failure):
    monitor.failure_facts(failure)
    # bind's final resource check can fail after storing its original pair.
    if (getattr(backend, 'cleanup_owner', None) is None
            and monitor.hook_model is not None and monitor.hook_handle is not None):
        backend.cleanup_owner = cleanup.CleanupOwner(core, monitor, bank=bank, _key=cleanup._FACTORY)
    if getattr(backend, 'cleanup_owner', None) is not None:
        try:
            backend.close()
        except BaseException as secondary:
            monitor.failure_facts(secondary)
    else:
        for secondary in _construction_cleanup(core):
            monitor.failure_facts(secondary)
        backend.closed = True
        backend.core = backend.bank = backend.torch = backend._active_prepared = None
        backend.wi = None
    failure.full_backend_cleanup_receipt = (
        backend.cleanup_owner.receipt() if getattr(backend, 'cleanup_owner', None) is not None
        else dict(status='INITIALIZER_FAILED_KNOWN_CORE_ROOTS_RELEASE_ATTEMPTED',
                  monitor_cleanup_certified=False, cuda_reclamation_verified=False))


def build_real_backend(capability, bank, monitor, *, root=ROOT):
    from assets import development_sampling_job_admission_v3 as admission
    permission = admission.require_job_capability(capability)
    # A substituted returning-True/dict gate still cannot issue a typed token.
    frozen.require(type(capability) is admission.JobAdmissionCapability
                   and type(permission) is dict, 'Concrete registered full Job capability required')
    from assets.development_sampling_live_monitor_v3 import Monitor
    frozen.require(type(monitor) is Monitor and monitor.fixture_only is False,
                   'Canonical admitted full live Monitor required')
    from assets import probe_development_sampling_source_cost_v7 as cold
    root = Path(root)
    cold.verify_model_material(permission['material'], root=root,
        check=lambda: monitor.check('full_material:before'))
    core = cold.TorchColdBackend()
    backend = object.__new__(_FullTorchBackend)
    try:
        backend.__init__(core, permission, bank, monitor, root=root)
        cold.verify_model_material(permission['material'], root=root,
            check=lambda: monitor.check('full_material:after'))
        return backend
    except BaseException as failure:
        _cleanup_failed_initialization(backend, core, monitor, bank, failure)
        raise


def describe():
    return dict(schema=SCHEMA, status='OWNED_BACKEND_CLEANUP_PREPARED_REAL_ISSUER_PENDING',
        owned_cleanup_implemented=True, independent_resource_reader_implemented=True,
        real_execution_connected=False, execution_ready=False, model_calls=0,
        gpu_capability_issued=False, optimizer_updates=0, cuda_reclamation_verified=False,
        default_torch_import=False, default_numpy_import=False)


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
