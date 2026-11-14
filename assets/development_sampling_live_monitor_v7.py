"""Actual native resource observations without model or GPU admission.

Construction consumes one canonical live native session. The clock, Job RSS,
STOP path, original owner and fixed caps come from that registered native
observer; callers cannot supply replacement readers. This is an independent
actual constructor, never a fixture Monitor with its provenance changed.

Frozen v3 resource checks, export accounting and hook lifecycle code remain
inherited. The model entry and model cleanup interfaces below reject before
any action in this resource-only scope. Native session/Job cleanup belongs to
the original worker/parent and does not depend on this Monitor remaining live.
Import and describe perform no native, model, device or file operations.
The process's trusted module globals are outside this interface's substitution
protection; this is not a Python sandbox against hostile monkeypatching.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys
import weakref

from assets import development_sampling_live_monitor_v3 as frozen
from assets import development_sampling_qpc_contract_v1 as qpc

SCHEMA = 'development_sampling_live_monitor_v7'
ROOT = Path(__file__).absolute().parents[1]
CAPS = dict(frozen.frozen.frozen.CAPS)
PARENT_SEAL_RESERVATION_BYTES = frozen.frozen.frozen.PARENT_SEAL_RESERVATION_BYTES
MonitorError = frozen.MonitorError
ResourceStop = frozen.ResourceStop
require = frozen.require
_MONITORS = weakref.WeakKeyDictionary()


class Monitor(frozen.Monitor):
    """Consume the one worker entry here, with the original full900 clock.

    Callers must not preconsume the worker entry or retry construction. A
    parent session is rejected by pure registry facts before entry is spent.
    """

    def __init__(self, session):
        require(type(self) is Monitor, 'Exact canonical native Monitor constructor required')
        from assets import development_sampling_live_native_session_v4 as native
        require(native.receipt_session(session)['role'] == 'WORKER',
                'Actual worker native session required before its entry is consumed')
        observer = native.consume_session(session)
        require(native.require_session(session) is observer,
                'Canonical consumed native session and stable observer required')
        descriptor = observer.descriptor
        qpc.validate_descriptor(descriptor)
        require(observer.root == ROOT and observer.caps == CAPS
                and descriptor['wall_seconds'] == CAPS['wall_seconds'],
                'Canonical current root and original full native caps required')
        self._native_session = session
        self._native_observer = observer
        self._native_module = native
        self.owner = dict(pid=descriptor['owner_pid'], create_time=descriptor['owner_create_time'])
        self._descriptor = copy.deepcopy(descriptor)
        self._diagnostic_wall_seconds = CAPS['wall_seconds']
        self._diagnostic_deadline_tick = descriptor['owner_deadline_tick']
        self._diagnostic_rss_bytes = CAPS['host_rss_bytes']
        self._qpc = qpc
        self._last_tick = descriptor['owner_start_tick']
        self.last_sample = None
        self.last_observed_sample = None
        self.last_stop_observation = None
        self.field_calls = 0
        self.before_forward_calls = 0
        self.raw_export_bytes = PARENT_SEAL_RESERVATION_BYTES
        self.parent_seal_reservation_bytes = PARENT_SEAL_RESERVATION_BYTES
        self.peaks = dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        self.last_resources = None
        self.stage = 'prepared'
        self.check_count = 0
        self.guard_event_count = 0
        self._event_hash = hashlib.sha256()
        self.critical_guard_events = []
        self.hook_model = self.hook_handle = self._hook_dict = self._hook_callback = None
        self._hook_id = None
        self.primary_failure = None
        self._secondary_errors = []
        self.backend_lifecycle = 'ACTIVE'
        self.cleanup_attempts = 0
        self.cleanup_operation_returned = False
        self.original_hook_removed = False
        self._model_weak = self._handle_weak = None
        self._original_dict_id = None
        self.hook_refs_detached = self._detach_attempted = False
        self._cleanup_integrity_ok = True
        self._cleanup_finished = False
        # The explicit frozen clock load happens only after native admission.
        # Its Guard keeps the original owner start and deadline, without renewal.
        sample_reader, stop_reader = self._checked_sample, self._checked_stop
        self.guard = qpc.clock_module(root=ROOT).Guard(descriptor,
            sample_reader=sample_reader, owned_stop_reader=stop_reader)
        _MONITORS[self] = (session, observer, self.guard, copy.deepcopy(descriptor),
                           native, sample_reader, stop_reader)
        self.check('native_resource_monitor_started')

    @property
    def fixture_only(self):
        return False

    @property
    def sample_reader(self):
        return self._native_observer.sample

    @property
    def stop_reader(self):
        return self._native_observer.stop_requested

    @property
    def host_rss_reader(self):
        return self._native_observer.host_rss

    @property
    def resource_reader(self):
        return Monitor._native_resources.__get__(self, Monitor)

    def _native_resources(self):
        # Required integer placeholders for the frozen resource-check contract.
        # Job RSS is measured independently. No CUDA/worker-RSS reading occurs.
        return dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)

    def _require_registered(self):
        """Pure original-object gate, also usable after failure or close."""
        require(type(self) is Monitor and self in _MONITORS,
                'Exact locally registered actual native Monitor required')
        row = _MONITORS[self]
        session, observer, guard, descriptor, native, sample_reader, stop_reader = row
        require(self._native_session is session and self._native_observer is observer
                and self._native_module is native and self.guard is guard,
                'Original locally registered native Monitor objects required')
        return row

    def _ensure_active(self):
        session, observer, guard, descriptor, native, sample_reader, stop_reader = Monitor._require_registered(self)
        if self.primary_failure is not None:
            raise self.primary_failure
        require(guard._sample_reader is sample_reader
                and guard._owned_stop_reader is stop_reader
                and guard.descriptor == descriptor and self._descriptor == descriptor
                and self.owner == dict(pid=descriptor['owner_pid'],
                                       create_time=descriptor['owner_create_time'])
                and self._diagnostic_wall_seconds == CAPS['wall_seconds']
                and self._diagnostic_deadline_tick == descriptor['owner_deadline_tick']
                and self._diagnostic_rss_bytes == CAPS['host_rss_bytes']
                and self.field_calls == 0 and self.before_forward_calls == 0
                and self.hook_model is None and self.hook_handle is None,
                'Original native observer, clock, owner and caps cannot change')
        require(native.require_session(session) is observer,
                'The original native session must remain live')

    def before_forward(self, *inputs):
        raise MonitorError('Native resource-only session grants no model execution')

    def bind_registered_model_hook(self, model, hook_handle):
        raise MonitorError('Native resource-only session grants no model hook binding')

    def register_model_hook(self, model):
        raise MonitorError('Native resource-only session grants no model hook registration')

    def register_pre_hook(self, model):
        raise MonitorError('Native resource-only session grants no model hook registration')

    def begin_cleanup(self, model, hook_handle):
        raise MonitorError('Native resource-only session has no registered model cleanup')

    def detach_removed_hook(self, model, hook_handle):
        raise MonitorError('Native resource-only session has no registered model cleanup')

    def finish_cleanup(self, operation_returned):
        raise MonitorError('Native resource-only session has no registered model cleanup')

    def close_registered_backend(self, model, hook_handle, operation):
        raise MonitorError('Native resource-only session has no registered model cleanup')

    def receipt(self):
        Monitor._require_registered(self)
        value = super().receipt()
        value.update(schema=SCHEMA, fixture_only=False,
            native_resource_ready=True, native_resource_only=True,
            model_execution_authorized=False, gpu_execution_authorized=False,
            actual_ready=False, execution_ready=False, forwards_allowed=False,
            actual_model_calls=0, model_calls=0, simulated_field_calls=0,
            synthetic_field_calls=0, entered_field_calls=self.field_calls,
            cuda_observed=False, cuda_resources_observed=False,
            cuda_values_are_contract_placeholders=True,
            worker_rss_observed=False, job_tree_rss_observed=self.last_resources is not None,
            observed_job_tree_rss_peak_bytes=self.peaks['host_rss_bytes'],
            native_session=self._native_module.receipt_session(self._native_session),
            original_resource_caps=dict(CAPS), reference_authority_issued=False,
            scientific_completion=False, optimizer_updates=0, arrays_decoded=False,
            parent_cleanup_verified=False, cuda_release_verified=False)
        return value


def require_monitor(monitor):
    """Validate the exact locally constructed Monitor without spending again."""
    require(type(monitor) is Monitor and monitor in _MONITORS,
            'Exact registered canonical actual native Monitor required')
    monitor._ensure_active()
    return monitor._native_module.require_session(monitor._native_session)


def build_live_monitor(session):
    return Monitor(session)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        resource_caps=dict(CAPS), parent_seal_reservation_bytes=PARENT_SEAL_RESERVATION_BYTES,
        native_resource_factory_implemented=True, native_resource_ready=False,
        native_resource_only=True, canonical_session_required=True,
        substituted_readers_allowed=False, fixture_only=False,
        model_execution_authorized=False, gpu_execution_authorized=False,
        actual_ready=False, execution_ready=False, model_calls=0, optimizer_updates=0,
        arrays_decoded=False, native_calls=0, process_launches=0,
        cuda_observed=False, gpu_capability_issued=False,
        reference_authority_issued=False, training_authorized=False)


def main(argv=None):
    import json
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
