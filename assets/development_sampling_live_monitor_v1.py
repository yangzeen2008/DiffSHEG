"""Bounded live CPU observations for a full-job Monitor interface.

This module issues no admission rights. Actual construction still refuses at
the frozen admission gate before clock loading or caller callbacks. Explicit
CPU construction may use real QPC/Job RSS readers; its forwards remain
synthetic. Import and the default CLI use only the standard library, with no
file, native, model, device or network work.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys

SCHEMA = 'development_sampling_live_monitor_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
PARENT_SEAL_RESERVATION_BYTES = 256 << 10


class MonitorError(RuntimeError):
    pass


class ResourceStop(MonitorError):
    def __init__(self, reason):
        require(reason in ('WALL_LIMIT', 'HOST_RSS_LIMIT', 'FIELD_CALL_LIMIT',
                           'CUDA_LIMIT', 'EXPORT_LIMIT', 'OWNED_STOP'), 'Known stop reason required')
        self.reason = reason
        super().__init__(reason)


def require(ok, message):
    if not ok:
        raise MonitorError(message)


def integer(value, *, maximum=None, minimum=0):
    require(type(value) is int and value >= minimum
            and (maximum is None or value <= maximum), 'Exact bounded integer required')
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _fact(value):
    try:
        canonical(value)
        return copy.deepcopy(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return dict(unserializable_type=type(value).__name__)


class Monitor:
    """Original owner clock, independent Job RSS and entered-forward accounting.

    The resource_reader property is compatible with the cold backend's CUDA
    reader assignment. That assignment cannot replace the independent
    host_rss_reader: each observation uses max(Job-tree RSS, worker RSS).
    The native parent remains responsible for stopping and emptying its Job.
    """
    def __init__(self, *, descriptor, sample_reader, host_rss_reader, owner=None,
                 resource_reader=None, fixture_only=True, stop_reader=None,
                 owned_stop_path=None, capability=None, root=None,
                 diagnostic_caps=None, diagnostic_wall_seconds=None, diagnostic_rss_bytes=None):
        require(type(fixture_only) is bool, 'Explicit boolean fixture provenance')
        if not fixture_only:
            # Neither substituted readers nor a returning-True gate may admit
            # execution. Keep this before the clock loader and all callbacks.
            from assets.development_sampling_job_admission_v1 import require_job_capability
            require_job_capability(capability)
            raise MonitorError('Actual live Monitor admission is not connected')
        require(capability is None and owned_stop_path is None,
                'CPU observations cannot use actual capability or STOP-path authority')
        from assets import development_sampling_qpc_contract_v1 as qpc
        qpc.validate_descriptor(descriptor)
        require(descriptor['wall_seconds'] == CAPS['wall_seconds'], 'Original full900s descriptor required')
        if owner is None:
            owner = dict(pid=descriptor['owner_pid'], create_time=descriptor['owner_create_time'])
        require(type(owner) is dict and set(owner) == {'pid', 'create_time'}
                and type(owner['pid']) is int and type(owner['create_time']) is float
                and owner == dict(pid=descriptor['owner_pid'], create_time=descriptor['owner_create_time']),
                'Original owner PID and birth required')
        if resource_reader is None:
            resource_reader = lambda: dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        if stop_reader is None:
            stop_reader = lambda: False
        require(all(callable(reader) for reader in
                    (sample_reader, resource_reader, host_rss_reader, stop_reader)),
                'Explicit clock, resources, independent Job RSS and typed STOP readers')
        require(diagnostic_caps is None or (type(diagnostic_caps) is dict
                and set(diagnostic_caps) <= {'wall_seconds', 'host_rss_bytes'}), 'Only CPU wall/RSS sublimits')
        limits = {} if diagnostic_caps is None else dict(diagnostic_caps)
        for key, value in (('wall_seconds', diagnostic_wall_seconds), ('host_rss_bytes', diagnostic_rss_bytes)):
            if value is not None:
                require(key not in limits, 'Diagnostic cap declared once')
                limits[key] = value
        wall = limits.get('wall_seconds', CAPS['wall_seconds'])
        rss = limits.get('host_rss_bytes', CAPS['host_rss_bytes'])
        integer(wall, minimum=1, maximum=CAPS['wall_seconds'])
        integer(rss, minimum=1, maximum=CAPS['host_rss_bytes'])
        self.fixture_only = True
        self.owner = copy.deepcopy(owner)
        self._descriptor = copy.deepcopy(descriptor)
        self.sample_reader = sample_reader
        self.stop_reader = stop_reader
        self._host_rss_reader = host_rss_reader
        self._resource_reader = resource_reader
        self._diagnostic_wall_seconds = wall
        self._diagnostic_deadline_tick = descriptor['owner_start_tick'] + wall * descriptor['frequency_hz']
        self._diagnostic_rss_bytes = rss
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
        self.guard = qpc.clock_module(root=root).Guard(descriptor,
            sample_reader=self._checked_sample, owned_stop_reader=self._checked_stop)
        self.check('monitor_started')

    @property
    def descriptor(self):
        return self.guard.descriptor

    @property
    def host_rss_reader(self):
        return self._host_rss_reader

    @property
    def observed_peaks(self):
        return dict(self.peaks)

    @property
    def diagnostic_wall_seconds(self):
        return self._diagnostic_wall_seconds

    @property
    def diagnostic_deadline_tick(self):
        return self._diagnostic_deadline_tick

    @property
    def diagnostic_rss_bytes(self):
        return self._diagnostic_rss_bytes

    @property
    def resource_reader(self):
        return self._resource_reader

    @resource_reader.setter
    def resource_reader(self, reader):
        self._ensure_active()
        require(callable(reader), 'Replacement worker/CUDA resource reader must be callable')
        self._resource_reader = reader

    def _checked_sample(self):
        sample = self.sample_reader()
        self.last_observed_sample = _fact(sample)
        if self.primary_failure is None:
            self.last_sample = copy.deepcopy(self.last_observed_sample)
        tick = self._qpc.require_domain(self._descriptor, sample)
        require(tick >= self._last_tick, 'Original raw QPC counter regression')
        self._last_tick = tick
        if tick >= min(self._descriptor['owner_deadline_tick'], self.diagnostic_deadline_tick):
            raise ResourceStop('WALL_LIMIT')
        return sample

    def _checked_stop(self):
        try:
            stopped = self.stop_reader()
        except BaseException as error:
            self._remember(error)
            try:
                self._checked_sample()
            except BaseException as secondary:
                self._remember(secondary)
            raise self._remember(error)
        self.last_stop_observation = _fact(stopped)
        self._checked_sample()  # Includes the callback, even when STOP is true.
        require(type(stopped) is bool, 'Direct STOP reader must return an exact bool')
        if stopped:
            raise ResourceStop('OWNED_STOP')
        return False

    def _ensure_active(self):
        if self.primary_failure is not None:
            raise self.primary_failure

    def _remember(self, error):
        if self.primary_failure is None:
            self.primary_failure = error
        elif error is not self.primary_failure and not any(error is item for item in self._secondary_errors):
            self._secondary_errors.append(error)
        self.primary_failure.job_monitor_secondary_failures = tuple(self._secondary_errors)
        self.primary_failure.job_monitor_receipt = self.receipt()
        return self.primary_failure

    def _guarded(self, label, operation):
        try:
            return self.guard.guarded_action(label, operation)
        except BaseException as error:
            self._remember(error)
            # A failed callback is never retried. One independent post-failure
            # clock/STOP observation preserves any additional failure instead.
            try:
                self.guard.check(label + ':failed_return')
            except BaseException as secondary:
                self._remember(secondary)
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def _collect_events(self):
        completed = {'CHECKED', 'GUARDED_ACTION_COMPLETED', 'WAIT_COMPLETED', 'POLL_COMPLETED'}
        rows = [row for row in self.guard.events if row.get('status') in completed]
        for row in rows:
            self._event_hash.update((canonical(row) + '\n').encode('utf8'))
        self.guard_event_count += len(rows)
        if not self.stage.startswith('forward_'):
            self.critical_guard_events = (self.critical_guard_events + copy.deepcopy(rows))[-64:]
        self.guard.events[:] = [row for row in self.guard.events if row.get('status') not in completed]

    def _validate_hook(self):
        if self.hook_handle is not None:
            require(getattr(self.hook_handle, 'id', None) == self._hook_id
                    and getattr(self.hook_model, '_forward_pre_hooks', None) is self._hook_dict
                    and self._hook_dict.get(self._hook_id) is self._hook_callback,
                    'Original registered hook removed or replaced')

    def check(self, stage=None):
        self._ensure_active()
        try:
            if stage is not None:
                require(type(stage) is str and 0 < len(stage) <= 160, 'Bounded monitor stage')
                self.stage = stage
            self.guard.check(self.stage + ':before')
            integer(self.field_calls)
            integer(self.raw_export_bytes)
            if self.field_calls > CAPS['field_calls']:
                raise ResourceStop('FIELD_CALL_LIMIT')
            if self.raw_export_bytes > CAPS['raw_export_bytes']:
                raise ResourceStop('EXPORT_LIMIT')
            self._validate_hook()
            values = self._guarded('worker_cuda_resources', self.resource_reader)
            tree_rss = self._guarded('independent_job_tree_rss', self.host_rss_reader)
            require(type(values) is dict and set(values) == set(self.peaks), 'Exact resource fields required')
            for value in values.values():
                integer(value)
            integer(tree_rss)
            require(values['cuda_reserved_bytes'] >= values['cuda_allocated_bytes'], 'CUDA reserved below allocated')
            combined = dict(values, host_rss_bytes=max(tree_rss, values['host_rss_bytes']))
            self.last_resources = dict(combined, job_tree_rss_bytes=tree_rss,
                                       worker_rss_bytes=values['host_rss_bytes'])
            for key, value in combined.items():
                self.peaks[key] = max(self.peaks[key], value)
            if combined['cuda_allocated_bytes'] > CAPS['cuda_allocated_bytes']:
                raise ResourceStop('CUDA_LIMIT')
            if combined['host_rss_bytes'] > self.diagnostic_rss_bytes:
                raise ResourceStop('HOST_RSS_LIMIT')
            tick = self.guard.check(self.stage + ':after')
            self.check_count += 1
            self._collect_events()
            return tick
        except BaseException as error:
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def action(self, label, operation):
        self._ensure_active()
        try:
            require(type(label) is str and 0 < len(label) <= 160 and callable(operation), 'Bounded explicit action')
            self.check(label + ':entry')
            result = self._guarded(label, operation)
            self.check(label + ':return')
            return result
        except BaseException as error:
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def bind_registered_model_hook(self, model, hook_handle):
        self._ensure_active()
        try:
            self.check('hook_bind:before')
            require(self.field_calls == 0 and self.hook_handle is None, 'One original hook before forwards')
            hooks = getattr(model, '_forward_pre_hooks', None)
            hook_id = getattr(hook_handle, 'id', None)
            require(isinstance(hooks, dict) and type(hook_id) is int
                    and callable(getattr(hook_handle, 'remove', None)), 'Registered removable model hook required')
            callback = hooks.get(hook_id)
            require(getattr(callback, '__self__', None) is self
                    and getattr(callback, '__func__', None) is Monitor.before_forward,
                    'Only this Monitor registered callback may count')
            self.hook_model, self.hook_handle = model, hook_handle
            self._hook_dict, self._hook_id, self._hook_callback = hooks, hook_id, callback
            self.check('hook_bind:after')
        except BaseException as error:
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def before_forward(self, *inputs):
        self._ensure_active()
        try:
            self.check('forward_before_entry')
            if self.hook_handle is not None:
                require(len(inputs) == 2 and inputs[0] is self.hook_model and type(inputs[1]) is tuple,
                        'Original registered model callback arguments required')
            else:
                require(not inputs, 'Unbound CPU simulation takes no model arguments')
            if self.field_calls >= CAPS['field_calls']:
                raise ResourceStop('FIELD_CALL_LIMIT')
            self.field_calls += 1
            self.before_forward_calls += 1
            self.check('forward_entered')
        except BaseException as error:
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def reserve_export(self, size):
        self._ensure_active()
        try:
            integer(size, maximum=CAPS['raw_export_bytes'])
            self.check('before_export_reservation')
            if self.raw_export_bytes + size > CAPS['raw_export_bytes']:
                raise ResourceStop('EXPORT_LIMIT')
            self.raw_export_bytes += size
            self.check('export_reserved')
        except BaseException as error:
            original = self._remember(error)
            if original is error:
                raise
            raise original from error

    def remaining_seconds(self, label='remaining_seconds'):
        tick = self.check(label)
        return (min(self.descriptor['owner_deadline_tick'], self.diagnostic_deadline_tick) - tick) / self.descriptor['frequency_hz']

    def failure_facts(self, error):
        self._remember(error)

    def receipt(self):
        return dict(schema=SCHEMA, fixture_only=True, actual_ready=False,
            actual_model_calls=0, model_calls=0, simulated_field_calls=self.field_calls,
            synthetic_field_calls=self.field_calls,
            entered_field_calls=self.field_calls, clock_descriptor=copy.deepcopy(self._descriptor),
            owner=copy.deepcopy(self.owner), last_raw_sample=copy.deepcopy(self.last_sample),
            last_observed_sample=copy.deepcopy(self.last_observed_sample),
            last_stop_observation=copy.deepcopy(self.last_stop_observation),
            diagnostic_wall_seconds=self.diagnostic_wall_seconds,
            diagnostic_deadline_tick=self.diagnostic_deadline_tick, diagnostic_rss_bytes=self.diagnostic_rss_bytes,
            observed_resource_peaks=dict(self.peaks), last_resources=copy.deepcopy(self.last_resources),
            independent_job_rss_reader_retained=True, raw_export_bytes=self.raw_export_bytes,
            parent_seal_reservation_bytes=self.parent_seal_reservation_bytes,
            current_stage=self.stage, successful_resource_checks=self.check_count,
            successful_guard_event_count=self.guard_event_count, successful_guard_event_sha256=self._event_hash.hexdigest(),
            critical_guard_events=copy.deepcopy(self.critical_guard_events),
            pending_or_failed_guard_events=_fact(self.guard.events),
            primary_failure=None if self.primary_failure is None else dict(type=type(self.primary_failure).__name__, message=str(self.primary_failure)),
            secondary_failures=[dict(type=type(error).__name__, message=str(error)) for error in self._secondary_errors],
            worker_resource_observation_only=True, os_hard_rss_enforced_by_worker=False,
            parent_cleanup_verified=False, gpu_capability_issued=False, training_authorized=False,
            automatic_task_retries=0, budget_extension=False)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', resource_caps=dict(CAPS),
        parent_seal_reservation_bytes=PARENT_SEAL_RESERVATION_BYTES, actual_ready=False,
        native_calls=0, model_calls=0, arrays_decoded=False, gpu_capability_issued=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']):
        return 2
    print(canonical(describe()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
