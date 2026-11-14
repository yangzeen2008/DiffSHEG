"""Registered actual initialization monitor with an always-denying model hook.

Native readers come only from the original worker entry. Cleanup remains
available after a failure or expired normal authority, without restarting time.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import weakref

SCHEMA = 'development_sampling_actual_model_monitor_v2'
_KEY = object()
_MONITORS = weakref.WeakKeyDictionary()
_ACTION_PHASES = {
    'torch_import': ('torch_import', True, True),
    'verify_current_target': ('target_verify', True, True),
    'inference_source_import': ('inference_source_import', True, True),
    'encoder_construct': ('encoder_construct', True, True),
    'checkpoint_material_read': ('checkpoint_load', True, True),
    'checkpoint_encoder_hash': ('checkpoint_encoder_hash', True, True),
    'model_load_state_dict': ('model_state_load', True, True),
    'model_cuda_transfer': ('model_cuda_transfer', True, True),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _fact(error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(type=type(error).__name__[:160],message=message)


def _pure_record(monitor):
    require(type(monitor) is ActualModelMonitor and monitor in _MONITORS
            and _MONITORS[monitor] is getattr(monitor, '_capability', None),
            'Original locally registered monitor and capability')
    return _MONITORS[monitor]


class _InitGuard:
    def __init__(self, entry):
        from assets import development_sampling_qpc_contract_v1 as qpc
        self.entry = entry
        self.original = qpc.clock_module().Guard(entry.descriptor, sample_reader=entry.sample,
                                                owned_stop_reader=lambda: False)

    @property
    def descriptor(self):
        return self.original.descriptor

    def check(self, label):
        self.entry.check(label)
        return self.original.check(label)

    def __getattr__(self, name):
        return getattr(self.original,name)


class ActualModelMonitor:
    def __new__(cls, key=None, **unused):
        require(cls is ActualModelMonitor and key is _KEY, 'Canonical actual monitor factory only')
        return super().__new__(cls)

    def __init__(self, key=None, *, capability):
        require(key is _KEY and type(self) is ActualModelMonitor and self not in _MONITORS,
                'Canonical monitor initializes once')
        from assets import development_sampling_model_init_admission_v18 as admission
        self._capability = capability
        self._native = admission.native_entry(capability)
        self.guard = _InitGuard(self._native)
        self._resource_reader = None
        self._reader_spent = False
        self._hook_model = self._hook_handle = None
        self._hook_pair_spent = False
        self._hook_refs_detached = False
        self._cleanup_started = self._cleanup_finished = False
        self._primary_failure = None
        self._secondary_failures = []
        self.forward_attempts = 0
        self.actions_started = self.actions_returned = 0
        self.last_action = None
        self.peaks = dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=0)
        self.allocator_at_cleanup = None
        self._model_weak = self._handle_weak = None
        self._bound_fact = None
        _MONITORS[self] = capability
        self.check('actual_model_init_monitor_started')

    @property
    def capability(self):
        _pure_record(self)
        return self._capability

    @property
    def fixture_only(self):
        _pure_record(self)
        return False

    @property
    def descriptor(self):
        _pure_record(self)
        return self.guard.descriptor

    @property
    def primary_failure(self):
        _pure_record(self)
        return self._primary_failure

    @property
    def hook_model(self):
        _pure_record(self)
        return self._hook_model

    @property
    def hook_handle(self):
        _pure_record(self)
        return self._hook_handle

    @property
    def hook_refs_detached(self):
        _pure_record(self)
        return self._hook_refs_detached

    @property
    def resource_reader(self):
        _pure_record(self)
        return self._resource_reader

    @resource_reader.setter
    def resource_reader(self, reader):
        self.check('independent_cuda_reader_binding_before')
        require(not self._reader_spent, 'One original independent CUDA reader binding')
        self._reader_spent = True
        from assets import development_sampling_backend_cleanup_v1 as cleanup
        require(type(reader) is cleanup.DetachedCudaResources
                and reader.torch is sys.modules.get('torch')
                and reader.device.type == 'cuda' and reader.device.index == 0
                and reader.process.pid == os.getpid(), 'Canonical detached current-worker CUDA reader')
        import psutil
        require(type(reader.process) is psutil.Process, 'Original current process observation')
        self._resource_reader = reader
        self.check('independent_cuda_reader_binding_after')

    def failure_facts(self, error):
        _pure_record(self)
        if self._primary_failure is None:
            self._primary_failure = error
        elif error is not self._primary_failure and not any(error is e for e in self._secondary_failures):
            self._secondary_failures.append(error)
        return _fact(error)

    def _observe_resources(self):
        _pure_record(self)
        rss = self._native.host_rss()
        observed = dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=rss)
        if self._resource_reader is not None:
            observed = self._resource_reader()
            require(set(observed) == set(self.peaks), 'Canonical three resource readings')
            # The parent separately watches the whole original Job tree.
            observed['host_rss_bytes'] = max(rss,observed['host_rss_bytes'])
        for key,value in observed.items():
            require(type(value) is int and value >= 0, 'Typed nonnegative resource observations')
            if key.startswith('cuda_') and self._resource_reader is not None:
                require(value >= self.peaks[key], 'Retained allocator high-water observations')
            self.peaks[key] = max(self.peaks[key], value)
        require(self.peaks['cuda_allocated_bytes'] <= 2 << 30
                and self.peaks['host_rss_bytes'] <= 4 << 30, 'Fixed init allocation and Job RSS budget')
        return observed

    def check(self, label):
        _pure_record(self)
        if self._primary_failure is not None:
            raise self._primary_failure
        try:
            require(not self._cleanup_started and not self._cleanup_finished,
                    'Normal initialization actions end before cleanup')
            from assets import development_sampling_model_init_admission_v18 as admission
            admission.require_model_init_capability(self._capability)
            tick = self.guard.check(label)
            self._observe_resources()
            return tick
        except BaseException as error:
            self.failure_facts(error)
            raise self._primary_failure

    def tensor_hash_check(self, label):
        """One complete original native gate at each unchanged hash boundary."""
        _pure_record(self)
        if self._primary_failure is not None:
            raise self._primary_failure
        try:
            require(type(label) is str and label in
                    ('checkpoint_tensor_hash_entry', 'model_tensor_hash_entry'),
                    'Exact bounded tensor hash observation label')
            require(not self._cleanup_started and not self._cleanup_finished,
                    'Normal initialization actions end before cleanup')
            # The original native gate validates its two QPC samples, domain,
            # deadline, STOP, source/runtime, owner/worker identity, Job and RSS.
            # Its remaining-seconds result is ignored by nested_tensor_hash.
            return self._native.check(label)
        except BaseException as error:
            self.failure_facts(error)
            raise self._primary_failure

    def remaining_seconds(self, label):
        tick = self.check(label)
        value = self.descriptor
        return min((value['owner_start_tick']+240*value['frequency_hz']-tick)/value['frequency_hz'],
                   (value['owner_start_tick']+900*value['frequency_hz']-tick)/value['frequency_hz'])

    def phase(self, name, *, stage):
        _pure_record(self)
        return self._native.phase(name, stage=stage)

    def action(self, label, operation, *, phase_scope=None):
        _pure_record(self)
        require(type(label) is str and 0 < len(label) <= 200 and callable(operation), 'Bounded init action')
        if label in ('model_state_dict_snapshot', 'model_state_tensor_hash'):
            require(type(phase_scope) is str and phase_scope in ('loaded_model', 'terminal_model'),
                    'Explicit exact state-hash observation scope')
        else:
            require(phase_scope is None, 'Only state-hash actions accept an observation scope')
        self.check(label+':before')
        self.actions_started += 1
        self.last_action = label
        try:
            if label in ('inference_source_import','encoder_construct','checkpoint_material_read',
                         'diffusion_construct','model_load_state_dict','model_cuda_transfer'):
                from assets import development_sampling_model_init_admission_v18 as admission
                admission.require_model_init_capability(self._capability, stage='MODEL_INIT_ONLY')
            phase = _ACTION_PHASES.get(label)
            if phase_scope == 'loaded_model':
                phase = (label, True, True)
            if phase is not None and phase[1]:
                self.phase(phase[0], stage='BEFORE')
            result = operation()
            self.actions_returned += 1
            if phase is not None and phase[2]:
                self.phase(phase[0], stage='AFTER')
            if label == 'model_cuda_transfer':
                self.phase('model_cuda_postcheck', stage='BEFORE')
            self.check(label+':after')
            if label == 'model_cuda_transfer':
                self.phase('model_cuda_postcheck', stage='AFTER')
            return result
        except BaseException as error:
            self.failure_facts(error)
            raise self._primary_failure

    def before_forward(self, *unused, **kwargs):
        _pure_record(self)
        self.forward_attempts += 1
        error = ValueError('Model initialization capability authorizes zero forward calls')
        self.failure_facts(error)
        raise self._primary_failure

    def bind_registered_model_hook(self, model, handle):
        self.check('original_zero_forward_hook_before')
        require(not self._hook_pair_spent, 'One original model/hook binding')
        self._hook_pair_spent = True
        torch = sys.modules.get('torch')
        require(torch is not None and isinstance(model,torch.nn.Module), 'Actual initialized Torch model')
        callback = model._forward_pre_hooks.get(handle.id)
        require(getattr(callback,'__self__',None) is self
                and getattr(callback,'__func__',None) is ActualModelMonitor.before_forward,
                'Actual original always-denying model pre-hook')
        self._hook_model,self._hook_handle = model,handle
        self._model_weak,self._handle_weak = weakref.ref(model),weakref.ref(handle)
        self._bound_fact = dict(handle_id=handle.id, model_type=type(model).__name__,
            hook_registered=True, hook_function='ActualModelMonitor.before_forward', field_calls_authorized=0)
        self.check('original_zero_forward_hook_after')

    def begin_cleanup(self, model, handle):
        _pure_record(self)
        require(self in _MONITORS and not self._cleanup_started and not self._cleanup_finished,
                'Original cleanup enters once')
        self._cleanup_started = True
        require(model is self._hook_model and handle is self._hook_handle,
                'Original registered model and hook cleanup pair')
        return True

    def detach_removed_hook(self, model, handle):
        _pure_record(self)
        require(self._cleanup_started and not self._hook_refs_detached
                and model is self._hook_model and handle is self._hook_handle
                and handle.id not in model._forward_pre_hooks, 'Original hook physically removed before detach')
        self._hook_model = self._hook_handle = None
        self._hook_refs_detached = True
        return True

    def finish_cleanup(self, returned):
        _pure_record(self)
        require(self._cleanup_started and not self._cleanup_finished and type(returned) is bool,
                'Original cleanup finishes once')
        self._cleanup_finished = True
        try:
            require(returned and self._hook_refs_detached and self.forward_attempts == 0,
                    'Owned roots and original hook cleanup returned without a forward')
            reader = self._resource_reader
            if reader is not None:
                observed = reader()
                self.allocator_at_cleanup = dict(
                    current_allocated_bytes=int(reader.torch.cuda.memory_allocated(reader.device)),
                    current_reserved_bytes=int(reader.torch.cuda.memory_reserved(reader.device)),
                    peak_allocated_bytes=observed['cuda_allocated_bytes'],
                    peak_reserved_bytes=observed['cuda_reserved_bytes'])
                for key in ('cuda_allocated_bytes','cuda_reserved_bytes'):
                    require(observed[key] >= self.peaks[key], 'Cleanup cannot reset allocator maxima')
                    self.peaks[key] = observed[key]
            require(self._model_weak is not None and self._model_weak() is None,
                    'Original model weak reference after owned release')
        except BaseException as error:
            self.failure_facts(error)
        if self._primary_failure is not None:
            raise self._primary_failure
        return self.receipt()

    def receipt(self):
        _pure_record(self)
        return dict(schema=SCHEMA,status='ACTUAL_INIT_MONITOR_FACTS',fixture_only=False,
            forward_attempts=self.forward_attempts, before_forward_calls=self.forward_attempts,
            field_calls_authorized=0, optimizer_updates=0,
            actions_started=self.actions_started,actions_returned=self.actions_returned,last_action=self.last_action,
            observed_peaks=dict(self.peaks),original_hook_binding=copy.deepcopy(self._bound_fact),
            cleanup_started=self._cleanup_started,cleanup_finished=self._cleanup_finished,
            hook_refs_detached=self._hook_refs_detached,
            original_model_weak_alive=None if self._model_weak is None else self._model_weak() is not None,
            allocator_after_cleanup=copy.deepcopy(self.allocator_at_cleanup),
            primary_failure=None if self._primary_failure is None else _fact(self._primary_failure),
            secondary_failures=[_fact(error) for error in self._secondary_failures],
            cuda_observed=self._resource_reader is not None,
            cuda_reclamation_verified=False,full_job_authority=False,reference_authority=False,
            scientific_completion=False,normal_lifetime_renewed=False)


def create_model_init_monitor(capability):
    from assets import development_sampling_model_init_admission_v18 as admission
    admission.consume_model_init_entry(capability)
    return ActualModelMonitor(_KEY,capability=capability)


def require_model_init_monitor(monitor, capability):
    require(type(monitor) is ActualModelMonitor and monitor in _MONITORS
            and _MONITORS[monitor] is capability and monitor.capability is capability,
            'Original registered Monitor and same init capability')
    from assets import development_sampling_model_init_admission_v18 as admission
    admission.require_model_init_capability(capability)
    return monitor


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',monitor_created=False,
        native_calls=0,model_calls=0,arrays_decoded=False,field_calls_authorized=0)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))
