"""E193 explicit CPU connection to the frozen complete-window scheduler.

Default import/CLI is standard-library metadata only. CPU components are
canonical typed adapters, with the original model/hook registration joined
before one attempt. Neither fixture labels nor these CPU objects authorize
real model, GPU, reference or process work. The frozen scheduler owns its one
backend close; this coordinator observes it and never retries cleanup.
"""
from __future__ import annotations

import json
import sys
import weakref

SCHEMA = 'development_sampling_cpu_job_coordinator_v1'
MAX_SECONDARY = 64
MAX_MESSAGE = 1024
MODE_COUNTS = dict(reference=dict(field_calls=6600, windows=33, chains=2),
                   timing=dict(field_calls=8500, windows=51, chains=3))
_spent_backends = weakref.WeakKeyDictionary()
_spent_monitors = weakref.WeakKeyDictionary()


class CoordinatorError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise CoordinatorError(message)


def _message(error):
    try:
        value = str(error)
    except BaseException:
        value = '<exception message unavailable>'
    return value[:MAX_MESSAGE]


def failure_fact(stage, error):
    result = dict(stage=stage[:160], type=type(error).__name__[:160], message=_message(error))
    for name in ('errno', 'winerror'):
        try:
            value = getattr(error, name, None)
        except BaseException:
            value = None
        result[name] = value if type(value) is int else None
    return result


class FailureLedger:
    """Remember the original exception object without acquiring a new clock."""
    def __init__(self, monitor):
        self.monitor = monitor
        self.first = None
        self.primary = None
        self.secondary = []
        self.secondary_count = 0
        self._secondary_objects = []
        self.close_attempts = 0

    def _remember(self, stage, error):
        if self.first is None:
            self.first = error
            self.primary = failure_fact(stage, error)
        elif error is not self.first and not any(error is item for item in self._secondary_objects):
            self.secondary_count += 1
            if len(self.secondary) < MAX_SECONDARY:
                self.secondary.append(failure_fact(stage, error))
                self._secondary_objects.append(error)

    def observe(self, stage, error):
        self._remember(stage, error)
        # The canonical monitor stores a sticky original failure. This is a
        # pure failure snapshot, not check/action/resource or renewed time.
        try:
            self.monitor.failure_facts(error)
        except BaseException as secondary:
            self._remember('monitor:failure_snapshot', secondary)
        self.merge_monitor_failures()

    def merge_monitor_failures(self):
        try:
            primary = getattr(self.monitor, 'primary_failure', None)
            values = getattr(primary, 'job_monitor_secondary_failures', ())
        except BaseException as error:
            self._remember('monitor:secondary_snapshot', error)
            return
        if type(values) is tuple:
            for error in values[:MAX_SECONDARY]:
                if isinstance(error, BaseException):
                    self._remember('monitor:retained_cleanup_secondary', error)

    def invoke(self, stage, operation, *args, **kwargs):
        if stage == 'backend:close':
            active = sys.exc_info()[1]
            if active is not None:
                self.observe('frozen_scheduler:primary_before_cleanup', active)
            self.close_attempts += 1
            if self.close_attempts != 1:
                error = CoordinatorError('The original backend cleanup may be attempted only once')
                self.observe('backend:cleanup_reentry_rejected', error)
                raise error
        try:
            return operation(*args, **kwargs)
        except BaseException as error:
            self.observe(stage, error)
            raise


class _Observed:
    def __init__(self, value, ledger, label):
        object.__setattr__(self, '_value', value)
        object.__setattr__(self, '_ledger', ledger)
        object.__setattr__(self, '_label', label)

    def __getattr__(self, name):
        try:
            value = getattr(self._value, name)
        except BaseException as error:
            self._ledger.observe(self._label + ':get_' + name, error)
            raise
        if not callable(value):
            return value
        def observed(*args, **kwargs):
            return self._ledger.invoke(self._label + ':' + name, value, *args, **kwargs)
        return observed

    def __setattr__(self, name, value):
        try:
            setattr(self._value, name, value)
        except BaseException as error:
            self._ledger.observe(self._label + ':set_' + name, error)
            raise


def _counter(value):
    return value if type(value) is int and 0 <= value <= (1 << 63)-1 else None


def _partial(mode, backend, monitor, journal, ledger):
    # Only scalar snapshots are retained; no post-failure clock, resource,
    # archive, model, array decode or output publication is performed here.
    def snapshot(value, name):
        try:
            return getattr(value, name, None)
        except BaseException as error:
            ledger._remember('partial_scalar_snapshot:' + name, error)
            return None
    body_calls = _counter(snapshot(backend, 'cpu_body_calls'))
    field_calls = _counter(snapshot(monitor, 'field_calls'))
    windows = _counter(snapshot(journal, 'window_count'))
    chains = _counter(snapshot(journal, 'chain_count'))
    close_count = _counter(snapshot(backend, 'close_count'))
    cleanup_attempts = _counter(snapshot(monitor, 'cleanup_attempts'))
    lifecycle = snapshot(monitor, 'backend_lifecycle')
    if lifecycle not in ('ACTIVE', 'CLOSING', 'CLOSED', 'CLEANUP_FAILED'):
        lifecycle = None
    ledger.merge_monitor_failures()
    return dict(schema=SCHEMA, status='CPU_JOB_REJECTED_PARTIAL_RETAINED', mode=mode,
        fixture_only=True, cpu_only=True, primary_failure=ledger.primary,
        secondary_failures=list(ledger.secondary), secondary_failure_count=ledger.secondary_count,
        secondary_facts_truncated=ledger.secondary_count > len(ledger.secondary),
        observed_cpu_body_calls=body_calls, observed_hook_field_calls=field_calls,
        completed_windows=windows, completed_chains=chains,
        backend_cleanup_attempts=ledger.close_attempts,
        backend_close_count=close_count, monitor_cleanup_attempts=cleanup_attempts,
        backend_lifecycle=lifecycle,
        failed_window_completion='UNKNOWN', coordinator_postfailure_clock_reads=0,
        actual_gpu_launches=0, gpu_capability_issued=False, model_calls=0,
        cuda_api_calls=0, optimizer_updates=0, arrays_decoded_from_scientific_files=False,
        checkpoint_deserialized=False, scientific_completion=False,
        parent_cleanup_verified=False, native_execution_started=False,
        training_authorized=False, sealed_holdout_read=False,
        automatic_task_retries=0, budget_extension=False, original_owner_extended=False)


def _scope(mode, backend, monitor, journal, clock):
    # Lazy canonical imports precede any caller callback. CPU adapters are not
    # GPU authority; subclass controls remain CPU diagnostics, not hostile
    # in-process monkeypatch protection.
    from assets.development_sampling_cpu_hook_backend_v1 import CpuHookBackend
    from assets.development_sampling_live_monitor_v2 import Monitor
    require(type(mode) is str and mode in MODE_COUNTS, 'Exactly one reference or timing CPU job')
    require(isinstance(backend, CpuHookBackend) and isinstance(monitor, Monitor),
            'Canonical CPU hook backend and live monitor v2 required; labels cannot substitute')
    require(backend.fixture_only is True and monitor.fixture_only is True
            and getattr(journal, 'fixture_only', None) is True, 'Explicit CPU-only component provenance')
    require(callable(clock) and all(callable(getattr(journal, name, None)) for name in
            ('json', 'begin_window', 'complete_window', 'complete_chain')), 'CPU clock and journal interface required')
    require(backend.monitor is monitor and monitor.hook_model is backend.model
            and monitor.hook_handle is backend.hook, 'Original backend/model/hook registration join required')
    require(monitor.backend_lifecycle == 'ACTIVE' and type(monitor.cleanup_attempts) is int
            and monitor.cleanup_attempts == 0 and type(backend.close_count) is int and backend.close_count == 0,
            'Fresh active registered backend with no prior cleanup')
    require(type(monitor.field_calls) is int and monitor.field_calls == 0
            and type(backend.cpu_body_calls) is int and backend.cpu_body_calls == 0,
            'Fresh independent body and hook counters required')
    require(monitor.primary_failure is None, 'Monitor already has an original failure')
    require(backend not in _spent_backends and monitor not in _spent_monitors,
            'The original CPU backend/monitor attempt is already consumed')
    _spent_backends[backend] = True
    _spent_monitors[monitor] = True


def run_cpu_job(mode, backend, monitor, journal, *, clock, reference=None,
                seed=None, repetition=None, measured_order=None):
    """Run the frozen real scheduling implementation for one typed CPU fixture."""
    _scope(mode, backend, monitor, journal, clock)
    from assets import development_sampling_runtime_v1 as runtime
    ledger = FailureLedger(monitor)
    observed_backend = _Observed(backend, ledger, 'backend')
    observed_monitor = _Observed(monitor, ledger, 'monitor')
    observed_journal = _Observed(journal, ledger, 'journal')
    def observed_clock():
        return ledger.invoke('clock:synchronized_endpoint', clock)
    result = None
    try:
        if mode == 'reference':
            result = runtime.run_reference(observed_backend, observed_monitor, observed_journal,
                                           clock=observed_clock)
        else:
            result = runtime.run_timing(reference, observed_backend, observed_monitor, observed_journal,
                seed=seed, repetition=repetition, measured_order=measured_order, clock=observed_clock)
        require(ledger.first is None, 'A caught component failure cannot become successful CPU completion')
        expected = MODE_COUNTS[mode]
        require(type(result) is dict and result.get('fixture_only') is True
            and type(result.get('optimizer_updates')) is int and result['optimizer_updates'] == 0
            and result.get('scientific_completion') is False
            and result.get('backend_cleanup_finished') is True, 'Frozen CPU result scope and cleanup required')
        require(type(monitor.field_calls) is int and type(backend.cpu_body_calls) is int
            and monitor.field_calls == backend.cpu_body_calls == expected['field_calls'],
            'Independent CPU body and registered hook call counts must exactly join full mode support')
        require(type(journal.window_count) is int and journal.window_count == expected['windows']
            and type(journal.chain_count) is int and journal.chain_count == expected['chains'],
            'Completed durable journal support must exactly join the full frozen schedule')
        require(type(backend.close_count) is int and type(monitor.cleanup_attempts) is int
            and ledger.close_attempts == backend.close_count == monitor.cleanup_attempts == 1
            and monitor.backend_lifecycle == 'CLOSED', 'Exactly one legal registered backend CLOSED transition')
        require(monitor.primary_failure is None, 'Sticky monitor failure prevents successful completion')
    except BaseException as error:
        ledger.observe('frozen_scheduler_terminal', error)
        original = ledger.first
        original.cpu_job_partial_receipt = _partial(mode, backend, monitor, journal, ledger)
        original.cpu_job_secondary_failures = tuple(ledger.secondary)
        # Preserve the original object, including existing native/monitor
        # evidence; no backend close retry and no deadline reset occur here.
        raise original
    result.update(cpu_job_coordinator_schema=SCHEMA, cpu_only=True,
        cpu_body_calls=backend.cpu_body_calls, hook_field_calls=monitor.field_calls,
        independent_cpu_body_hook_join=True, backend_lifecycle='CLOSED',
        backend_cleanup_attempts=1, primary_failure=None, secondary_failures=[],
        actual_gpu_launches=0, gpu_capability_issued=False, model_calls=0, cuda_api_calls=0,
        native_execution_started=False, training_authorized=False, sealed_holdout_read=False,
        automatic_task_retries=0, original_owner_extended=False,
        arrays_decoded_from_scientific_files=False, checkpoint_deserialized=False,
        hostile_inprocess_monkeypatch_protection=False)
    return result


def run_real_job(capability, *args, **kwargs):
    """Real admission refusal precedes callbacks, clocks and heavy/native I/O."""
    from assets.development_sampling_job_admission_v3 import require_job_capability
    require_job_capability(capability)
    raise CoordinatorError('Concrete reviewed real full dispatcher remains unconnected')


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_CPU_CONNECTION_REAL_NOT_ADMITTED',
        fixture_only=True, cpu_only=True, actual_authority=False, gpu_capability_issued=False,
        execution_ready=False, actual_gpu_launches=0, model_calls=0, cuda_api_calls=0,
        process_launches=0, native_calls=0, optimizer_updates=0, training_authorized=False,
        scientific_completion=False, sealed_holdout_read=False, automatic_task_retries=0,
        budget_extension=False, mode_counts=MODE_COUNTS)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    value = describe()
    if args not in ([], ['--describe']):
        value['status'] = 'NOT_ADMITTED'
        value['reason'] = 'REAL_FULL_DISPATCH_NOT_CONNECTED'
    print(json.dumps(value, sort_keys=True))
    return 0 if args in ([], ['--describe']) else 2


if __name__ == '__main__':
    raise SystemExit(main())
