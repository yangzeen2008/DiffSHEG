"""Owned construction of the unchanged bound Windows Job helper.

Explicit calls can create a real Job. Default entry does no I/O or native work.
The caller supplies its original budget check and owns the existing two-second
cleanup horizon. Recovery grants no new budget and makes no release certificate.
"""
from __future__ import annotations

import copy
import json
import sys
import weakref

SCHEMA = 'development_sampling_owned_job_construction_v1'
HELPER_BINDING = dict(path='utils/rollout_process_supervisor.py', bytes=34068,
    sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')
_OWNED = weakref.WeakKeyDictionary()
_FAILED = {}
_CONSTRUCTION_ATTEMPTED = False


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _failure(stage, error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(stage=stage, type=type(error).__name__, message=message)


def _record(job):
    try:
        record = _OWNED[job]
    except (KeyError, TypeError):
        raise ValueError('Exact locally registered original Job instance required')
    _require(type(job) is record['exact_class'], 'No copied or subclassed Job custody')
    return record


def _capture_handle(job, record):
    handle = getattr(job, 'handle', None)
    if handle is None or handle == 0:
        return None
    value = int(handle)
    _require(value > 0, 'Positive original Job handle')
    if record['original_handle'] is None:
        record['original_handle'] = value
    _require(value == record['original_handle'], 'Original created Job handle unchanged')
    return value


def _close_owned(job):
    record = _record(job)
    constructing = record['constructing']
    phase = ('constructor' if constructing else
        'recovery' if record['recovery_consumed'] else 'returned')
    _require(constructing or record['returned'] or record['recovery_consumed'],
        'Unreturned Job requires original-error identity recovery before cleanup')
    key = phase + '_close_attempted'
    _require(not record[key], 'One close attempt per original construction or cleanup consumer')
    record[key] = True
    fact = dict(phase=phase, api='CloseHandle', attempted=False, status='NOT_ENTERED',
        original_handle=None, return_value=None, last_error=None, closed=False,
        failure=None, resource_release_certified=False)
    record['close_facts'].append(fact)
    try:
        handle = _capture_handle(job, record)
        _require(handle is not None, 'No live created Job handle to close')
        fact['original_handle'] = handle
        job.ctypes.set_last_error(0)
        fact['attempted'] = True
        fact['status'] = 'ENTERED'
        result = job.kernel.CloseHandle(job.w.HANDLE(handle))
        fact.update(status='RETURNED', return_value=int(result),
            last_error=int(job.ctypes.get_last_error()))
        if not result:
            raise job.ctypes.WinError(fact['last_error'])
        # A false or unobserved return never discards the original handle.
        job.handle = None
        record['physical_handle_closed'] = True
        fact['closed'] = True
        return copy.deepcopy(fact)
    except BaseException as error:
        fact['failure'] = _failure(phase + '_checked_close', error)
        if constructing:
            # The unchanged __init__ already holds its SetInformation error.
            # Returning here preserves that exact error when __init__ raises it.
            record['constructor_close_secondary'] = fact['failure']
            return copy.deepcopy(fact)
        raise


def _load_bound_helper():
    from assets import development_sampling_qpc_contract_v1 as qpc
    return qpc.load_bound_module(copy.deepcopy(HELPER_BINDING))


def create_owned_job(*, check):
    """Use the original helper initializer/API arguments under the caller's check.

    The original exception object remains primary for initializer and post-init
    budget failures. No exception attribute is consulted for recovery authority.
    """
    global _CONSTRUCTION_ATTEMPTED
    _require(callable(check), 'Explicit original caller budget check required')
    _require(not _CONSTRUCTION_ATTEMPTED, 'One original Job construction attempt per loaded factory; no retry')
    _CONSTRUCTION_ATTEMPTED = True
    check()
    helper = _load_bound_helper()
    base = helper._WindowsJob
    _require(isinstance(base, type), 'Bound original Windows Job helper class')

    class CheckedOwnedJob(base):
        def __new__(cls, *args, **kwargs):
            raise ValueError('Private original Job construction factory only')

        def close(self):
            return _close_owned(self)

        def receipt(self):
            return _receipt(_record(self))

        def __reduce_ex__(self, protocol):
            raise ValueError('Job custody cannot be copied or serialized')

    job = object.__new__(CheckedOwnedJob)
    record = dict(exact_class=CheckedOwnedJob, constructing=True, returned=False,
        initializer_returned=False, post_init_check_returned=False,
        original_handle=None, physical_handle_closed=False,
        constructor_close_attempted=False, recovery_close_attempted=False,
        returned_close_attempted=False, recovery_consumed=False,
        constructor_close_secondary=None, first_operation_failure=None,
        secondary_failure_facts=[], close_facts=[])
    _OWNED[job] = record
    stage = 'original_helper_initializer'
    try:
        base.__init__(job)
        record['initializer_returned'] = True
        _capture_handle(job, record)
        stage = 'original_caller_post_init_budget_check'
        check()
        record['post_init_check_returned'] = True
        record['returned'] = True
        return job
    except BaseException as error:
        record['first_operation_failure'] = _failure(stage, error)
        try:
            _capture_handle(job, record)
        except BaseException as secondary:
            record['secondary_failure_facts'].append(_failure('failed_constructor_handle_capture', secondary))
        _FAILED[id(error)] = dict(error=error, job=job, record=record)
        raise
    finally:
        record['constructing'] = False


def _failed(error):
    _require(isinstance(error, BaseException), 'Original constructor exception object required')
    saved = _FAILED.get(id(error))
    _require(saved is not None and saved['error'] is error,
        'Original private constructor failure identity required; JSON is not custody')
    return saved


def _receipt(record):
    return copy.deepcopy(dict(schema=SCHEMA, helper_binding=HELPER_BINDING,
        initializer_returned=record['initializer_returned'],
        post_init_check_returned=record['post_init_check_returned'],
        returned_job=record['returned'], original_handle=record['original_handle'],
        handle_created=record['original_handle'] is not None,
        physical_handle_closed=record['physical_handle_closed'],
        recovery_consumed=record['recovery_consumed'],
        first_operation_failure=record['first_operation_failure'],
        constructor_close_secondary=record['constructor_close_secondary'],
        secondary_failure_facts=record['secondary_failure_facts'],
        close_facts=record['close_facts'], automatic_retries=0,
        cleanup_budget_granted=False, cleanup_horizon_extended=False,
        resource_release_certified=False, actual_authority=False))


def construction_failure_receipt(error):
    """Return metadata only; it cannot recover a Job or authorize a close."""
    return _receipt(_failed(error)['record'])


def recover_failed_job(error):
    """Consume exactly one cleanup recovery using original error object identity.

    Return the exact held Job only while its created handle remains unclosed.
    No-created-handle and already-closed failures return None without asserting
    physical release. The caller's original cleanup horizon remains in force.
    """
    saved = _failed(error)
    record = saved['record']
    _require(not record['recovery_consumed'], 'Original cleanup recovery consumed once; no retry')
    record['recovery_consumed'] = True
    if record['original_handle'] is None or record['physical_handle_closed']:
        return None
    _require(_capture_handle(saved['job'], record) == record['original_handle'],
        'Same held unreturned original Job before cleanup recovery')
    return saved['job']


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', native_calls=0,
        process_launches=0, model_calls=0, automatic_retries=0,
        maximum_construction_attempts_per_loaded_factory=1,
        caller_owns_original_budget_and_two_second_cleanup_horizon=True,
        cleanup_budget_granted=False, cleanup_horizon_extended=False,
        resource_release_certified=False, actual_authority=False)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(describe(), sort_keys=True))
