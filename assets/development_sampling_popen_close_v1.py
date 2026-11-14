"""Concrete original Windows Popen handle close, with pure receipt inspection.

This new component is not wired into any previously consumed producer. Import,
default and describe do no file I/O or native work. The explicit close function
uses its own Windows APIs and the exact Popen/Handle objects; metadata validators
cannot issue process, native-entry, GPU, model or reference authority.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

SCHEMA = 'development_sampling_original_popen_handle_close_observation_v1'
VALIDATION_SCHEMA = 'development_sampling_original_popen_handle_close_validation_v1'
SUCCESS = 'ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED'
FAILURE = 'ORIGINAL_POPEN_HANDLE_CLOSE_FAILED_OR_INCOMPLETE'
STAGES = ('GetHandleInformation.before', 'GetProcessId.before', 'GetProcessTimes.before',
          'WaitForSingleObject.before', 'GetExitCodeProcess.before', 'CPython.Handle.Close', 'Handle.closed.after',
          'GetHandleInformation.after')
OBSERVATION_KEYS = {'schema', 'status', 'original_process', 'calls', 'python_handle_closed_before',
    'python_handle_closed_after', 'close_attempted', 'physical_handle_closed', 'primary_failure',
    'secondary_failures', 'actual_authority', 'native_entry_authority', 'gpu_capability_issued',
    'model_authority', 'reference_authority', 'model_calls', 'arrays_decoded', 'automatic_retries'}
PROCESS_KEYS = {'pid', 'returncode', 'popen_object_id', 'handle_object_id', 'handle_value', 'native_create_time_100ns'}
CALL_KEYS = {'stage', 'status', 'return_value', 'last_error', 'values', 'exception'}
ERROR_KEYS = {'stage', 'type', 'message'}
MAX_INTEGER = (1 << 64) - 1


class PopenCloseError(ValueError):
    pass


def require(value, message):
    if not value: raise PopenCloseError(message)


def integer(value, minimum=0, maximum=MAX_INTEGER):
    require(type(value) is int and minimum <= value <= maximum, 'Exact bounded close-observation integer')
    return value


def error_record(stage, error):
    return dict(stage=stage, type=type(error).__name__, message=str(error)[:4096])


def validate_error(value):
    require(type(value) is dict and set(value) == ERROR_KEYS, 'Closed close-failure fields')
    require(type(value['stage']) is str and value['stage'] in (*STAGES, 'native_loader', 'original_object_stability',
            'typed_observation_validation'),
            'Original close failure stage')
    require(type(value['type']) is str and 0 < len(value['type']) <= 128
            and type(value['message']) is str and len(value['message']) <= 4096, 'Bounded original error text')


def validate_close_observation(value):
    """Pure typed metadata consistency only, never native authenticity/admission."""
    require(type(value) is dict and set(value) == OBSERVATION_KEYS and value['schema'] == SCHEMA
            and type(value['status']) is str and value['status'] in (SUCCESS, FAILURE), 'Closed original Popen close-observation schema')
    require(all(value[key] is False for key in ('actual_authority', 'native_entry_authority',
            'gpu_capability_issued', 'model_authority', 'reference_authority', 'arrays_decoded')),
            'Popen closure observations confer no native-entry or research authority')
    require(type(value['model_calls']) is int and value['model_calls'] == 0
            and type(value['automatic_retries']) is int and value['automatic_retries'] == 0,
            'Exact zero model calls and no automatic retries')
    process = value['original_process']
    require(type(process) is dict and set(process) == PROCESS_KEYS, 'Closed original process/handle binding')
    for key in ('pid', 'popen_object_id', 'handle_object_id', 'handle_value'): integer(process[key], 1)
    integer(process['pid'], 1, (1 << 32) - 1)
    integer(process['returncode'], maximum=(1 << 32) - 1)
    if process['native_create_time_100ns'] is not None: integer(process['native_create_time_100ns'], 1)
    for key in ('python_handle_closed_before', 'python_handle_closed_after'):
        require(value[key] is None or type(value[key]) is bool, 'Exact CPython Handle.closed observation')
    for key in ('close_attempted', 'physical_handle_closed'): require(type(value[key]) is bool, 'Exact closure fact flag')
    require(type(value['calls']) is list and len(value['calls']) <= len(STAGES), 'Bounded original close trace')
    labels = []
    for call in value['calls']:
        require(type(call) is dict and set(call) == CALL_KEYS and type(call['stage']) is str
                and call['stage'] in STAGES and type(call['status']) is str
                and call['status'] in ('RETURNED', 'RAISED'), 'Closed staged close observation')
        labels.append(call['stage'])
        require(type(call['values']) is dict, 'Closed native output values')
        expected = {'flags'} if call['stage'].startswith('GetHandleInformation.') else (
            {'create_time_100ns', 'exit_time_100ns'} if call['stage'] == 'GetProcessTimes.before' else (
            {'exit_code'} if call['stage'] == 'GetExitCodeProcess.before' else set()))
        require(set(call['values']) == expected, 'Exact native output fields per stage')
        for key, number in call['values'].items():
            integer(number, maximum=MAX_INTEGER if key.endswith('_100ns') else (1 << 32) - 1)
        if call['last_error'] is not None: integer(call['last_error'], maximum=(1 << 32) - 1)
        if call['status'] == 'RAISED':
            require(call['return_value'] is None and call['exception'] is not None, 'Raised stage preserves exception')
            validate_error(call['exception']); require(call['exception']['stage'] == call['stage'], 'Same raised stage')
        else:
            require(call['exception'] is None, 'Returned stage has no synthetic exception')
            if call['stage'] == 'CPython.Handle.Close':
                require(call['return_value'] is None and call['last_error'] is None, 'CPython Close returns None')
            elif call['stage'] == 'Handle.closed.after':
                require(type(call['return_value']) is bool and call['last_error'] is None, 'Exact public Handle.closed bool')
            else:
                integer(call['return_value'], maximum=(1 << 32) - 1)
                require(type(call['last_error']) is int, 'Actual captured native last error')
    require(len(set(labels)) == len(labels) and labels == sorted(labels, key=STAGES.index), 'Ordered single-attempt close stages')
    require(value['close_attempted'] == ('CPython.Handle.Close' in labels), 'Close attempt has exactly one corresponding stage')
    require(type(value['secondary_failures']) is list and len(value['secondary_failures']) <= len(STAGES), 'Bounded secondary close failures')
    for error in value['secondary_failures']: validate_error(error)
    if value['primary_failure'] is not None: validate_error(value['primary_failure'])
    if value['status'] == SUCCESS:
        require(labels == list(STAGES) and all(call['status'] == 'RETURNED' for call in value['calls']),
                'Success requires every original close stage')
        by_stage = {call['stage']: call for call in value['calls']}
        require(value['python_handle_closed_before'] is False and value['python_handle_closed_after'] is True
                and value['close_attempted'] is True and value['physical_handle_closed'] is True
                and value['primary_failure'] is None and value['secondary_failures'] == [], 'Successful original physical closure facts')
        require(by_stage['GetHandleInformation.before']['return_value'] == 1
                and by_stage['GetProcessId.before']['return_value'] == process['pid']
                and by_stage['GetProcessTimes.before']['return_value'] == 1
                and by_stage['GetProcessTimes.before']['values']['create_time_100ns'] == process['native_create_time_100ns']
                and process['native_create_time_100ns'] is not None
                and by_stage['WaitForSingleObject.before']['return_value'] == 0
                and by_stage['GetExitCodeProcess.before']['return_value'] == 1
                and by_stage['GetExitCodeProcess.before']['values']['exit_code'] == process['returncode']
                and by_stage['Handle.closed.after']['return_value'] is True,
                'Original native process PID/birth/terminated status and public closed flag')
        after = by_stage['GetHandleInformation.after']
        require(after['return_value'] == 0 and after['last_error'] == 6, 'Independent physical INVALID_HANDLE after close')
    else:
        require(value['primary_failure'] is not None, 'Failed or partial closure retains primary failure')
        if value['physical_handle_closed']:
            after = next((call for call in value['calls'] if call['stage'] == STAGES[-1]), None)
            require(after is not None and after['status'] == 'RETURNED' and after['return_value'] == 0
                    and after['last_error'] == 6, 'Partial physical closure requires actual invalid-handle facts')
    return dict(schema=VALIDATION_SCHEMA, status='METADATA_CONSISTENT_' + value['status'],
        validation_only=True, native_authenticity_verified=False, actual_authority=False,
        native_entry_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False,
        original_process=copy.deepcopy(process), staged_call_count=len(value['calls']),
        physical_close_claim_consistent=value['physical_handle_closed'], automatic_retries=0)


def _windows():
    require(os.name == 'nt', 'Original Windows Popen close only')
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL('kernel32', use_last_error=True)
    for name, args, result in (
        ('GetHandleInformation', [w.HANDLE, c.POINTER(w.DWORD)], w.BOOL),
        ('GetProcessId', [w.HANDLE], w.DWORD),
        ('GetProcessTimes', [w.HANDLE, c.POINTER(w.FILETIME), c.POINTER(w.FILETIME), c.POINTER(w.FILETIME), c.POINTER(w.FILETIME)], w.BOOL),
        ('GetExitCodeProcess', [w.HANDLE, c.POINTER(w.DWORD)], w.BOOL),
        ('WaitForSingleObject', [w.HANDLE, w.DWORD], w.DWORD),
    ):
        function = getattr(kernel, name); function.argtypes = args; function.restype = result
    return c, w, kernel


def _original(process):
    require(type(process) is subprocess.Popen and getattr(process, '_child_created', False) is True,
            'Exact original CPython Popen object; fabricated process metadata refused')
    require(os.name == 'nt' and type(process.pid) is int and process.pid > 0
            and type(process.returncode) is int and 0 <= process.returncode <= (1 << 32) - 1,
            'Original terminated Windows process with exact native exit code')
    handle = process._handle
    require(type(handle) is getattr(subprocess, 'Handle', None) and int(handle) > 0
            and type(handle.closed) is bool and handle.closed is False, 'Original open CPython Handle.closed property')
    return handle


def _preserve_failure(primary, observation):
    """Attach partial/secondary facts without replacing the original exception."""
    require(isinstance(primary, BaseException), 'Original primary exception required')
    try:
        object.__setattr__(primary, 'popen_close_observation', copy.deepcopy(observation))
        object.__setattr__(primary, 'popen_close_secondary_failures', copy.deepcopy(observation['secondary_failures']))
    except BaseException:
        pass  # An exotic exception cannot turn evidence attachment into a new primary.
    return primary


def close_original_popen_handle(process):
    """Close this exact terminated original Popen once; no observer injection."""
    handle = _original(process)
    observation = dict(schema=SCHEMA, status=FAILURE,
        original_process=dict(pid=process.pid, returncode=process.returncode, popen_object_id=id(process),
            handle_object_id=id(handle), handle_value=int(handle), native_create_time_100ns=None),
        calls=[], python_handle_closed_before=handle.closed, python_handle_closed_after=None,
        close_attempted=False, physical_handle_closed=False, primary_failure=None, secondary_failures=[],
        actual_authority=False, native_entry_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False, automatic_retries=0)
    primary = None; stage = 'native_loader'; api = None; safe_close = False
    def failed(label, error):
        nonlocal primary
        value = error_record(label, error)
        if primary is None: primary = error; observation['primary_failure'] = value
        else: observation['secondary_failures'].append(value)
    def returned(label, value, last_error, values):
        observation['calls'].append(dict(stage=label, status='RETURNED', return_value=value,
            last_error=last_error, values=values, exception=None))
    def raised(label, error, values):
        observation['calls'].append(dict(stage=label, status='RAISED', return_value=None,
            last_error=None, values=values, exception=error_record(label, error)))
        failed(label, error)
    try:
        api = _windows(); c, w, kernel = api; original = int(handle)
        stage = STAGES[0]; flags = w.DWORD(); c.set_last_error(0)
        result = kernel.GetHandleInformation(w.HANDLE(original), c.byref(flags)); error = c.get_last_error()
        returned(stage, result, error, dict(flags=int(flags.value)))
        if result != 1: raise c.WinError(error)
        stage = STAGES[1]; c.set_last_error(0); pid = kernel.GetProcessId(w.HANDLE(original)); error = c.get_last_error()
        returned(stage, pid, error, {})
        if not pid: raise c.WinError(error)
        require(pid == process.pid, 'Original native handle PID equals this exact Popen')
        stage = STAGES[2]; birth, exited, cpu_kernel, cpu_user = w.FILETIME(), w.FILETIME(), w.FILETIME(), w.FILETIME()
        c.set_last_error(0)
        result = kernel.GetProcessTimes(w.HANDLE(original), c.byref(birth), c.byref(exited), c.byref(cpu_kernel), c.byref(cpu_user)); error = c.get_last_error()
        native_birth = (int(birth.dwHighDateTime) << 32) | int(birth.dwLowDateTime)
        native_exit = (int(exited.dwHighDateTime) << 32) | int(exited.dwLowDateTime)
        returned(stage, result, error, dict(create_time_100ns=native_birth, exit_time_100ns=native_exit))
        if result != 1: raise c.WinError(error)
        require(native_birth > 0, 'Original native process birth observed')
        observation['original_process']['native_create_time_100ns'] = native_birth
        stage = STAGES[3]; c.set_last_error(0)
        result = kernel.WaitForSingleObject(w.HANDLE(original), 0); error = c.get_last_error()
        returned(stage, result, error, {})
        if result == (1 << 32) - 1: raise c.WinError(error)
        require(result == 0, 'Original process handle independently signaled terminated; zero-timeout observation')
        stage = STAGES[4]; code = w.DWORD(); c.set_last_error(0)
        result = kernel.GetExitCodeProcess(w.HANDLE(original), c.byref(code)); error = c.get_last_error()
        returned(stage, result, error, dict(exit_code=int(code.value)))
        if result != 1: raise c.WinError(error)
        require(int(code.value) == process.returncode, 'Original native terminated status matches original Popen')
        stage = 'original_object_stability'
        require(process._handle is handle and process.pid == observation['original_process']['pid']
                and process.returncode == observation['original_process']['returncode'] and handle.closed is False,
                'Original Popen and Handle objects unchanged before close')
        safe_close = True
    except BaseException as error:
        if stage in STAGES and (not observation['calls'] or observation['calls'][-1]['stage'] != stage):
            values = dict(flags=0) if stage.startswith('GetHandleInformation.') else (
                dict(create_time_100ns=0, exit_time_100ns=0) if stage == 'GetProcessTimes.before' else (
                dict(exit_code=0) if stage == 'GetExitCodeProcess.before' else {}))
            raised(stage, error, values)
        else: failed(stage, error)
    finally:
        if safe_close:
            observation['close_attempted'] = True
            try:
                handle.Close(); returned(STAGES[5], None, None, {})
            except BaseException as error: raised(STAGES[5], error, {})
            try:
                closed = handle.closed
                observation['python_handle_closed_after'] = closed
                returned(STAGES[6], closed, None, {})
                require(type(closed) is bool and closed is True, 'Correct public CPython Handle.closed after close')
            except BaseException as error:
                if not observation['calls'] or observation['calls'][-1]['stage'] != STAGES[6]: raised(STAGES[6], error, {})
                else: failed(STAGES[6], error)
            try:
                c, w, kernel = api; flags = w.DWORD(); c.set_last_error(0)
                result = kernel.GetHandleInformation(w.HANDLE(int(handle)), c.byref(flags)); error = c.get_last_error()
                returned(STAGES[7], result, error, dict(flags=int(flags.value)))
                observation['physical_handle_closed'] = result == 0 and error == 6
                require(observation['physical_handle_closed'], 'Original physical handle INVALID_HANDLE independently observed')
            except BaseException as error:
                if not observation['calls'] or observation['calls'][-1]['stage'] != STAGES[7]: raised(STAGES[7], error, dict(flags=0))
                else: failed(STAGES[7], error)
    if primary is not None: raise _preserve_failure(primary, observation)
    observation['status'] = SUCCESS
    try:
        validate_close_observation(observation)
    except BaseException as error:
        observation['status'] = FAILURE; failed('typed_observation_validation', error)
        raise _preserve_failure(primary, observation)
    return observation


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', native_calls=0, process_launches=0,
        future_producer_connected=False, previous_native_attempt_retried=False, metadata_validation_only=True,
        actual_authority=False, native_entry_authority=False, gpu_capability_issued=False,
        model_calls=0, arrays_decoded=False, automatic_retries=0)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']): return 2
    print(json.dumps(describe(), sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
