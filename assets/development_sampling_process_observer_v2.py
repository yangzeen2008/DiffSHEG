"""Explicit E203 CPU process observer; never Job, model or GPU admission.

This copies the original observer's process/birth/alive/image/argv/RSS and
checked-close path, replacing only the psutil whole-machine parent-PID lookup.
Each parent PID comes from ProcessBasicInformation on that same held handle.
Microsoft documents this as an internal, changeable API. Unsupported layouts,
access failures and partial results are rejected without fallback or reopening
with stronger rights. DLL/function/type definitions may be cached; process
values are never cached. Import and describe perform no I/O or native calls.
"""
import copy
import os

SCHEMA = 'development_sampling_process_observer_v2'
MICROSOFT_REFERENCE = 'https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntqueryinformationprocess'
MAX_PID = (1 << 32) - 1
_QUERY_API = None


class ProcessObservationError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise ProcessObservationError(message)


def _pid(value, *, parent=False):
    _require(type(value) is int and (0 if parent else 1) <= value <= MAX_PID,
             'Exact DWORD process ID, never bool')
    return value


def _handle(value):
    _require(type(value) is int and 0 < value <= (1 << 64) - 1
             and all(value != (1 << bits) - offset for bits in (32, 64) for offset in range(1, 6)),
             'Exact positive held process handle, never bool; no known process/thread/token pseudohandles')
    return value


def _birth(value):
    _require(type(value) is int and 0 < value <= (1 << 63) - 1, 'Exact original native birth')
    return value


def _expected_layout(pointer_bits):
    _require(type(pointer_bits) is int and pointer_bits in (32, 64), 'Supported exact Windows pointer width')
    offsets = (0, 8, 16, 24, 32, 40) if pointer_bits == 64 else (0, 4, 8, 12, 16, 20)
    fields = ('ExitStatus', 'PebBaseAddress', 'AffinityMask', 'BasePriority',
              'UniqueProcessId', 'InheritedFromUniqueProcessId')
    return dict(pointer_bits=pointer_bits, bytes=48 if pointer_bits == 64 else 24,
                alignment=pointer_bits // 8, offsets=dict(zip(fields, offsets)),
                ntstatus_bytes=4, ulong_bytes=4, process_information_class=0)


def _layout(c):
    # Fixed-width Windows LONG/ULONG plus naturally aligned pointer-sized fields.
    class BasicInformation(c.Structure):
        _fields_ = [('ExitStatus', c.c_int32), ('PebBaseAddress', c.c_void_p),
                    ('AffinityMask', c.c_size_t), ('BasePriority', c.c_int32),
                    ('UniqueProcessId', c.c_size_t), ('InheritedFromUniqueProcessId', c.c_size_t)]
    expected = _expected_layout(c.sizeof(c.c_void_p) * 8)
    _require(c.sizeof(c.c_int32) == c.sizeof(c.c_uint32) == 4
             and c.sizeof(c.c_size_t) == c.sizeof(c.c_void_p)
             and c.sizeof(BasicInformation) == expected['bytes']
             and c.alignment(BasicInformation) == expected['alignment']
             and {name: getattr(BasicInformation, name).offset for name in expected['offsets']}
             == expected['offsets'], 'Exact natural Windows ProcessBasicInformation layout')
    return BasicInformation, expected


def _load_query_api():
    global _QUERY_API
    _require(os.name == 'nt', 'Explicit Windows ProcessBasicInformation only')
    if _QUERY_API is None:
        import ctypes as c
        _require(c.sizeof(c.c_long) == c.sizeof(c.c_ulong) == 4, 'Windows LLP64 or ILP32 ABI')
        structure, layout = _layout(c)
        dll = c.WinDLL('ntdll.dll', use_last_error=True)
        function = getattr(dll, 'NtQueryInformationProcess', None)
        _require(function is not None, 'NtQueryInformationProcess unavailable; no fallback')
        function.argtypes = [c.c_void_p, c.c_int32, c.c_void_p, c.c_uint32, c.POINTER(c.c_uint32)]
        function.restype = c.c_int32
        _QUERY_API = (c, structure, function, layout, dll)
    return _QUERY_API


def _native():
    from assets import development_sampling_native_custody_v4 as native
    return native


def validate_basic_information_result(value, *, expected_pid, pointer_bits):
    """Pure typed result validation, not a handle proof or execution capability."""
    _pid(expected_pid); layout = _expected_layout(pointer_bits)
    fields = {'ntstatus', 'return_length', 'buffer_bytes', 'unique_process_id', 'parent_pid', 'exit_status'}
    _require(type(value) is dict and set(value) == fields, 'Closed ProcessBasicInformation result')
    _require(type(value['ntstatus']) is int and -(1 << 31) <= value['ntstatus'] < (1 << 31)
             and value['ntstatus'] == 0, 'Exact STATUS_SUCCESS; no weak or fallback result')
    _require(type(value['return_length']) is int and type(value['buffer_bytes']) is int
             and value['return_length'] == value['buffer_bytes'] == layout['bytes'],
             'Full exact native result length')
    _pid(value['unique_process_id']); _pid(value['parent_pid'], parent=True)
    _require(value['unique_process_id'] == expected_pid, 'Held native result PID must match original expected PID')
    _require(type(value['exit_status']) is int and value['exit_status'] == 259,
             'Native basic result process is still active')
    return copy.deepcopy(value)


def query_parent_pid(api, handle, expected_pid, *, expected_birth):
    """Fresh same-handle parent facts, bracketed by original PID/birth/alive checks."""
    _handle(handle); _pid(expected_pid); _birth(expected_birth)
    _require(type(api) is tuple and len(api) == 3, 'Original explicit process API tuple')
    native = _native()
    facts = dict(schema=SCHEMA, status='PARENT_QUERY_PENDING', original_handle=handle,
                 expected_pid=expected_pid, expected_birth=expected_birth, native_birth_before=None,
                 native_birth_after=None, result=None, layout=None, actual_authority=False,
                 process_values_cached=False, psutil_ppid_called=False, fallback_used=False,
                 stronger_access_reopen=False, scientific_completion=False,
                 microsoft_internal_api=True, microsoft_reference=MICROSOFT_REFERENCE)
    try:
        before = native._native_birth(api, handle, expected_pid)
        facts['native_birth_before'] = before
        _require(before == expected_birth, 'Original process birth before parent query')
        c, structure, function, layout, dll = _load_query_api()
        _require(handle < (1 << layout['pointer_bits']), 'Held handle fits current Windows pointer width')
        facts['layout'] = copy.deepcopy(layout)
        output = structure(); returned = c.c_uint32()
        status = function(c.c_void_p(handle), 0, c.byref(output), layout['bytes'], c.byref(returned))
        value = dict(ntstatus=status, return_length=int(returned.value), buffer_bytes=layout['bytes'],
                     unique_process_id=int(output.UniqueProcessId),
                     parent_pid=int(output.InheritedFromUniqueProcessId), exit_status=int(output.ExitStatus))
        facts['result'] = copy.deepcopy(value)
        validate_basic_information_result(value, expected_pid=expected_pid, pointer_bits=layout['pointer_bits'])
        after = native._native_birth(api, handle, expected_pid)
        facts['native_birth_after'] = after
        _require(after == before == expected_birth, 'Same original process birth after parent query')
        facts['status'] = 'FRESH_SAME_HANDLE_PARENT_QUERY_VERIFIED_CPU_ONLY'
        return facts
    except BaseException as error:
        facts.update(status='PARENT_QUERY_FAILED', failure_type=type(error).__name__, failure_message=str(error)[:1024])
        error.process_basic_information_receipt = copy.deepcopy(facts)
        raise


def _observe(psutil, api, pid, handle):
    _pid(pid)
    if handle is not None:
        _handle(handle)
    _require(type(api) is tuple and len(api) == 3, 'Original explicit process API tuple')
    native = _native()
    process = psutil.Process(pid)  # Fresh object every observation, never a cross-round cache.
    owned = handle is None
    if owned:
        c, w, k = api; handle = native._checked(k.OpenProcess(0x1000, False, pid), c)
    primary = None; parent_facts = None
    try:
        _handle(handle)
        native_birth = native._native_birth(api, handle, pid)
        parent_facts = query_parent_pid(api, handle, pid, expected_birth=native_birth)
        result = dict(pid=pid, create_time=float(process.create_time()), executable=process.exe(),
                      parent_pid=parent_facts['result']['parent_pid'], native_create_time_100ns=native_birth)
        native._validate_identity(result)
        argv, rss = process.cmdline(), int(process.memory_info().rss)
        terminal_birth = native._native_birth(api, handle, pid)
        _require(terminal_birth == native_birth, 'Original process birth/alive after image, argv and RSS')
        parent_facts['native_birth_after_observer'] = terminal_birth
        return (result, argv, rss), parent_facts
    except BaseException as error:
        primary = error
        if parent_facts is not None:
            error.process_observer_parent_receipt = copy.deepcopy(parent_facts)
        raise
    finally:
        if owned:
            c, w, k = api
            try:
                native._checked(k.CloseHandle(w.HANDLE(handle)), c)
            except BaseException as close_error:
                if primary is None:
                    if parent_facts is not None:
                        close_error.process_observer_parent_receipt = copy.deepcopy(parent_facts)
                    raise
                # Preserve the exact original first exception and original
                # close-failure field contract, with no second CloseHandle call.
                primary.native_observer_close_failure = dict(
                    schema='development_sampling_native_observer_close_failure_v3',
                    observer_pid=pid, original_handle=int(handle), close_handle_checked=False,
                    close_failure_type=type(close_error).__name__, primary_failure_type=type(primary).__name__)


def observe_process(psutil, api, pid, *, handle=None):
    """Return the original (identity, argv, RSS) tuple from one full observation."""
    observation, facts = _observe(psutil, api, pid, handle)
    return observation


def observe_process_with_receipt(psutil, api, pid, *, handle=None):
    """Return (original three-tuple, current parent-query facts) with no reread."""
    return _observe(psutil, api, pid, handle)


def describe():
    return dict(schema=SCHEMA, default_file_reads=0, default_native_calls=0,
                process_launches=0, jobs_created=0, model_calls=0, gpu_calls=0,
                actual_authority=False, execution_ready=False, scientific_completion=False,
                process_information_class=0, supported_pointer_bits=[32, 64],
                result_bytes={'32':24, '64':48}, parent_pid_values_cached=False,
                static_dll_function_type_cache_only=True, psutil_ppid_called=False,
                microsoft_internal_api=True, unavailable_or_changed_api_is_failure=True,
                silent_fallback=False, stronger_access_reopen=False, microsoft_reference=MICROSOFT_REFERENCE)
