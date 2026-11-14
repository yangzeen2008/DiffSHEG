"""Fixed in-process NVML target observation; default performs no native work.

This observer creates no process and grants no model or full-job authority.
Only the canonical current init entry may load its captured absolute NVML DLL.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import weakref

ROOT = Path(__file__).absolute().parents[1]
DLL_PATH = 'C:/Windows/System32/nvml.dll'
SCHEMA = 'development_sampling_native_gpu_target_v2'
_KEY = object()
_OBSERVATIONS = weakref.WeakKeyDictionary()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _verify_dll(snapshot, check):
    require(type(snapshot) is dict and set(snapshot) == {'path','identity','bytes','sha256'}
            and snapshot['path'] == DLL_PATH, 'Fixed original NVML DLL snapshot')
    path = Path(DLL_PATH)
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode)
                and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'No NVML reparse ancestry')
    require(stat.S_ISREG(info.st_mode) and _identity(info) == snapshot['identity']
            and info.st_size == snapshot['bytes'] and 0 < info.st_size <= 4 << 20,
            'Original bounded NVML DLL inode and identity')
    check()
    with path.open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == snapshot['identity'], 'Opened original DLL')
        raw = stream.read((4 << 20) + 1)
        require(_identity(os.fstat(stream.fileno())) == snapshot['identity'], 'Stable original DLL handle')
    require(len(raw) == snapshot['bytes'] and hashlib.sha256(raw).hexdigest() == snapshot['sha256']
            and _identity(path.lstat()) == snapshot['identity'], 'Original NVML raw SHA')
    check()


class TargetObservation:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is TargetObservation and key is _KEY, 'Actual NVML observation factory only')
        return super().__new__(cls)

    def receipt(self):
        require(type(self) is TargetObservation and self in _OBSERVATIONS, 'Registered target observation')
        return copy.deepcopy(_OBSERVATIONS[self]['receipt'])


def select_device(capability, monitor):
    from assets import development_sampling_model_init_admission_v13 as admission
    from assets import development_sampling_actual_model_monitor_v13 as monitors
    permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
    monitors.require_model_init_monitor(monitor, capability)
    require(admission.target_observation(capability) is None, 'One original NVML target attempt')
    admission.spend_target_attempt(capability)
    entry = admission.native_entry(capability)
    snapshot = entry.protocol['gpu_target_snapshot']
    check = lambda: monitor.check('nvml_original_dll')
    _verify_dll(snapshot, check)
    import ctypes
    library = monitor.action('nvml_captured_library_load',
        lambda: ctypes.CDLL(DLL_PATH, use_last_error=True))
    calls = []
    original_error = None
    shutdown_error = None
    handle = ctypes.c_void_p()

    def invoke(name, argtypes, args, *, arguments=None, cleanup=False):
        function = getattr(library, name)
        function.argtypes, function.restype = argtypes, ctypes.c_int
        row = dict(api=name,arguments={} if arguments is None else copy.deepcopy(arguments),
                   result=None,cleanup=cleanup,stage='PRECALL',before_sample=None,after_sample=None)
        calls.append(row)
        if not cleanup:
            monitor.check('nvml:'+name+':before')
        sample_errors = []
        def observe(stage):
            if not cleanup:
                row[stage+'_sample'] = entry.sample()
                return
            # Clock failures are evidence, never permission to skip owned shutdown.
            try:
                row[stage+'_sample'] = entry.cleanup_sample('nvml_shutdown:'+stage)
            except BaseException as error:
                sample_errors.append(error)
                row[stage+'_sample_failure'] = dict(type=type(error).__name__,message=str(error)[:1024])
        observe('before')
        row['stage'] = 'ENTERED'
        result = int(function(*args))
        row.update(result=result,stage='RETURNED')
        observe('after')
        require(result == 0, 'Original NVML success required: ' + name)
        if sample_errors:
            raise sample_errors[0]
        if not cleanup:
            monitor.check('nvml:'+name+':after')

    def text_call(name, bound, *, device):
        buffer = ctypes.create_string_buffer(bound)
        if device:
            invoke(name, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_uint],
                   [handle, buffer, bound],arguments=dict(device_handle=handle.value,buffer_capacity=bound))
        else:
            invoke(name, [ctypes.POINTER(ctypes.c_char), ctypes.c_uint], [buffer, bound],
                   arguments=dict(buffer_capacity=bound))
        require(b'\0' in buffer.raw, 'Terminated bounded NVML text')
        value = buffer.value.decode('ascii')
        require(0 < len(value) < bound, 'Nonempty bounded NVML text')
        return value

    try:
        invoke('nvmlInit_v2', [], [])
        invoke('nvmlDeviceGetHandleByUUID', [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
               [permission['identity']['gpu_uuid'].encode('ascii'), ctypes.byref(handle)],
               arguments=dict(gpu_uuid=permission['identity']['gpu_uuid']))
        require(handle.value is not None and handle.value > 0, 'Original NVML device handle')
        calls[-1]['output_device_handle'] = handle.value
        index = ctypes.c_uint()
        invoke('nvmlDeviceGetIndex',[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint)],
               [handle,ctypes.byref(index)],arguments=dict(device_handle=handle.value))
        calls[-1]['output_index'] = int(index.value)
        chosen = dict(index=int(index.value), uuid=text_call('nvmlDeviceGetUUID', 96, device=True),
                      name=text_call('nvmlDeviceGetName', 96, device=True),
                      driver=text_call('nvmlSystemGetDriverVersion', 80, device=False))
        # NVML's observed index is separate from the masked logical CUDA index 0.
        require(chosen['uuid'] == permission['identity']['gpu_uuid']
                and chosen['name'] == permission['identity']['gpu_name'], 'Current physical UUID/name join')
    except BaseException as error:
        original_error = error
    finally:
        # The after-check may fail after a successful init API return.
        # Its original return, not completion of invoke(), owns shutdown.
        if any(row['api'] == 'nvmlInit_v2' and row['result'] == 0 for row in calls):
            try:
                invoke('nvmlShutdown', [], [], cleanup=True)
            except BaseException as error:
                shutdown_error = error
    if original_error is not None:
        original_error.nvml_calls = calls
        original_error.nvml_shutdown_secondary = shutdown_error
        raise original_error
    if shutdown_error is not None:
        shutdown_error.nvml_calls = calls
        raise shutdown_error
    _verify_dll(snapshot, check)
    token = TargetObservation(_KEY)
    _OBSERVATIONS[token] = dict(capability=capability, chosen=copy.deepcopy(chosen),
        receipt=dict(schema=SCHEMA, status='CURRENT_NVML_TARGET_OBSERVED', fixture_only=False,
            chosen=copy.deepcopy(chosen), dll_snapshot=copy.deepcopy(snapshot), calls=calls,
            nvml_shutdown_returned=True, process_launches=0, full_job_authority=False,
            cuda_uuid_directly_observed=False, logical_index_via_uuid_mask=0,
            nvml_may_initialize_additional_gpus=True, dll_unload_independently_observed=False))
    admission.register_target_observation(capability, token)
    return copy.deepcopy(chosen)


def require_target_observation(token, capability):
    require(type(token) is TargetObservation and token in _OBSERVATIONS
            and _OBSERVATIONS[token]['capability'] is capability, 'Original canonical current target token')
    return copy.deepcopy(_OBSERVATIONS[token]['chosen'])


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', native_calls=0,
                process_launches=0, model_calls=0, output_written=False)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(describe(), sort_keys=True))
