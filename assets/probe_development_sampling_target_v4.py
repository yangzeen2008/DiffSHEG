"""Owned E178 current-device query; static default never touches a GPU.

Only an explicit prepared dispatch enters a fresh native owned worker. The
worker queries NVIDIA metadata, binds the selected physical UUID before Torch
initialization, sets and reads deterministic evaluation flags, and never loads
a model/checkpoint or archive. Parent publication requires native cleanup and
the exact observed descendant PID/create-time, including venv launchers.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_admission_v4 as gate

SCHEMA = 'development_sampling_target_dispatch_v1'
WORKER_SCHEMA = 'development_sampling_target_worker_capture_v1'
SELF_REL = gate.PRODUCERS['target']
SUPERVISOR_REL = gate.PRODUCERS['owned_stop_wall']
DISPATCH_PATH = gate.PROOF_ROOT + '/target_dispatch.json'
OUTPUT_PATH = gate.PROOF_ROOT + '/target_worker'
WORKER_ARTIFACT = 'target_worker_capture.json'
CAPS = dict(wall_seconds=60, rss_bytes=1 << 30, export_bytes=1 << 20)
WINDOWS_BOOT_IDENTITY_POLICY = 'NT_SYSTEM_TIMEOFDAY_48B_EXACT_BOOTTIME_FILETIME100NS_V1'


def utc(seconds):
    return datetime.fromtimestamp(int(seconds), timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def validate_dispatch(value, *, root=ROOT):
    gate.json_value(value)
    gate.keys(value, ('schema','fixture_only','kind','issued_utc','expires_utc','context_nonce','session_id',
        'physical_device_index','context','producer_binding','supervisor_binding','admission_verifier_binding','caps'),
        'Exact prepared target dispatch')
    gate.require(value['schema'] == SCHEMA and value['kind'] == 'target' and value['fixture_only'] is False,
        'Only prepared real target query')
    gate.fresh(value, time.time())
    gate.require(type(value['context_nonce']) is str and re.fullmatch('[0-9a-f]{32}', value['context_nonce']) is not None,
        'Prepared target context nonce')
    gate.require(type(value['session_id']) is str and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', value['session_id']) is not None,
        'Prepared canonical session UUID')
    gate.integer(value['physical_device_index'], 0, 63)
    gate.require(gate.exact(value['caps'], CAPS), 'Target inclusive caps cannot change')
    gate.context_shape(value['context'])
    gate.require(gate.exact(value['context'], gate.load_context(root)), 'Current E175/E176 context differs')
    for key, rel in [('producer_binding',SELF_REL),('supervisor_binding',SUPERVISOR_REL),
        ('admission_verifier_binding',gate.VERIFIER_REL)]:
        gate.binding_shape(value[key], expected_path=rel, maximum=gate.MAX_METADATA_BYTES)
        gate.verify_binding(value[key], root, maximum=gate.MAX_METADATA_BYTES)
    return value


def make_dispatch(*, context_nonce, session_id, physical_device_index=0, root=ROOT):
    """Prepare dictionary only; caller must explicitly review and save it."""
    now = int(time.time())
    value = dict(schema=SCHEMA, fixture_only=False, kind='target', issued_utc=utc(now), expires_utc=utc(now+300),
        context_nonce=context_nonce, session_id=session_id, physical_device_index=physical_device_index,
        context=gate.load_context(root), producer_binding=gate.metadata_binding(SELF_REL,root),
        supervisor_binding=gate.metadata_binding(SUPERVISOR_REL,root),
        admission_verifier_binding=gate.metadata_binding(gate.VERIFIER_REL,root), caps=copy.deepcopy(CAPS))
    return validate_dispatch(value, root=root)


def parse_nvidia_rows(raw, selected_index):
    """Pure parser for bounded nvidia-smi CSV capture; no device access."""
    gate.integer(selected_index, 0, 63)
    gate.require(type(raw) is str and 0 < len(raw.encode('utf8')) <= 16384, 'Bounded NVIDIA query capture')
    rows = []
    for line in raw.strip().splitlines():
        values = [v.strip() for v in line.split(',')]
        gate.require(len(values) == 4 and re.fullmatch(r'\d{1,2}', values[0]) is not None, 'Exact NVIDIA index/UUID/name/driver fields')
        index = int(values[0]); gate.integer(index, 0, 63)
        gate.require(re.fullmatch('GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', values[1]) is not None,
            'Full physical NVIDIA GPU UUID')
        gate.require(0 < len(values[2]) <= 128 and 0 < len(values[3]) <= 128, 'Concrete NVIDIA name/driver')
        rows.append(dict(index=index, uuid=values[1], name=values[2], driver=values[3]))
    gate.require(0 < len(rows) <= 64 and len({v['index'] for v in rows}) == len(rows)
        and len({v['uuid'] for v in rows}) == len(rows), 'Unique bounded physical device enumeration')
    chosen = [row for row in rows if row['index'] == selected_index]
    gate.require(len(chosen) == 1, 'Requested physical GPU is present')
    return chosen[0]


def decode_windows_boot_filetime(raw, *, status, returned_bytes):
    """Strict current Windows native layout: no estimated uptime or tolerance.

Microsoft exposes NtQuerySystemInformation and the 48-byte TimeOfDay buffer,
but treats the members as opaque. This explicit layout is therefore guarded
by exact success/size and sane signed FILETIME bounds; unsupported layouts
fail closed. BootTime is used as an integer, never converted to float seconds.
"""
    gate.require(type(status) is int and status == 0, 'Native boot query STATUS_SUCCESS required')
    gate.require(type(returned_bytes) is int and returned_bytes == 48
        and type(raw) is bytes and len(raw) == 48, 'Exact native time-of-day 48-byte layout')
    boot = int.from_bytes(raw[0:8], 'little', signed=True)
    current = int.from_bytes(raw[8:16], 'little', signed=True)
    gate.require(116444736000000000 < boot <= current < (1 << 63), 'Native signed BootTime/CurrentTime FILETIME bounds')
    return boot


def windows_boot_filetime():
    """Explicit CPU native query; dynamic linking as required by Microsoft."""
    gate.require(os.name == 'nt', 'Windows native boot identity only')
    import ctypes
    from ctypes import wintypes
    query = ctypes.WinDLL('ntdll.dll').NtQuerySystemInformation
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
    query.restype = ctypes.c_long  # NTSTATUS is a signed 32-bit Windows LONG.
    buffer = (ctypes.c_ubyte * 48)(); returned = wintypes.ULONG()
    status = int(query(3, ctypes.byref(buffer), 48, ctypes.byref(returned)))  # SystemTimeOfDayInformation.
    return decode_windows_boot_filetime(bytes(buffer), status=status, returned_bytes=int(returned.value))


def windows_boot_uuid(machine, boot_filetime):
    gate.require(type(machine) is str and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',machine) is not None,
        'Canonical machine identity for native boot UUID')
    gate.integer(boot_filetime, 116444736000000001, (1 << 63)-1)
    return str(uuid.uuid5(uuid.NAMESPACE_OID, machine+':bootfiletime100ns:'+str(boot_filetime)))


def current_host_boot_identity():
    """Machine identity stays hashed; boot identity is stable within this boot."""
    if sys.platform.startswith('linux'):
        machine = Path('/etc/machine-id').read_text(encoding='ascii').strip().lower()
        gate.require(re.fullmatch('[0-9a-f]{32}', machine) is not None, 'Linux machine ID')
        boot = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip().lower()
    elif os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\Cryptography', 0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            machine = str(winreg.QueryValueEx(key, 'MachineGuid')[0]).strip().lower()
        gate.require(re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', machine) is not None, 'Windows MachineGuid')
        boot = windows_boot_uuid(machine, windows_boot_filetime())
    else:
        raise gate.AdmissionError('Only native Windows/Linux target ownership')
    gate.require(re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', boot) is not None, 'Canonical boot UUID')
    return hashlib.sha256((sys.platform + ':' + machine).encode('ascii')).hexdigest(), boot


def query_device(dispatch, *, check):
    """Actual current GPU path. Only called inside an owned explicit worker."""
    check()
    gate.require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Fresh target worker before device binding')
    import subprocess
    # Full UUID masking binds logical CUDA device 0 to the independently queried
    # physical GPU. This avoids confusing CUDA/NVML ordinal or visibility order.
    query = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader,nounits'],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=max(.001, min(10., check())), shell=False)
    check(); chosen = parse_nvidia_rows(query.stdout, dispatch['physical_device_index'])
    gate.require(len(query.stderr.encode('utf8')) <= 16384, 'Bounded NVIDIA stderr')
    os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    check(); gate.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one bound visible physical GPU')
    torch.cuda.set_device(0)
    gate.require(torch.cuda.get_device_name(0) == chosen['name'], 'CUDA name joins physical NVIDIA UUID selection')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    flags = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        allow_tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        training=False, grad_enabled=torch.is_grad_enabled())
    host, boot = current_host_boot_identity(); check()
    gate.require(torch.version.cuda is not None and torch.backends.cudnn.version() is not None,
        'Concrete CUDA/cuDNN software')
    identity = dict(host_id=host, boot_id=boot, session_id=dispatch['session_id'], gpu_uuid=chosen['uuid'],
        device_index=0, gpu_name=chosen['name'], software=dict(python='.'.join(map(str,sys.version_info[:3])),
            torch=str(torch.__version__), cuda=str(torch.version.cuda), cudnn=str(torch.backends.cudnn.version()), driver=chosen['driver']),
        deterministic_flags=flags, model_sha256=gate.EXPECTED_ENCODER, checkpoint_sha256=gate.EXPECTED_CHECKPOINT,
        **{key:copy.deepcopy(dispatch['context'][key]) for key in ('input_bank','data_card','clips','protocol','source_bindings')})
    gate.identity_shape(identity, dispatch['context']); check()
    return identity


def worker(dispatch_path=DISPATCH_PATH):
    nonce = os.environ.get('DIFFSHEG_OWNER_NONCE', '')
    gate.require(re.fullmatch('[0-9a-f]{32}', nonce) is not None, 'Owned target nonce required')
    gate.require(gate.exact(json.loads(os.environ['DIFFSHEG_OWNER_CAPS_JSON']), CAPS), 'Inherited complete typed target caps')
    owner_pid = int(os.environ['DIFFSHEG_OWNER_PID']); gate.integer(owner_pid, 1)
    import psutil  # Explicit worker only, after the owned nonce/caps gate.
    process = psutil.Process(os.getpid()); owner = psutil.Process(owner_pid)
    gate.require(owner_pid != os.getpid() and owner.create_time() <= process.create_time()
        and owner_pid in {p.pid for p in process.parents()}, 'Current actual owned parent ancestry')
    gate.require(owner.create_time() == float(os.environ['DIFFSHEG_OWNER_CREATE_TIME']), 'Current parent PID/create-time pair')
    started = float(os.environ['DIFFSHEG_OWNER_STARTED_MONOTONIC']); wall = float(os.environ['DIFFSHEG_OWNER_WALL_SECONDS'])
    gate.require(math.isfinite(started) and type(wall) is float and wall == CAPS['wall_seconds']
        and 0 <= time.monotonic()-started < wall, 'Inherited target deadline')
    output = Path(os.environ['DIFFSHEG_OWNER_OUTPUT_DIR'])
    gate.require(output == gate.confined(OUTPUT_PATH), 'Fixed owned target output')
    print(json.dumps(dict(schema='development_sampling_owned_worker_identity_v1', nonce=nonce,
        owner_pid=owner_pid, pid=os.getpid())), flush=True)
    def check():
        remaining = started + wall - time.monotonic()
        gate.require(remaining > 0 and not (output/'stop_requested.json').exists(), 'Inclusive owned target deadline/stop')
        return remaining
    check(); gate.require(dispatch_path == DISPATCH_PATH, 'Fixed target dispatch path')
    dispatch_binding = gate.metadata_binding(DISPATCH_PATH)
    dispatch = validate_dispatch(gate.strict_json(gate.confined(DISPATCH_PATH)))
    identity = query_device(dispatch, check=check)
    gate.require(gate.exact(validate_dispatch(dispatch), dispatch), 'Dispatch/source changed during target query')
    gate.verify_binding(dispatch_binding, maximum=gate.MAX_METADATA_BYTES)
    value = dict(schema=WORKER_SCHEMA, status='CURRENT_DEVICE_QUERIED_PARENT_CLEANUP_PENDING', fixture_only=False,
        nonce=nonce, owner=dict(pid=owner_pid, create_time=owner.create_time()),
        worker=dict(pid=os.getpid(), create_time=process.create_time()), dispatch_binding=dispatch_binding,
        context_nonce=dispatch['context_nonce'], identity=identity,
        observations=dict(actual_device_query=True, model_calls=0, checkpoint_read=False, archive_read=False))
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    gate.require(len(raw) < CAPS['export_bytes']-65536, 'Bounded target capture with terminal reserve'); check()
    path = output/WORKER_ARTIFACT
    with path.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    check()
    return value


def validate_worker_capture(value, dispatch, capture):
    gate.keys(value, ('schema','status','fixture_only','nonce','owner','worker','dispatch_binding','context_nonce',
        'identity','observations'), 'Exact target worker capture')
    gate.require(value['schema'] == WORKER_SCHEMA and value['status'] == 'CURRENT_DEVICE_QUERIED_PARENT_CLEANUP_PENDING'
        and value['fixture_only'] is False and value['nonce'] == capture['nonce']
        and value['context_nonce'] == dispatch['context_nonce'], 'Actual target owner/dispatch nonce')
    gate.require(gate.exact(value['owner'], capture['supervisor']['owner'])
        and gate.exact(value['worker'], capture['supervisor']['worker']), 'Actual target descendant PID/create-time join')
    gate.identity_shape(value['identity'], dispatch['context'])
    gate.require(value['identity']['session_id'] == dispatch['session_id'], 'Prepared target session join')
    gate.require(gate.exact(value['observations'], dict(actual_device_query=True, model_calls=0, checkpoint_read=False, archive_read=False)),
        'Actual target observations')


def _revoke_created(created, nonce, *, root):
    """Move only this invocation's exclusive fixed files to rejected history."""
    errors = []
    for path, identity in reversed(created):
        try:
            fixed = gate.confined(path.relative_to(root).as_posix(),root)
            gate.require(fixed == path and path.parent.resolve().is_relative_to(Path(root).resolve()),
                'Checked absolute owned publication path')
            if not path.exists():
                continue
            current = path.stat()
            gate.require((current.st_dev,current.st_ino) == identity, 'Never move a replaced/unowned publication')
            rejected = path.with_name(path.stem+'.rejected.'+nonce+'.json')
            gate.require(rejected.parent == path.parent and not rejected.exists(), 'Fresh same-directory rejected history')
            gate.confined(rejected.relative_to(root).as_posix(),root)
            path.rename(rejected)
        except BaseException as error:
            errors.append(repr(error))
    gate.require(not errors, 'Owned publication revocation incomplete: '+'; '.join(errors))


def _publish_target(record, raw_capture, capture, *, final_check, root=ROOT):
    """CPU-testable parent publication; any failed step revokes created files."""
    raw_path = gate.confined(gate.PROOF_ROOT+'/target_capture.json',root)
    proof_path = gate.confined(gate.PROOF_PATHS['target'],root)
    gate.require(not raw_path.exists() and not proof_path.exists(), 'Target proof namespace is fresh; no overwrite')
    gate.require(type(capture['nonce']) is str and re.fullmatch('[0-9a-f]{32}',capture['nonce']) is not None,
        'Owned publication nonce')
    created = []
    value = copy.deepcopy(record)
    try:
        final_check()
        raw_bytes = (json.dumps(raw_capture,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
        gate.require(len(raw_bytes) <= gate.MAX_METADATA_BYTES, 'Bounded parent target proof capture')
        with raw_path.open('xb') as stream:
            stat = os.fstat(stream.fileno()); created.append((raw_path,(stat.st_dev,stat.st_ino)))
            stream.write(raw_bytes); stream.flush(); os.fsync(stream.fileno())
        value['raw_capture'] = gate.metadata_binding(raw_path.relative_to(root).as_posix(),root)
        proof_bytes = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
        gate.require(capture['supervisor']['aggregate_encoded_bytes']+len(raw_bytes)+len(proof_bytes) < CAPS['export_bytes'],
            'Target aggregate worker/parent export cap')
        final_check()
        with proof_path.open('xb') as stream:
            stat = os.fstat(stream.fileno()); created.append((proof_path,(stat.st_dev,stat.st_ino)))
            stream.write(proof_bytes); stream.flush(); os.fsync(stream.fileno())
        gate.verify_binding(value['raw_capture'],root,maximum=gate.MAX_METADATA_BYTES)
        final_check()
        proof_binding = gate.metadata_binding(gate.PROOF_PATHS['target'],root)
        gate.require(gate.exact(gate.strict_json(proof_path),value), 'Owned publication exact bytes/schema after seal')
        final_check()
        return proof_binding
    except BaseException:
        _revoke_created(created,capture['nonce'],root=root)
        raise


def run_target(root=ROOT):
    gate.require(Path(root).resolve() == ROOT, 'Real target only in fixed current workspace')
    gate.require(gate.confined(DISPATCH_PATH, root).is_file(), 'Prepared target dispatch missing; no worker launch')
    dispatch = validate_dispatch(gate.strict_json(gate.confined(DISPATCH_PATH,root)), root=root)
    dispatch_binding = gate.metadata_binding(DISPATCH_PATH,root)
    gate.require(not any(gate.confined(rel,root).exists() for rel in
        (OUTPUT_PATH,gate.PROOF_PATHS['target'],gate.PROOF_ROOT+'/target_capture.json')),
        'Target output/proof namespace must be fresh before any device query')
    # Import only after the exact current source hash gate and prepared dispatch.
    from assets import probe_development_sampling_owned_stop_v4 as owned
    capture = owned.supervise_owned_worker([sys.executable,'-B',str(gate.confined(SELF_REL,root)),'--worker'],
        gate.confined(OUTPUT_PATH,root), caps=CAPS, cpu_only=False)
    gate.require(capture['fixture_only'] is False and capture['cpu_only'] is False and capture['launch_count'] == 1
        and type(capture['launch_count']) is int and capture['automatic_retries'] == 0
        and type(capture['automatic_retries']) is int and capture['budget_extension'] is False
        and capture['source_unchanged'] is True, 'Actual owned target job and current supervisor source')
    owned_capture_binding = gate.metadata_binding(OUTPUT_PATH+'/owned_capture.json',root)
    gate.require(gate.exact(gate.strict_json(gate.confined(owned_capture_binding['path'],root)),capture),
        'Returned supervisor capture joins durable owned capture bytes')
    gate.require(capture['supervisor']['completed'] is True and capture['supervisor']['cleanup_verified'] is True,
        'Owned target failed or cleanup incomplete')
    issued = gate.utc_epoch(capture['issued_utc'])
    gate.owned_shape(capture['supervisor'], completed=True, stop_reason=None, caps=CAPS, issued_epoch=issued)
    gate.require(capture['supervisor']['elapsed_seconds'] < 60
        and capture['supervisor']['observed_worker_tree_peak_rss_bytes'] <= CAPS['rss_bytes'], 'Actual target bounded inclusive cost')
    worker_binding = gate.metadata_binding(OUTPUT_PATH+'/'+WORKER_ARTIFACT,root)
    gate.require(gate.exact(capture['worker_artifact_bindings'],[worker_binding]), 'Exact actual target artifact inventory/hash')
    value = gate.strict_json(gate.confined(worker_binding['path'],root))
    validate_worker_capture(value, dispatch, capture)
    gate.require(gate.exact(value['dispatch_binding'],dispatch_binding), 'Target worker exact dispatch bytes')
    gate.verify_binding(dispatch_binding,root,maximum=gate.MAX_METADATA_BYTES)
    gate.verify_binding(worker_binding,root,maximum=gate.MAX_METADATA_BYTES)
    gate.verify_binding(owned_capture_binding,root,maximum=gate.MAX_METADATA_BYTES)
    gate.require(gate.exact(validate_dispatch(dispatch,root=root),dispatch), 'Context/source changed after target cleanup')
    expiry = min(gate.utc_epoch(dispatch['expires_utc']), issued+gate.TTL_SECONDS)
    gate.require(time.time() < expiry, 'Prepared target lifetime expired before publication')
    record = dict(schema=gate.EVIDENCE_SCHEMA, kind='target', fixture_only=False, context_nonce=dispatch['context_nonce'],
        issued_utc=capture['issued_utc'], expires_utc=utc(expiry), identity=value['identity'], producer=dispatch['producer_binding'],
        supervisor=capture['supervisor'], observations=value['observations'])
    raw_capture = copy.deepcopy(record); raw_capture['schema'] = 'development_sampling_admission_raw_capture_v1'
    def final_check():
        gate.require(time.time() < expiry
            and time.monotonic()-capture['supervisor']['started_monotonic'] < CAPS['wall_seconds'],
            'Target parent publication inclusive deadline/freshness cap')
        gate.verify_binding(dispatch_binding,root,maximum=gate.MAX_METADATA_BYTES)
        gate.verify_binding(worker_binding,root,maximum=gate.MAX_METADATA_BYTES)
        gate.verify_binding(owned_capture_binding,root,maximum=gate.MAX_METADATA_BYTES)
        gate.require(gate.exact(validate_dispatch(dispatch,root=root),dispatch), 'Target source/context during parent publication')
        gate.require(time.time() < expiry
            and time.monotonic()-capture['supervisor']['started_monotonic'] < CAPS['wall_seconds'],
            'Target inclusive deadline after final source check')
    proof_binding = _publish_target(record,raw_capture,capture,final_check=final_check,root=root)
    return dict(status='CURRENT_TARGET_PRODUCED_REQUIRES_INDEPENDENT_REVIEW', proof=proof_binding,
        model_calls=0, checkpoint_read=False, arrays_decoded=False, native_cleanup_verified=True,
        execution_ready=False, full_sampling_admitted=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Explicit prepared current-device query only')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.worker:
            worker(); return 0
        if args.execute:
            result = run_target()
        else:
            result = dict(schema=SCHEMA,status='STATIC_DESCRIPTION_ONLY', dispatch_path=DISPATCH_PATH, caps=CAPS,
                actual_device_query=False, model_calls=0, cuda_calls=0, process_launches=0, arrays_decoded=False,
                checkpoint_read=False, output_written=False, execution_ready=False)
    except (gate.AdmissionError,OSError,KeyError,TypeError,ValueError,RuntimeError) as error:
        print(json.dumps(dict(status='NOT_ADMITTED',reason='TARGET_DISPATCH_OR_WORKER_PROOF_INVALID',error=str(error),
            execution_ready=False,model_calls=0),sort_keys=True)); return 2
    print(json.dumps(result,sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
