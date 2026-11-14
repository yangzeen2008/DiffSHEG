"""E183 raw-QPC owned worker containment and stop producers.

Import/default describe perform no file reads, writes, process launches or GPU
imports. Explicit CPU rehearsals are real process stops, marked fixture-only;
they cannot populate the current GPU proof namespace. The generic supervisor
also supports the predeclared target/cold-cost caps for explicit callers.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = 'logs/e183_final_outcome_admission_20261011/cpu_rehearsals'
SCHEMA = 'development_sampling_owned_qpc_capture_v1'
WORKER_SCHEMA = 'development_sampling_owned_worker_identity_v1'
RESOURCE_SCHEMA = 'development_sampling_owned_resources_v2'
STOP_CAPS = dict(wall_seconds=2, rss_bytes=64 << 20, export_bytes=1 << 20,
                 poll_seconds=.01, cleanup_grace_seconds=2)
TARGET_CAPS = dict(wall_seconds=60, rss_bytes=1 << 30, export_bytes=1 << 20)
COST_CAPS = dict(wall_seconds=900, field_calls=200, cuda_allocated_bytes=2 << 30,
                 host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
ADMIN_TARGET_CAPS = dict(wall_seconds=65, rss_bytes=1 << 30, export_bytes=1 << 20)
ADMIN_COST_CAPS = dict(wall_seconds=900, rss_bytes=8 << 30, export_bytes=32 << 20)
POLL_SECONDS = .01
CLEANUP_SECONDS = 2
SEAL_RESERVE_BYTES = 64 << 10
MAX_METADATA_BYTES = 1 << 20
DEPENDENCIES = [{'path': 'assets/development_condition_bank_supervisor_v1.py', 'bytes': 19143, 'sha256': '159ce480c01e8dac2b5512a71be6111638591f16e081e3354b1d17db9af3fbb4'}, {'path': 'utils/rollout_process_supervisor.py', 'bytes': 34068, 'sha256': '3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'}, {'path': 'assets/development_sampling_shared_metadata_v6.py', 'bytes': 22453, 'sha256': 'ef8e8e2b2b3e0a8848f4da8d53cef1085487a4f12641dec56004499d88932009'}, {'path': 'assets/development_sampling_owned_clock_v1.py', 'bytes': 24437, 'sha256': '53f3cf9623a06741b50dbd75b719c82b0411db5f357629994a54aabea95546a0'}, {'path': 'assets/development_sampling_qpc_contract_v1.py', 'bytes': 6952, 'sha256': '2dde5e1b0ffdf6c25d41beff7accc7e7b54f90752596806ef6bae6f96ffdf0a4'}]
ADMISSION_BINDING = {'path': 'assets/development_sampling_admission_v7.py', 'bytes': 56249, 'sha256': 'aba5a6f3e97ac47b593a3e1379032e22802d774fdcf499df9b3b125729baed2c'}
RESERVED_ENV = {'DIFFSHEG_OWNER_NONCE', 'DIFFSHEG_OWNER_PID', 'DIFFSHEG_OWNER_CREATE_TIME',
    'DIFFSHEG_OWNER_STARTED_MONOTONIC', 'DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON', 'DIFFSHEG_OWNER_START_EPOCH',
    'DIFFSHEG_OWNER_WORKER_START_EPOCH', 'DIFFSHEG_OWNER_CAPS_JSON',
    'DIFFSHEG_OWNER_WALL_SECONDS', 'DIFFSHEG_OWNER_OUTPUT_DIR'}


class StopProbeError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise StopProbeError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def utc(epoch):
    return datetime.fromtimestamp(int(epoch), timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _number(value, low=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= low,
            'Typed finite nonnegative number')
    return value


def _integer(value, low=0):
    require(type(value) is int and value >= low, 'Typed integer metadata')
    return value


def validate_caps(caps):
    require(type(caps) is dict, 'Caps dictionary required')
    # Canonical JSON distinguishes true/1 and 2.0/2: no implicit cap changes.
    require(canonical(caps) in [canonical(row) for row in (STOP_CAPS, TARGET_CAPS, COST_CAPS)],
            'Only predeclared stop, target or cold-source caps')
    return copy.deepcopy(caps)


def _plain(path, root=ROOT):
    path, root = Path(path).absolute(), Path(root).resolve()
    require(path.resolve() == path and path.is_relative_to(root), 'Resolved workspace path required')
    require(not any(p.is_symlink() for p in [path, *path.parents]), 'Symlink path rejected')
    return path


def binding(path, root=ROOT):
    path = _plain(path, root)
    before = path.stat()
    require(stat.S_ISREG(before.st_mode), 'Only regular source/artifact files')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'File changed while hashing')
    return dict(path=path.relative_to(Path(root).resolve()).as_posix(), bytes=after.st_size,
                sha256=digest.hexdigest())


def verify_dependencies(root=ROOT):
    observed = [binding(Path(root)/row['path'], root) for row in DEPENDENCIES]
    require(observed == DEPENDENCIES, 'Frozen containment helpers changed before use')
    return observed


def _strict_load(path, maximum=MAX_METADATA_BYTES):
    # Lazy explicit I/O only. Windows readers share deletion/rename access.
    from assets import development_sampling_shared_metadata_v6 as shared
    try:
        return shared.read_json(path, maximum=maximum)
    except shared.SharedMetadataError as failure:
        raise StopProbeError(str(failure)) from failure


def _encoded_bytes(output):
    from assets import development_sampling_shared_metadata_v6 as shared
    try:
        return shared.encoded_bytes_snapshot(output)
    except shared.SharedMetadataError as failure:
        raise StopProbeError(str(failure)) from failure


def _contract():
    from assets import development_sampling_qpc_contract_v1 as contract
    return contract


def _clock_module():
    return _contract().clock_module()


def _failure_facts(failure):
    values = {}
    for name in ('owned_clock_receipt', 'owned_clock_native_receipt', 'owned_clock_cleanup_receipt',
        'owned_clock_io_receipt', 'metadata_publish_receipt', 'metadata_replace_receipt',
        'metadata_clock_source_receipt', 'tensor_hash_receipt', 'backend_cleanup_failure',
        'cost_monitor_receipt', 'target_diagnostic_failure',
        'owned_publication_revocation_errors', 'owned_publication_revocation_receipt'):
        if hasattr(failure, name): values[name] = getattr(failure, name)
    return json.loads(canonical(dict(failure_type=type(failure).__name__, message=repr(failure),
        original_failure_attributes=values)))


def worker_environment(owner, nonce, descriptor, start_epoch, output, caps, worker_env=None, *, cpu_only=True):
    require(type(cpu_only) is bool and type(nonce) is str and re.fullmatch('[0-9a-f]{32}', nonce),
        'Typed CPU mode and ownership nonce')
    require(type(owner) is dict and set(owner) == {'pid', 'create_time'}, 'Exact owner identity')
    _integer(owner['pid'], 1); _number(owner['create_time'], 1)
    clock = _contract()
    clock.validate_descriptor(descriptor)
    require((descriptor['owner_nonce'], descriptor['owner_pid'], descriptor['owner_create_time']) ==
        (nonce, owner['pid'], owner['create_time']), 'Exact owner descriptor join')
    require(descriptor['wall_seconds'] == caps['wall_seconds'], 'Exact inherited cap and descriptor')
    worker_env = {} if worker_env is None else worker_env
    require(type(worker_env) is dict and all(type(k) is str and type(v) is str for k, v in worker_env.items()),
        'Explicit string environment overrides')
    require(not RESERVED_ENV.intersection(worker_env), 'Caller cannot replace ownership fields')
    require(not any('\0' in k or '=' in k or '\0' in v for k, v in worker_env.items()), 'Valid environment strings')
    if cpu_only:
        require('CUDA_VISIBLE_DEVICES' not in worker_env or worker_env['CUDA_VISIBLE_DEVICES'] == '',
            'CPU-only caller cannot expose GPU')
    env = os.environ.copy()
    # A stale inherited Python monotonic origin is rejected, never mixed with QPC.
    require('DIFFSHEG_OWNER_STARTED_MONOTONIC' not in env, 'Legacy owner clock environment rejected')
    env.update(worker_env)
    env.update(DIFFSHEG_OWNER_NONCE=nonce, DIFFSHEG_OWNER_PID=str(owner['pid']),
        DIFFSHEG_OWNER_CREATE_TIME=repr(owner['create_time']),
        DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON=canonical(descriptor), DIFFSHEG_OWNER_START_EPOCH=repr(start_epoch),
        DIFFSHEG_OWNER_WORKER_START_EPOCH=repr(time.time()), DIFFSHEG_OWNER_CAPS_JSON=canonical(caps),
        DIFFSHEG_OWNER_WALL_SECONDS=repr(caps['wall_seconds']), DIFFSHEG_OWNER_OUTPUT_DIR=str(output))
    if cpu_only: env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def validate_worker_context(environment, *, output, caps, owner_observation, worker_observation,
        ancestors, now_sample, now_epoch, owner_exe, worker_exe):
    require(type(environment) is dict and type(ancestors) is list, 'Owned context objects')
    require('DIFFSHEG_OWNER_STARTED_MONOTONIC' not in environment, 'Legacy owner clock environment rejected')
    clock = _contract()
    for value in (owner_observation, worker_observation, *ancestors):
        require(type(value) is dict and set(value) == {'pid', 'create_time'}, 'PID/create-time pair')
        _integer(value['pid'], 1)
        require(type(value['create_time']) is float, 'Exact process birth float')
        _number(value['create_time'], 1)
    try:
        nonce = environment['DIFFSHEG_OWNER_NONCE']
        raw_pid = environment['DIFFSHEG_OWNER_PID']
        require(type(raw_pid) is str and re.fullmatch('[1-9][0-9]*', raw_pid), 'Owner PID environment')
        owner_pid = int(raw_pid)
        owner_birth = float(environment['DIFFSHEG_OWNER_CREATE_TIME'])
        launch_epoch = float(environment['DIFFSHEG_OWNER_WORKER_START_EPOCH'])
        inherited_caps = _strict_environment_json(environment['DIFFSHEG_OWNER_CAPS_JSON'])
        descriptor = _strict_environment_json(environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
        wall = environment['DIFFSHEG_OWNER_WALL_SECONDS']
    except (KeyError, TypeError, ValueError) as failure:
        raise StopProbeError('Complete typed QPC owner environment required') from failure
    require(canonical(caps) in [canonical(row) for row in
        (STOP_CAPS, TARGET_CAPS, COST_CAPS, ADMIN_TARGET_CAPS, ADMIN_COST_CAPS)], 'Exact production or administrative observer caps')
    require(canonical(inherited_caps) == canonical(caps) and wall == repr(caps['wall_seconds']), 'Fixed inherited owner caps')
    clock.validate_descriptor(descriptor)
    require((descriptor['owner_nonce'], descriptor['owner_pid'], descriptor['owner_create_time']) ==
        (nonce, owner_pid, owner_birth), 'Exact observed owner descriptor join')
    require(descriptor['wall_seconds'] == caps['wall_seconds'], 'Owner descriptor retains exact cap')
    now = clock.require_domain(descriptor, now_sample)
    require(now < descriptor['owner_deadline_tick'], 'Inclusive original owner QPC deadline')
    require(owner_observation == dict(pid=owner_pid, create_time=owner_birth)
        and owner_observation in ancestors and worker_observation['pid'] != owner_pid,
        'Live distinct owner ancestor and exact owner birth required')
    _number(now_epoch, 1); _number(launch_epoch, 1)
    require(owner_birth <= launch_epoch <= worker_observation['create_time'] <= now_epoch
        and now_epoch-worker_observation['create_time'] < caps['wall_seconds'], 'Fresh owned child creation')
    require(environment.get('DIFFSHEG_OWNER_OUTPUT_DIR') == str(Path(output).resolve()), 'Fixed parent/worker output scope')
    for executable in (owner_exe, worker_exe):
        require(type(executable) is str and executable and Path(executable).is_absolute(), 'Observed absolute executable')
    require(Path(owner_exe).resolve() == Path(worker_exe).resolve(), 'Actual parent and worker interpreter executable join')
    return dict(nonce=nonce, owner=copy.deepcopy(owner_observation), worker=copy.deepcopy(worker_observation),
        launch_epoch=launch_epoch, resource_caps=copy.deepcopy(caps), clock_descriptor=copy.deepcopy(descriptor))


def _strict_environment_json(raw):
    from assets import development_sampling_shared_metadata_v6 as shared
    require(type(raw) is str, 'String canonical environment metadata')
    return shared.parse_json_bytes(raw.encode('utf8'), maximum=16384)


def observe_worker_context(output, caps, *, sample_reader=None):
    import psutil
    process = psutil.Process(os.getpid())
    owner = psutil.Process(int(os.environ.get('DIFFSHEG_OWNER_PID', '0')))
    require(owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE, 'Live owner required')
    if sample_reader is None: sample_reader = _clock_module().NativeQPC().sample
    row = lambda value: dict(pid=value.pid, create_time=value.create_time())
    return validate_worker_context(dict(os.environ), output=output, caps=caps,
        owner_observation=row(owner), worker_observation=row(process), ancestors=[row(p) for p in process.parents()],
        now_sample=sample_reader(), now_epoch=time.time(), owner_exe=owner.exe(), worker_exe=process.exe())


def read_owned_stop(path, descriptor):
    path = Path(path)
    _contract().validate_descriptor(descriptor)
    if not path.exists(): return False
    record = _strict_load(path, 16384)
    require(type(record) is dict and set(record) == {'schema', 'nonce', 'owner_pid', 'clock_descriptor',
        'execution_stop_sample', 'reason', 'automatic_retries', 'budget_extension'}, 'Closed raw-QPC direct STOP marker')
    require(record['schema'] == 'development_sampling_owned_qpc_stop_requested_v1'
        and record['nonce'] == descriptor['owner_nonce'] and type(record['owner_pid']) is int
        and record['owner_pid'] == descriptor['owner_pid'] and canonical(record['clock_descriptor']) == canonical(descriptor),
        'Owned STOP descriptor/nonce/PID join')
    _contract().require_domain(descriptor, record['execution_stop_sample'])
    require(type(record['reason']) is str and record['reason']
        and type(record['automatic_retries']) is int and record['automatic_retries'] == 0
        and record['budget_extension'] is False, 'Typed exact owned STOP facts')
    return True


def validate_worker_claim(claim, owner, nonce, ledger):
    require(type(claim) is dict and set(claim) == {'schema', 'nonce', 'owner_pid', 'pid'},
            'Exact worker custody header')
    require(claim['schema'] == WORKER_SCHEMA and claim['nonce'] == nonce
            and type(claim['owner_pid']) is int and claim['owner_pid'] == owner['pid'], 'Worker custody nonce/owner')
    pid = _integer(claim['pid'], 1)
    require(pid != owner['pid'] and pid in ledger, 'Actual worker must be independently observed native member')
    row = ledger[pid]
    return dict(pid=pid, create_time=_number(row['create_time'], 1))


def _claim_from_stdout(path, owner, nonce, ledger):
    size = path.stat().st_size
    require(size <= 4096, 'Worker custody stdout bounded to 4096 bytes')
    if not size:
        return None
    raw = path.read_bytes()
    if not raw.endswith(b'\n'):
        return None
    require(raw.count(b'\n') == 1, 'Exactly one worker custody stdout record')
    # Use the strict decoder on the same complete bounded bytes.
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate worker custody key')
            result[key] = value
        return result
    claim = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(
        StopProbeError('Nonfinite worker custody')))
    return validate_worker_claim(claim, owner, nonce, ledger)


def check_resources(value, owner, worker, nonce, caps, descriptor):
    _contract().validate_descriptor(descriptor)
    require(descriptor['wall_seconds'] == caps['wall_seconds']
        and descriptor['owner_nonce'] == nonce and descriptor['owner_pid'] == owner['pid']
        and descriptor['owner_create_time'] == owner['create_time'], 'Resource original owner/cap descriptor')
    require(type(value) is dict and set(value) == {'schema','nonce','owner_pid','worker_pid','field_calls',
        'cuda_allocated_bytes','cuda_reserved_bytes','clock_descriptor'}, 'Exact worker budget telemetry')
    require(value['schema'] == 'development_sampling_owned_resources_v2' and value['nonce'] == nonce
            and type(value['owner_pid']) is int and value['owner_pid'] == owner['pid']
            and type(value['worker_pid']) is int and value['worker_pid'] == worker['pid'],
            'Resource telemetry belongs to observed worker')
    _contract().validate_descriptor(value['clock_descriptor'])
    require(canonical(value['clock_descriptor']) == canonical(descriptor), 'Resource telemetry original descriptor join')
    for key in ('field_calls','cuda_allocated_bytes','cuda_reserved_bytes'):
        _integer(value[key])
    require(value['cuda_reserved_bytes'] >= value['cuda_allocated_bytes'], 'CUDA reserved/allocated join')
    if value['field_calls'] > caps['field_calls']:
        return 'FIELD_CALL_LIMIT'
    if value['cuda_allocated_bytes'] > caps['cuda_allocated_bytes']:
        return 'CUDA_ALLOCATED_LIMIT'
    return None


def stop_reason(sample, descriptor, rss, encoded, caps):
    now = _contract().require_domain(descriptor, sample)
    _integer(rss); _integer(encoded)
    require(descriptor['wall_seconds'] == caps['wall_seconds'], 'Immutable original deadline and caps')
    if now >= descriptor['owner_deadline_tick']: return 'WALL_DEADLINE'
    if rss > caps.get('rss_bytes', caps.get('host_rss_bytes')): return 'OWNED_RSS_LIMIT'
    if encoded > caps.get('export_bytes', caps.get('raw_export_bytes'))-SEAL_RESERVE_BYTES: return 'ENCODED_EXPORT_LIMIT'
    return None


def collect_native_members_qpc(job, ledger, owner_username, helpers, sample_reader, clock_descriptor):
    """Capture every observed native member's birth, executable and parent alive.

    Missing metadata for a disappearing native member rejects the observation.
    An original Popen handle is the emergency fallback if birth/clock lookup fails.
    """
    require(job is not None, 'Native Windows Job required; no session clock fallback')
    members = job.members()
    require(type(members) is dict and len(members) <= 256, 'Bounded native membership map')
    for pid in members:
        _integer(pid, 1); require(pid != os.getpid(), 'Owner excluded from native member ledger')
        process = helpers.psutil.Process(pid)
        identity = helpers._identity(process)
        require(process.username() == owner_username, 'Owned native member username')
        if pid in ledger:
            require(identity == {name: ledger[pid][name] for name in ('pid', 'create_time')}, 'Native owned PID reuse rejected')
            ledger[pid]['ownership'] = 'WINDOWS_JOB'
        else:
            exe = process.exe(); ppid = process.ppid()
            require(type(exe) is str and exe and Path(exe).is_absolute(), 'Native member executable captured alive')
            _integer(ppid, 1)
            # Store ownership before a potentially failing native sample.
            ledger[pid] = dict(**identity, exe=exe, ppid=ppid,
                first_observed_sample=None, ownership='WINDOWS_JOB')
            sample = sample_reader()
            _contract().require_domain(clock_descriptor, sample)
            ledger[pid]['first_observed_sample'] = copy.deepcopy(sample)
            if callable(getattr(sample_reader, 'record_critical', None)):
                sample_reader.record_critical(sample)
        require(process.create_time() == identity['create_time'] and process.is_running(),
            'Native member metadata belongs to the same live birth')
    require(len(ledger) <= 256, 'Bounded native ownership ledger')
    live = []; zombies = []; rss = 0
    for pid, identity in ledger.items():
        try:
            process = helpers.psutil.Process(pid)
            if process.create_time() != identity['create_time']: continue
            if process.status() == helpers.psutil.STATUS_ZOMBIE: zombies.append(dict(identity))
            elif process.is_running():
                size = process.memory_info().rss
                _integer(size); live.append(dict(identity)); rss += size
        except helpers.psutil.NoSuchProcess:
            continue
    return live, zombies, rss, len(members)


def _capture_original_popen(process, ledger, helpers, sample_reader, descriptor):
    require(process.poll() is None, 'Original Popen handle still active before birth observation')
    candidate = helpers.psutil.Process(process.pid)
    identity = helpers._identity(candidate)
    exe = candidate.exe(); ppid = candidate.ppid()
    require(process.poll() is None and candidate.create_time() == identity['create_time'],
        'Original Popen active birth unchanged after metadata read')
    require(type(exe) is str and exe and Path(exe).is_absolute(), 'Original Popen executable captured alive')
    _integer(ppid, 1)
    ledger[process.pid] = dict(**identity, exe=exe, ppid=ppid,
        first_observed_sample=None, ownership='OWNED_POPEN_HANDLE')
    sample = sample_reader()
    _contract().require_domain(descriptor, sample)
    ledger[process.pid]['first_observed_sample'] = copy.deepcopy(sample)
    if callable(getattr(sample_reader, 'record_critical', None)):
        sample_reader.record_critical(sample)
    return identity


def cleanup_qpc(process, job, ledger, owner_username, helpers, *, descriptor,
        stop_sample, sample_reader, sleep=time.sleep):
    """Fixed stop+2F cleanup; every exit unconditionally kills/closes owned Job.

    Native-clock failure never invents a deadline or skips original handle kill.
    Verified success requires raw timing, empty Job and original handle inactive.
    """
    errors = []; clock_failure = None; cleanup_descriptor = None; end_sample = None
    live = []; zombies = []; native_count = -1
    handle = dict(entered=False, returned=False, verified=process is None, errors=[])
    clock = None
    guard = None
    def fail(label, failure):
        errors.append(dict(label=label, failure_facts=_failure_facts(failure)))
    def observation():
        nonlocal live, zombies, native_count
        if process is not None: process.poll()
        live, zombies, _, native_count = collect_native_members_qpc(job, ledger,
            owner_username, helpers, sample_reader, descriptor)
        return not live and not zombies and native_count == 0
    try:
        clock = _clock_module()
        require(stop_sample is not None, 'No invented cleanup origin after native failure')
        cleanup_descriptor = clock.make_cleanup_descriptor(descriptor, stop_sample)
        guard = clock.CleanupGuard(cleanup_descriptor, sample_reader=sample_reader)
        guard.check()
        empty = observation()
        # Exact-birth graceful signals are followed by native Job kill below.
        if not empty:
            for identity in sorted(live, key=lambda row: row['create_time'], reverse=True):
                guard.check()
                try: helpers._signal_identity(identity, 'terminate')
                except helpers.psutil.NoSuchProcess: pass
            guard.check()
    except BaseException as failure:
        fail('cleanup preparation or terminate', failure)
        if hasattr(failure, 'owned_clock_native_receipt'):
            clock_failure = failure.owned_clock_native_receipt
    finally:
        # An unassigned suspended child is not part of an empty Job. The owned
        # Popen handle remains safe even when PID birth or QPC observation failed.
        if process is not None:
            try:
                if process.poll() is None:
                    handle['entered'] = True
                    process.kill(); handle['returned'] = True
            except BaseException as failure:
                handle['errors'].append(repr(failure)); fail('original Popen handle kill', failure)
        if job is not None:
            try: job.hard_stop()
            except BaseException as failure: fail('unconditional owned Job hard stop', failure)
        try:
            if guard is not None:
                # Bounded by the original fixed cleanup deadline; no new stage
                # deadline is created for observation or waiting.
                for _ in range(202):
                    guard.check()
                    if observation(): break
                    remaining = guard.check()
                    sleep(min(POLL_SECONDS, remaining/descriptor['frequency_hz']))
                else: raise StopProbeError('Fixed cleanup poll count exhausted')
            else:
                # One emergency observation only, with no guessed tick or wait.
                observation()
        except BaseException as failure:
            fail('cleanup verification', failure)
            if clock_failure is None and hasattr(failure, 'owned_clock_native_receipt'):
                clock_failure = failure.owned_clock_native_receipt
        finally:
            if job is not None:
                try:
                    members = job.members(); native_count = len(members)
                    require(not members, 'Native Job empty before unconditional close')
                except BaseException as failure: fail('Job final membership', failure)
                finally:
                    try: job.close()
                    except BaseException as failure: fail('unconditional Job close', failure)
            if process is not None:
                try:
                    handle['verified'] = process.poll() is not None
                    require(handle['verified'], 'Original Popen handle remains active')
                except BaseException as failure:
                    handle['errors'].append(repr(failure)); fail('original Popen handle verification', failure)
            if guard is not None:
                try:
                    end_sample = sample_reader()
                    clock.require_domain(descriptor, end_sample)
                    require(stop_sample['tick'] <= end_sample['tick'] <= cleanup_descriptor['cleanup_deadline_tick'],
                        'Cleanup end outside original fixed raw interval')
                    if callable(getattr(sample_reader, 'record_critical', None)):
                        sample_reader.record_critical(end_sample)
                except BaseException as failure:
                    end_sample = None; fail('cleanup final raw sample', failure)
                    if clock_failure is None and hasattr(failure, 'owned_clock_native_receipt'):
                        clock_failure = failure.owned_clock_native_receipt
    cleanup_ticks = None if end_sample is None else end_sample['tick']-stop_sample['tick']
    return dict(cleanup_verified=not errors and not live and not zombies and native_count == 0
            and handle['verified'] and cleanup_ticks is not None,
        remaining_running=[dict(pid=r['pid'],create_time=r['create_time']) for r in live],
        remaining_zombie=[dict(pid=r['pid'],create_time=r['create_time']) for r in zombies],
        native_owned_members_after_cleanup=native_count, cleanup_errors=errors,
        cleanup_descriptor=cleanup_descriptor, cleanup_end_sample=end_sample,
        cleanup_elapsed_ticks=cleanup_ticks, original_popen_cleanup=handle, clock_failure=clock_failure)


_cleanup = cleanup_qpc


def _write_exclusive(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    with Path(path).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return len(raw)


def _seal_capture(capture, output, name, *, sample_reader):
    def check():
        receipt = capture['supervisor']; descriptor = receipt['clock_descriptor']
        if receipt['native_clock_verified'] is False:
            require(receipt['completed'] is False, 'Unknown clock can retain failed raw capture only')
            return None
        sample = sample_reader(); now = _contract().require_domain(descriptor, sample)
        if receipt['completed']:
            require(now < descriptor['owner_deadline_tick'], 'Original successful execution deadline includes publication')
        else:
            require(100*(now-descriptor['owner_start_tick']) <=
                (100*descriptor['wall_seconds']+201)*descriptor['frequency_hz'],
                'Original execution plus unchanged cleanup/publication aggregate cap')
        return sample
    check()
    before = _encoded_bytes(output)
    check()
    capture['supervisor']['aggregate_encoded_bytes'] = before
    for _ in range(12):
        raw = (json.dumps(capture, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
        expected = before + len(raw)
        if expected == capture['supervisor']['aggregate_encoded_bytes']:
            break
        capture['supervisor']['aggregate_encoded_bytes'] = expected
    else:
        raise StopProbeError('Receipt byte-count fixed point')
    cap = capture['supervisor']['resource_caps']
    limit = cap.get('export_bytes', cap.get('raw_export_bytes'))
    require(len(raw) <= SEAL_RESERVE_BYTES and expected <= limit, 'Parent seal remains in export cap')
    require(Path(name).name == name and name.endswith('.json'), 'Plain receipt name')
    check()
    identity = None
    with (output/name).open('xb') as stream:
        info = os.fstat(stream.fileno()); identity = (info.st_dev, info.st_ino)
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    try:
        check()
        require(_encoded_bytes(output) == expected, 'Encoded export exact after exclusive seal')
        check()
    except BaseException:
        _revoke_created_publication(output/name, identity)
        raise
    return capture


def supervise_owned_worker(command, output_dir, *, caps, worker_env=None, cpu_only=True,
        fixture_only=False, capture_name='owned_capture.json', metadata=None):
    """One bound Windows worker, original raw deadline, fixed cleanup and seal.

    Source/loader/preparation/launch/polls share the original descriptor. Native
    QPC and Job failures retain failed raw facts and always contain the owned
    original Popen handle. No namespace, budget, model or worker is retried.
    """
    clock = _clock_module()
    native = clock.NativeQPC()
    native_receipts = []; last_sample = None; clock_failure = None
    native_sample_count = 0; last_success_receipt = None
    def sample_reader():
        nonlocal last_sample, clock_failure, native_sample_count, last_success_receipt
        try:
            value = native.sample()
        except BaseException as failure:
            if clock_failure is None:
                clock_failure = json.loads(canonical(getattr(failure, 'owned_clock_native_receipt',
                    dict(status='FAILED_WITHOUT_VALID_SAMPLE', failure_type=type(failure).__name__))))
            raise
        else:
            native_sample_count += 1
            last_success_receipt = json.loads(canonical(native.last_receipt))
            last_sample = copy.deepcopy(value)
            return value
    def record_critical(sample):
        require(last_sample == sample and last_success_receipt is not None,
            'Critical sample must be the latest successful native observation')
        require(len(native_receipts) < 64, 'Original critical native attestation count ceiling')
        native_receipts.append(copy.deepcopy(last_success_receipt))
    sample_reader.record_critical = record_critical
    start_sample = sample_reader()  # Before all other source/helper/launch work.
    record_critical(start_sample)
    start_epoch = time.time()
    caps = validate_caps(caps)
    require(os.name == 'nt', 'Raw Windows QPC supervision required; no fallback')
    require(type(command) in (list, tuple) and command and all(type(x) is str and x and '\0' not in x for x in command),
        'Explicit nonempty argv; no shell')
    require(type(cpu_only) is bool and type(fixture_only) is bool, 'Typed execution scope')
    require(metadata is None or type(metadata) is dict, 'Capture metadata dictionary')
    # Owner process lookup is part of the interval beginning at start_sample.
    import psutil
    owner_process = psutil.Process(os.getpid())
    owner = dict(pid=owner_process.pid, create_time=owner_process.create_time())
    username = owner_process.username()
    nonce = uuid.uuid4().hex
    descriptor = clock.make_descriptor(start_sample, owner_nonce=nonce, owner_pid=owner['pid'],
        owner_create_time=owner['create_time'], wall_seconds=caps['wall_seconds'])
    guard_stop_output = None
    external_stop_snapshot = None
    def owned_stop_reader():
        nonlocal external_stop_snapshot
        if guard_stop_output is None:
            # The first scope check precedes establishment of the output path.
            return False
        path = guard_stop_output/'stop_requested.json'
        stopped = read_owned_stop(path, descriptor)
        require(type(stopped) is bool, 'Direct owner STOP observation must be typed bool')
        if not stopped:
            return False
        from assets import development_sampling_shared_metadata_v6 as shared
        raw = shared.read_bytes(path, maximum=16384)
        record = shared.parse_json_bytes(raw, maximum=16384)
        require(read_owned_stop(path, descriptor) is True, 'Existing authoritative STOP retains exact custody')
        require(canonical(_strict_load(path, 16384)) == canonical(record), 'STOP changed while preserving raw bytes')
        # This explicit decision sample accounts for the STOP read and checks.
        # A native failure retains its original facts and cannot invent a stop.
        decision = sample_reader()
        _contract().require_domain(descriptor, decision)
        require(record['execution_stop_sample']['tick'] <= decision['tick'], 'STOP request cannot claim a future tick')
        external_stop_snapshot = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
            raw_utf8=raw.decode('utf8'), record=record, decision_sample=copy.deepcopy(decision))
        return True
    guard = clock.Guard(descriptor, sample_reader=sample_reader, owned_stop_reader=owned_stop_reader)
    output = guard.guarded_action('owned:output_scope', lambda: _plain(output_dir))
    guard_stop_output = output
    require(output.is_relative_to(ROOT/'logs') and output.parent.is_dir(), 'Existing logs parent required')
    def prepare_output():
        if output.exists(): require(output.is_dir() and not any(output.iterdir()), 'Fresh empty owned output directory')
        else: output.mkdir(exist_ok=False)
    guard.guarded_action('owned:prepare_output', prepare_output)
    sources = guard.guarded_action('owned:verify_dependency_sources', verify_dependencies)
    sources += guard.guarded_action('owned:bind_current_source', lambda: [binding(Path(__file__).resolve())])
    helpers = guard.guarded_action('owned:load_bound_process_helper',
        lambda: _contract().load_bound_module(DEPENDENCIES[0], root=ROOT))
    native_job_module = guard.guarded_action('owned:load_bound_native_helper',
        lambda: _contract().load_bound_module(DEPENDENCIES[1], root=ROOT))
    env = guard.guarded_action('owned:build_inherited_environment',
        lambda: worker_environment(owner, nonce, descriptor, start_epoch, output, caps, worker_env, cpu_only=cpu_only))
    process = job = None; ledger = {}; worker = None; reason = None; error = None
    supervision_failure_facts = None
    owned_resource_operations = {
        'job_create': dict(entered=False, returned=False),
        'process_launch': dict(entered=False, returned=False),
        'original_birth_observation': dict(entered=False, returned=False),
        'attach_and_resume': dict(entered=False, returned=False)}
    peak = 0; resources = None; completed = False; stop_sample = None
    stdout_path, stderr_path = output/'worker_stdout.log', output/'worker_stderr.log'
    try:
        guard.check('owned:before_log_open')
        with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
            guard.check('owned:after_log_open')
            guard.check('owned:before_create_job')
            owned_resource_operations['job_create']['entered'] = True
            job = native_job_module._WindowsJob()
            owned_resource_operations['job_create']['returned'] = True
            guard.check('owned:after_create_job')
            guard.check('owned:before_suspended_launch')
            # Keep the original handle immediately; never let post-launch guard
            # cancellation bypass cleanup of a child not yet attached to Job.
            owned_resource_operations['process_launch']['entered'] = True
            process = subprocess.Popen(list(command), shell=False, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, env=env, creationflags=0x08000000 | 0x00000004)
            owned_resource_operations['process_launch']['returned'] = True
            guard.check('owned:after_suspended_launch')
            owned_resource_operations['original_birth_observation']['entered'] = True
            _capture_original_popen(process, ledger, helpers, sample_reader, descriptor)
            owned_resource_operations['original_birth_observation']['returned'] = True
            guard.check('owned:before_attach_resume')
            owned_resource_operations['attach_and_resume']['entered'] = True
            job.attach_and_resume(process)
            owned_resource_operations['attach_and_resume']['returned'] = True
            guard.check('owned:after_attach_resume')
            while True:
                guard.check('owned:poll_before')
                code = process.poll()
                live, zombies, rss, native_count = collect_native_members_qpc(job, ledger,
                    username, helpers, sample_reader, descriptor)
                peak = max(peak, rss)
                guard.check('owned:after_native_members')
                candidate_worker = guard.guarded_action('owned:read_worker_claim',
                    lambda: _claim_from_stdout(stdout_path, owner, nonce, ledger))
                if worker is None: worker = candidate_worker
                else: require(candidate_worker == worker, 'Worker custody header changed')
                encoded = guard.guarded_action('owned:encoded_export_scan', lambda: _encoded_bytes(output))
                resource_path = output/'worker_resources.json'
                if caps == COST_CAPS and guard.guarded_action('owned:resource_presence', resource_path.exists):
                    require(worker is not None, 'Budget telemetry cannot precede custody observation')
                    candidate = guard.guarded_action('owned:read_resources', lambda: _strict_load(resource_path, 4096))
                    if resources is not None:
                        require(candidate['field_calls'] >= resources['field_calls'], 'Field call ledger cannot decrease')
                    resources = candidate
                    reason = check_resources(candidate, owner, worker, nonce, caps, descriptor)
                now = sample_reader()
                reason = reason or stop_reason(now, descriptor, rss, encoded, caps)
                if reason:
                    stop_sample = now; break
                if code is not None:
                    stop_sample = now
                    if code != 0: reason = 'WORKER_NONZERO_EXIT'
                    elif worker is None: reason = 'MISSING_ACTUAL_WORKER_CUSTODY'
                    elif live or zombies or native_count: reason = 'LEADER_EXITED_WITH_OWNED_DESCENDANTS'
                    elif caps == COST_CAPS and resources is None: reason = 'MISSING_FINAL_RESOURCE_TELEMETRY'
                    else: completed = True
                    break
                remaining = descriptor['owner_deadline_tick']-now['tick']
                time.sleep(min(POLL_SECONDS, remaining/descriptor['frequency_hz']))
                # The next observed counter is the original stop decision when
                # the sleep/poll scheduling crosses the fixed deadline.
                wake = sample_reader()
                if wake['tick'] >= descriptor['owner_deadline_tick']:
                    stop_sample = wake; reason = 'WALL_DEADLINE'; break
    except BaseException as failure:
        supervision_failure_facts = _failure_facts(failure)
        supervision_failure_facts['owned_resource_operations'] = copy.deepcopy(owned_resource_operations)
        if external_stop_snapshot is not None:
            supervision_failure_facts['authoritative_stop_observation'] = copy.deepcopy(external_stop_snapshot)
        if clock_failure is None and last_sample is not None and last_sample['tick'] >= descriptor['owner_deadline_tick']:
            stop_sample = last_sample; reason = reason or 'WALL_DEADLINE'
        elif clock_failure is None and external_stop_snapshot is not None:
            stop_sample = external_stop_snapshot['decision_sample']
            reason = 'OWNED_STOP_REQUESTED'
        else:
            error = repr(failure); reason = reason or 'SUPERVISION_OR_WORKER_LAUNCH_ERROR'
            # A failed native sample has no valid decision tick. Last successful
            # samples are facts, never replacements for missing failure time.
            stop_sample = None if clock_failure is not None else last_sample
    finally:
        if stop_sample is not None:
            try:
                record_critical(stop_sample)
            except BaseException as failure:
                error = (error+'; ' if error else '')+'stop attestation: '+repr(failure)
        if reason and stop_sample is not None:
            try:
                path = output/'stop_requested.json'
                if path.exists():
                    require(read_owned_stop(path, descriptor) is True, 'Existing STOP marker exact ownership custody')
                    if external_stop_snapshot is not None:
                        from assets import development_sampling_shared_metadata_v6 as shared
                        require(shared.read_bytes(path, maximum=16384) == external_stop_snapshot['raw_utf8'].encode('utf8'),
                            'Authoritative STOP raw bytes changed before cleanup')
                else:
                    require(external_stop_snapshot is None, 'Observed authoritative STOP cannot silently disappear')
                    _write_exclusive(path, dict(schema='development_sampling_owned_qpc_stop_requested_v1',
                        nonce=nonce, owner_pid=owner['pid'], clock_descriptor=descriptor,
                        reason=reason, execution_stop_sample=stop_sample, automatic_retries=0, budget_extension=False))
            except BaseException as failure:
                error = (error+'; ' if error else '')+'stop marker: '+repr(failure)
        cleanup = cleanup_qpc(process, job, ledger, username, helpers, descriptor=descriptor,
            stop_sample=stop_sample, sample_reader=sample_reader)
    if clock_failure is None and cleanup['clock_failure'] is not None:
        clock_failure = cleanup['clock_failure']
    if not cleanup['cleanup_verified'] or error:
        completed = False; reason = reason or 'OWNED_CLEANUP_UNVERIFIED'
    execution_ticks = None if stop_sample is None else stop_sample['tick']-descriptor['owner_start_tick']
    cleanup_ticks = cleanup['cleanup_elapsed_ticks']
    elapsed_ticks = None if execution_ticks is None or cleanup_ticks is None else execution_ticks+cleanup_ticks
    receipt = dict(nonce=nonce, owner=owner, worker=worker,
        owned_identities=[dict(pid=row['pid'],create_time=row['create_time']) for row in ledger.values()],
        native_member_observations=[copy.deepcopy(row) for row in ledger.values()],
        platform='windows', native_containment='WINDOWS_JOB', **cleanup,
        completed=completed, worker_returncode=process.poll() if process is not None else None,
        stop_reason=reason, clock_descriptor=descriptor, execution_stop_sample=stop_sample,
        execution_elapsed_ticks=execution_ticks, elapsed_ticks=elapsed_ticks,
        native_clock_verified=clock_failure is None and stop_sample is not None and cleanup['cleanup_end_sample'] is not None,
        native_clock_receipts=copy.deepcopy(native_receipts), native_sample_count=native_sample_count,
        native_attestation_scope='CRITICAL_ENDPOINTS_AND_FIRST_OWNERSHIP',
        resource_caps=caps, observed_worker_tree_peak_rss_bytes=peak, aggregate_encoded_bytes=0,
        automatic_retries=0, budget_extension=False)
    receipt['clock_failure'] = clock_failure
    raw_logs = [binding(path) for path in (stdout_path, stderr_path) if path.is_file()]
    artifacts = [binding(path) for path in sorted(output.rglob('*')) if path.is_file()
        and path not in (stdout_path, stderr_path)]
    captured_metadata = copy.deepcopy(metadata or {})
    if 'stop_kind' in captured_metadata:
        expected_reason = 'WALL_DEADLINE' if captured_metadata['stop_kind'] == 'wall' else 'OWNED_RSS_LIMIT'
        captured_metadata['observations'] = dict(cpu_only=cpu_only, model_calls=0, cuda_calls=0,
            arrays_decoded=False, trigger_observed=bool(reason == expected_reason and peak > 0 and worker is not None))
    capture = dict(schema=SCHEMA, fixture_only=fixture_only, cpu_only=cpu_only,
        issued_utc=utc(time.time()), nonce=nonce, supervisor=receipt, raw_log_bindings=raw_logs,
        worker_artifact_bindings=artifacts, source_bindings=sources, command=list(command),
        command_sha256=hashlib.sha256(canonical(list(command)).encode('utf8')).hexdigest(),
        launch_count=int(process is not None), automatic_retries=0, budget_extension=False,
        source_unchanged=sources == [binding(ROOT/row['path']) for row in sources],
        supervision_error=error, worker_resources=resources, metadata=captured_metadata,
        supervision_failure_facts=supervision_failure_facts,
        arrays_decoded=False, model_calls=0 if cpu_only else None, cuda_calls=0 if cpu_only else None,
        gpu_evidence_admitted=False, sampling_dispatched=False, training_authorized=False)
    require(capture['source_unchanged'], 'Bound supervisor/helper source changed during owned run')
    # Capture publication is separately bounded by the same original start:
    # successful target/cold execution must remain below its original deadline;
    # expected stop evidence shares original start + unchanged cleanup grace.
    return _seal_capture(capture, output, capture_name, sample_reader=sample_reader)


def validate_cpu_stop_capture(capture, kind):
    require(kind in ('wall', 'rss'), 'Declared CPU stop kind')
    receipt = capture['supervisor']
    reason = 'WALL_DEADLINE' if kind == 'wall' else 'OWNED_RSS_LIMIT'
    require(capture['fixture_only'] is True and capture['cpu_only'] is True
        and capture['metadata'].get('cpu_rehearsal_only') is True, 'CPU rehearsal scope')
    require(capture['supervision_error'] is None and capture['source_unchanged'] is True, 'Observed source/supervision identity')
    require(receipt['worker'] is not None and receipt['completed'] is False
        and receipt['stop_reason'] == reason and receipt['cleanup_verified'] is True
        and receipt['native_clock_verified'] is True and receipt['clock_failure'] is None,
        'Expected observed owned stop, current raw clock and verified cleanup')
    require(capture['metadata']['observations']['trigger_observed'] is True, 'Observed trigger required')
    values = _contract().timing_values(receipt['clock_descriptor'], receipt['execution_stop_sample'],
        receipt['cleanup_descriptor'], receipt['cleanup_end_sample'])
    require(all(type(receipt[k]) is int and receipt[k] == value for k, value in values.items()), 'Exact raw duration joins')
    frequency = receipt['clock_descriptor']['frequency_hz']
    require(values['cleanup_elapsed_ticks'] <= 2*frequency and 100*values['elapsed_ticks'] <= 401*frequency,
        'Original stop/cleanup aggregate interval')
    if kind == 'wall':
        _clock_module().validate_wall_stop(receipt['clock_descriptor'], receipt['execution_stop_sample'])
        require(0 < receipt['observed_worker_tree_peak_rss_bytes'] <= STOP_CAPS['rss_bytes'], 'Actual wall RSS within cap')
    else:
        require(values['execution_elapsed_ticks'] < 2*frequency
            and receipt['observed_worker_tree_peak_rss_bytes'] > STOP_CAPS['rss_bytes'], 'Actual RSS trigger before wall')
    return True


def run_cpu_rehearsal(kind, output_dir):
    """One real CPU stop. Invalid/late observations are retained and rejected."""
    require(kind in ('wall', 'rss'), 'Only wall/RSS CPU rehearsal')
    output = _plain(output_dir)
    require(output.is_relative_to(ROOT/LOG_ROOT), 'CPU rehearsal cannot write current GPU proofs')
    capture = supervise_owned_worker([sys.executable, '-B', str(Path(__file__).resolve()), '--cpu-worker', kind],
        output, caps=STOP_CAPS, cpu_only=True, fixture_only=True, capture_name='cpu_stop_receipt.json',
        metadata=dict(cpu_rehearsal_only=True, stop_kind=kind))
    validate_cpu_stop_capture(capture, kind)
    return capture


def _admission():
    require(binding(ROOT/ADMISSION_BINDING['path']) == ADMISSION_BINDING, 'Frozen admission source identity')
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module('assets.development_sampling_admission_v7')


def validate_target_seed(target, context, *, root=ROOT, now_epoch=None, guard=None):
    """Validate real current target metadata/capture before a bound CPU stop."""
    admission = _admission()
    guard = admission._observe_inherited_guard() if guard is None else guard
    authority = admission.verify_outcomes(('target',),root=root,guard=guard)
    from assets import development_sampling_final_outcome_v1 as outcome
    outcome.match_record('target',target,authority['target'])
    admission.context_shape(context)
    admission.keys(target, ('schema','kind','fixture_only','context_nonce','issued_utc','expires_utc','identity',
        'producer','supervisor','observations','raw_capture'), 'Exact inherited real target evidence')
    require(target['schema'] == admission.EVIDENCE_SCHEMA and target['kind'] == 'target'
            and target['fixture_only'] is False, 'A real target proof is required; CPU fixture cannot be promoted')
    require(type(target['context_nonce']) is str and re.fullmatch('[0-9a-f]{32}', target['context_nonce']),
            'Current target context nonce')
    now_epoch = time.time() if now_epoch is None else now_epoch
    issued, expires = admission.fresh(target, now_epoch)
    admission.identity_shape(target['identity'], context)
    admission.owned_shape(target['supervisor'], completed=True, stop_reason=None,
                          caps=TARGET_CAPS, issued_epoch=issued)
    require(type(target['supervisor']['elapsed_ticks']) is int
            and target['supervisor']['elapsed_ticks'] < 60*target['supervisor']['clock_descriptor']['frequency_hz']
            and target['supervisor']['observed_worker_tree_peak_rss_bytes'] <= 1 << 30, 'Target bounded completion')
    admission.keys(target['observations'], ('actual_device_query','model_calls','checkpoint_read','archive_read'),
                   'Exact target query observations')
    require(admission.exact(target['observations'],dict(actual_device_query=True,model_calls=0,
            checkpoint_read=False,archive_read=False)), 'Real device query excludes model material')
    admission.binding_shape(target['producer'], expected_path=admission.PRODUCERS['target'], maximum=MAX_METADATA_BYTES)
    admission.binding_shape(target['raw_capture'], expected_path=admission.PROOF_ROOT+'/target_capture.json',
                            maximum=MAX_METADATA_BYTES)
    for row in (target['producer'], target['raw_capture']):
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES,guard=guard)
    # These are source-code bytes, never the bank/checkpoint/encoder material.
    for row in context['source_bindings'].values():
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES,guard=guard)
    capture = admission.strict_json(admission.confined(target['raw_capture']['path'], root),guard=guard)
    expected = {key:value for key,value in target.items() if key != 'raw_capture'}
    expected['schema'] = admission.RAW_SCHEMA
    require(admission.exact(capture, expected), 'Inherited target raw capture exact join')
    target_module = importlib.import_module('assets.probe_development_sampling_target_v7')
    host_id, boot_id = guard.guarded_action('stop:current-host-boot',target_module.current_host_boot_identity)
    require(host_id == target['identity']['host_id'] and boot_id == target['identity']['boot_id'],
            'Inherited target must be current local host and boot')
    for row in (target['producer'], target['raw_capture']):
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES,guard=guard)
    admission.recheck_outcomes(authority,('target',),root=root,guard=guard)
    return issued, expires


def _revoke_created_publication(path, identity):
    """Move only this invocation's inode; a foreign replacement is untouched."""
    path = Path(path)
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (current.st_dev,current.st_ino) != identity or not stat.S_ISREG(current.st_mode):
        return
    rejected = path.with_name(path.stem+'.rejected.'+uuid.uuid4().hex+'.json')
    require(rejected.parent == path.parent and not rejected.exists(), 'Fresh same-directory rejection history')
    path.rename(rejected)


def publish_stop_pair(raw_path, proof_path, raw_bytes, proof_bytes, *, post_raw_validate, post_validate,
        publication_custody=None, root=ROOT, guard=None, phase=None):
    """Exclusive paired publication; retain/revoke our raw/proof on any failure."""
    raw_path,proof_path = Path(raw_path),Path(proof_path)
    require(raw_path.parent == proof_path.parent and raw_path != proof_path,
            'Raw and proof must be distinct same-directory paths')
    require(not raw_path.exists() and not proof_path.exists(), 'Never replace or retry stop evidence')
    require(type(raw_bytes) is bytes and type(proof_bytes) is bytes
            and len(raw_bytes) <= MAX_METADATA_BYTES and len(proof_bytes) <= MAX_METADATA_BYTES,
            'Bounded encoded stop publications')
    created = []
    try:
        for path,payload in ((raw_path,raw_bytes),(proof_path,proof_bytes)):
            with path.open('xb') as stream:
                info = os.fstat(stream.fileno())
                created.append((path,(info.st_dev,info.st_ino)))
                stream.write(payload);stream.flush();os.fsync(stream.fileno())
            if path == raw_path:
                post_raw_validate()
        post_validate()
        if publication_custody is not None:
            from assets import development_sampling_final_outcome_v1 as outcome
            entries = {path.relative_to(root).as_posix():outcome.capture_created(path,identity,root,guard)
                for path,identity in created}
            publication_custody.extend(entries[rel] for rel in outcome.PUBLICATION_PATHS[phase])
    except BaseException as original:
        errors = []
        for path,identity in reversed(created):
            try: _revoke_created_publication(path,identity)
            except BaseException as error:
                errors.append(dict(path=str(path),failure_type=type(error).__name__,message=repr(error)))
        original.owned_publication_revocation_errors = errors
        raise


def run_stop_proof(kind, target, context, output_dir, *, root=ROOT, guard=None):
    """Explicit CPU-only stop bound to a validated current GPU target identity.

    A CPU rehearsal never calls this path. This function publishes the canonical
    raw capture and proof only after actual stop/cleanup and target freshness
    pass. The target's device identity is inherited; this CPU job never queries
    Torch or opens model/array material.
    """
    require(kind in ('wall', 'rss'), 'Only declared production stop kinds')
    admission = _admission()
    guard = admission._observe_inherited_guard() if guard is None else guard
    _, expires = validate_target_seed(target, context, root=root,guard=guard)
    proof_kind = 'owned_stop_'+kind
    proof_dir = admission.confined(admission.PROOF_ROOT, root)
    require(proof_dir.is_dir(), 'Current target proof namespace must already exist')
    proof_path = proof_dir/(proof_kind+'.json')
    raw_path = proof_dir/(proof_kind+'_capture.json')
    require(not proof_path.exists() and not raw_path.exists(), 'Production stop proof is never replaced or retried')
    capture = supervise_owned_worker([sys.executable,'-B',str(Path(__file__).resolve()),'--cpu-worker',kind],
        output_dir,caps=STOP_CAPS,cpu_only=True,fixture_only=False,
        metadata=dict(cpu_rehearsal_only=False,stop_kind=kind,context_nonce=target['context_nonce']))
    owned_capture_path = Path(output_dir)/'owned_capture.json'
    owned_capture_binding = binding(owned_capture_path,root)
    require(canonical(_strict_load(owned_capture_path)) == canonical(capture),
            'Returned owned stop capture must match durable bytes')
    # Reuse the same observed trigger controls without relabeling the stored job.
    control = copy.deepcopy(capture)
    control['fixture_only'] = True
    control['metadata']['cpu_rehearsal_only'] = True
    validate_cpu_stop_capture(control,kind)
    validate_target_seed(target,context,root=root,guard=guard)
    issued_epoch = int(time.time())
    require(issued_epoch < expires, 'Target expired before stop seal')
    producer = admission.binding(Path(__file__).resolve(),root)
    require(producer in capture['source_bindings'], 'Stop producer exact actual-job source binding')
    record = dict(schema=admission.EVIDENCE_SCHEMA,kind=proof_kind,fixture_only=False,
        context_nonce=target['context_nonce'],issued_utc=utc(issued_epoch),expires_utc=utc(expires),
        identity=copy.deepcopy(target['identity']),producer=producer,
        supervisor=copy.deepcopy(capture['supervisor']),observations=dict(cpu_only=True,model_calls=0,
            cuda_calls=0,arrays_decoded=False,trigger_observed=True))
    raw = copy.deepcopy(record)
    raw['schema'] = admission.RAW_SCHEMA
    # Count both parent seals as part of this job's aggregate export.
    initial = record['supervisor']['aggregate_encoded_bytes']
    for _ in range(12):
        raw['supervisor'] = copy.deepcopy(record['supervisor'])
        raw_bytes = (json.dumps(raw,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
        record['raw_capture'] = dict(path=raw_path.relative_to(Path(root).resolve()).as_posix(),
            bytes=len(raw_bytes),sha256=hashlib.sha256(raw_bytes).hexdigest())
        proof_bytes = (json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
        total = initial+len(raw_bytes)+len(proof_bytes)
        if total == record['supervisor']['aggregate_encoded_bytes']:
            break
        record['supervisor']['aggregate_encoded_bytes'] = total
    else:
        raise StopProbeError('Production stop seal byte-count fixed point')
    require(total <= STOP_CAPS['export_bytes'], 'Stop job plus raw/proof seals in cap')
    admission.owned_shape(record['supervisor'],completed=False,
        stop_reason='WALL_DEADLINE' if kind=='wall' else 'OWNED_RSS_LIMIT',caps=STOP_CAPS,issued_epoch=issued_epoch)
    def recheck_job_and_target():
        validate_target_seed(target,context,root=root,guard=guard)
        require(time.time() < expires, 'Target expired during stop publication')
        sample = _clock_module().NativeQPC().sample()
        descriptor = capture['supervisor']['clock_descriptor']
        tick = _contract().require_domain(descriptor, sample)
        require(100*(tick-descriptor['owner_start_tick']) <= 401*descriptor['frequency_hz'],
                'Stop plus cleanup/publication exceeds unchanged raw aggregate cap')
        # Zero-byte raw logs are permitted; these are not E177 proof files.
        for item in [owned_capture_binding,*capture['source_bindings'],
                     *capture['raw_log_bindings'],*capture['worker_artifact_bindings']]:
            require(binding(Path(root)/item['path'],root) == item, 'Bound owned stop source/log/artifact drift')
        require(binding(Path(__file__).resolve(),root) == producer, 'Stop producer changed before seal')
    def post_raw_validate():
        recheck_job_and_target()
        require(admission.exact(admission.strict_json(raw_path),raw), 'Published raw stop capture differs')
    def post_validate():
        post_raw_validate()
        require(admission.exact(admission.strict_json(proof_path),record), 'Published canonical stop proof differs')
        require(admission.exact(admission.metadata_binding(raw_path.relative_to(Path(root).resolve()).as_posix(),root),
                                record['raw_capture']), 'Published stop raw binding differs')
    recheck_job_and_target()
    # The complete publication (write/flush/fsync/source/clock checks) is one
    # fail-closed transaction. Only our created inode is moved to history.
    publication_custody = []
    publish_stop_pair(raw_path,proof_path,raw_bytes,proof_bytes,
                      post_raw_validate=post_raw_validate,post_validate=post_validate,
                      publication_custody=publication_custody,root=root,guard=guard,phase=proof_kind)
    from assets import development_sampling_final_outcome_v1 as outcome
    return record,outcome.make_terminal(proof_kind,publication_custody,root,guard)


def _cpu_worker(kind):
    require(kind in ('wall','rss') and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Owned CPU worker only')
    nonce = os.environ.get('DIFFSHEG_OWNER_NONCE','')
    require(re.fullmatch('[0-9a-f]{32}',nonce), 'Owned worker nonce environment')
    owner_pid = int(os.environ['DIFFSHEG_OWNER_PID'])
    require(owner_pid > 0 and owner_pid != os.getpid(), 'Owned worker parent identity')
    require(canonical(json.loads(os.environ['DIFFSHEG_OWNER_CAPS_JSON'])) == canonical(STOP_CAPS),
            'Fixed CPU stop worker caps')
    context = observe_worker_context(Path(os.environ['DIFFSHEG_OWNER_OUTPUT_DIR']), STOP_CAPS)
    require(context['nonce'] == nonce and context['owner']['pid'] == owner_pid, 'Current CPU worker raw ownership context')
    print(canonical(dict(schema=WORKER_SCHEMA,nonce=nonce,owner_pid=owner_pid,pid=os.getpid())),flush=True)
    if kind == 'rss':
        allocation = bytearray(80 << 20)
        for index in range(0,len(allocation),4096):
            allocation[index] = 1
        # Keep the resident payload alive; the parent owns the stop.
        time.sleep(20)
        require(len(allocation) == 80 << 20,'Resident allocation identity')
    else:
        time.sleep(20)
    raise StopProbeError('Worker survived the parent-owned CPU stop deadline')


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',stop_caps=copy.deepcopy(STOP_CAPS),
        target_caps=copy.deepcopy(TARGET_CAPS),source_cost_caps=copy.deepcopy(COST_CAPS),
        cpu_rehearsal_fixture_only=True,real_target_required_for_production_stop=True,
        process_launches=0,file_reads=0,file_writes=0,model_calls=0,cuda_calls=0,arrays_decoded=False,
        gpu_evidence_admitted=False,sampling_dispatched=False,training_authorized=False,
        automatic_retries=0,budget_extension=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--cpu-rehearsal',choices=('wall','rss'))
    parser.add_argument('--production-stop',choices=('wall','rss'))
    parser.add_argument('--target-proof',help='Fixed current target proof path only')
    parser.add_argument('--request',help='Current E177 request metadata path')
    parser.add_argument('--output')
    parser.add_argument('--cpu-worker',choices=('wall','rss'),help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cpu_worker:
        require(not args.cpu_rehearsal and not args.production_stop and not args.describe
                and args.output is None and args.target_proof is None and args.request is None,
                'Owned worker mode cannot mix parent arguments')
        _cpu_worker(args.cpu_worker)
        return 2
    require(not (args.cpu_rehearsal and args.production_stop),'One explicit producer mode')
    if args.production_stop:
        require(args.output and args.request and args.target_proof and not args.describe,
                'Production stop requires explicit current request/target and fresh output')
        admission = _admission()
        require(args.target_proof == admission.PROOF_PATHS['target'], 'Fixed production target namespace')
        guard = admission._observe_inherited_guard()
        admission.verify_outcomes(('target',),root=ROOT,guard=guard)
        request = admission.validate_request(admission.strict_json(admission.confined(args.request),guard=guard),guard=guard)
        target = admission.strict_json(admission.confined(args.target_proof),guard=guard)
        output = ROOT/args.output if not Path(args.output).is_absolute() else Path(args.output)
        record,terminal = run_stop_proof(args.production_stop,target,request['context'],output,guard=guard)
        print(canonical(dict(status='CURRENT_CPU_STOP_PROOF_REQUIRES_INDEPENDENT_REVIEW',
            fixture_only=False,kind=record['kind'],proof=admission.metadata_binding(admission.PROOF_PATHS[record['kind']],ROOT),
            gpu_evidence_admitted=False,sampling_dispatched=False,publication_terminal=terminal)))
        return 0
    if not args.cpu_rehearsal:
        require(args.output is None and args.target_proof is None and args.request is None,
                'Inputs/output are only accepted with explicit producer mode')
        print(canonical(describe()))
        return 0
    require(args.output and not args.describe and args.target_proof is None and args.request is None,
            'Explicit CPU rehearsal requires fresh output; target/request cannot promote fixture')
    output = ROOT/args.output if not Path(args.output).is_absolute() else Path(args.output)
    capture = run_cpu_rehearsal(args.cpu_rehearsal,output)
    print(canonical(dict(status='PASS_ACTUAL_CPU_OWNED_STOP_REHEARSAL_ONLY',kind=args.cpu_rehearsal,
        fixture_only=True,cpu_rehearsal_only=True,receipt=binding(output/'cpu_stop_receipt.json'),
        execution_elapsed_ticks=capture['supervisor']['execution_elapsed_ticks'],
        cleanup_elapsed_ticks=capture['supervisor']['cleanup_elapsed_ticks'],
        frequency_hz=capture['supervisor']['clock_descriptor']['frequency_hz'],
        owned_tree_peak_rss_bytes=capture['supervisor']['observed_worker_tree_peak_rss_bytes'],
        gpu_evidence_admitted=False,model_calls=0,cuda_calls=0)))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (StopProbeError,OSError,KeyError,TypeError,ValueError,RecursionError) as error:
        print(canonical(dict(status='NOT_ADMITTED',error=str(error),automatic_retries=0,
            clock_failure=getattr(error,'owned_clock_native_receipt',None),
            metadata_publication_failure=getattr(error,'metadata_publish_receipt',None),
            gpu_evidence_admitted=False)),file=sys.stderr)
        raise SystemExit(2)
