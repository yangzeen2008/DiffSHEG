"""Own one CPU bank worker and seal independently observed stopping evidence.

This API never dispatches by import or by running this module. It reads process
metadata and file sizes, never bank arrays. Windows Job containment is installed
before a suspended child runs; Linux uses an owned new session. RSS is polled,
not an OS hard allocation limit. All termination uses PID plus creation time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import uuid

import psutil

SCHEMA = 'development_condition_bank_supervisor_v1'
POLL_SECONDS = .025
TERMINATE_GRACE_SECONDS = .4
KILL_WAIT_SECONDS = 1.
RECEIPT_RESERVE_BYTES = 64 << 10
MAX_WALL_SECONDS = 60
MAX_RSS_BYTES = 1 << 30
MAX_EXPORT_BYTES = 32 << 20
RESERVED = ('worker_stdout.log', 'worker_stderr.log', 'supervisor_receipt.json')


class SupervisionError(RuntimeError):
    pass


def _require(value, message):
    if not value:
        raise SupervisionError(message)


def _identity(process):
    created = process.create_time()
    _require(type(created) in (int, float) and math.isfinite(created) and created > 0, 'Finite creation time')
    return {'pid': process.pid, 'create_time': created}


def _current(identity):
    """Return only the same still-live process; a reused PID is never owned."""
    try:
        process = psutil.Process(identity['pid'])
        if process.create_time() != identity['create_time']:
            return None
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process
    except psutil.NoSuchProcess:
        return None


def _signal_identity(identity, action):
    process = _current(identity)
    if process is None:
        return False
    _require(process.pid != os.getpid(), 'Never signal supervisor itself')
    # The identity is checked again immediately before the process operation.
    _require(process.create_time() == identity['create_time'], 'Creation time changed before signal')
    getattr(process, action)()
    return True


def _tree_members(job, leader_pid, ledger, owner_username):
    candidates = []
    if job is not None:
        # Native Job membership also finds a descendant whose leader already
        # exited before the next psutil ancestry poll.
        candidates = list(job.members())
    elif leader_pid is not None and sys.platform.startswith('linux'):
        for process in psutil.process_iter(['pid']):
            try:
                if os.getsid(process.pid) == leader_pid and process.username() == owner_username:
                    candidates.append(process.pid)
            except (psutil.NoSuchProcess, ProcessLookupError):
                continue
            except PermissionError:
                # Process sessions of other users are outside our ownership.
                continue
    for pid in candidates:
        try:
            process = psutil.Process(pid)
            identity = _identity(process)
            _require(pid != os.getpid() and process.username() == owner_username, 'Observed owned process user/identity')
            if pid in ledger:
                _require(identity == {key: ledger[pid][key] for key in ('pid', 'create_time')}, 'Owned PID reuse rejected')
            else:
                ledger[pid] = {**identity, 'first_observed_monotonic': time.monotonic()}
        except psutil.NoSuchProcess:
            continue
    _require(len(ledger) <= 256, 'Owned process ledger cap')
    live, zombies, rss = [], [], 0
    for pid, identity in ledger.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() != identity['create_time']:
                continue
            if process.status() == psutil.STATUS_ZOMBIE:
                zombies.append(dict(identity))
            elif process.is_running():
                size = process.memory_info().rss
                _require(type(size) is int and size >= 0, 'Owned RSS exact bytes')
                live.append(dict(identity))
                rss += size
        except psutil.NoSuchProcess:
            continue
    return live, zombies, rss, len(candidates)


def _encoded_bytes(output):
    total, count = 0, 0
    for path in output.rglob('*'):
        info = path.lstat()
        _require(not stat.S_ISLNK(info.st_mode), 'Output symlink rejected')
        if stat.S_ISDIR(info.st_mode):
            continue
        _require(stat.S_ISREG(info.st_mode), 'Only regular encoded artifacts')
        count += 1
        _require(count <= 256, 'Encoded artifact count cap')
        total += info.st_size
    return total


def _file_binding(path, base):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return {'path': path.relative_to(base).as_posix(), 'bytes': path.stat().st_size,
            'sha256': digest.hexdigest()}


def _cleanup(process, job, ledger, leader_pid, owner_username):
    errors = []
    started = time.monotonic()
    for action, duration in [('terminate', TERMINATE_GRACE_SECONDS), ('kill', KILL_WAIT_SECONDS)]:
        try:
            live, _, _, _ = _tree_members(job, leader_pid, ledger, owner_username)
        except BaseException as error:
            errors.append('cleanup observation: ' + repr(error))
            live = [entry for entry in ledger.values() if entry['pid'] != os.getpid()]
        # Children first, with exact creation-time checks before every signal.
        for identity in sorted(live, key=lambda item: item['create_time'], reverse=True):
            try:
                _signal_identity(identity, action)
            except psutil.NoSuchProcess:
                pass
            except BaseException as error:
                errors.append(action + ': ' + repr(error))
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if process is not None:
                process.poll()  # Reap our directly owned leader on POSIX.
            try:
                live, zombies, _, native_count = _tree_members(job, leader_pid, ledger, owner_username)
                if not live and not zombies and native_count == 0:
                    break
            except BaseException as error:
                errors.append('cleanup verification: ' + repr(error))
                break
            time.sleep(POLL_SECONDS)
    try:
        if process is not None:
            process.poll()
        live, zombies, _, native_count = _tree_members(job, leader_pid, ledger, owner_username)
    except BaseException as error:
        errors.append('final cleanup observation: ' + repr(error))
        live, zombies, native_count = list(ledger.values()), [], -1
    if job is not None and (live or native_count):
        try:
            job.hard_stop()  # Native fallback contains only this owned Job.
            deadline = time.monotonic() + KILL_WAIT_SECONDS
            while time.monotonic() < deadline:
                if process is not None:
                    process.poll()
                live, zombies, _, native_count = _tree_members(job, leader_pid, ledger, owner_username)
                if not live and not zombies and native_count == 0:
                    break
                time.sleep(POLL_SECONDS)
        except BaseException as error:
            errors.append('native owned Job kill fallback: ' + repr(error))
    return {'cleanup_verified': not live and not zombies and native_count == 0 and not errors,
            'remaining_running': live, 'remaining_zombie': zombies,
            'native_owned_members_after_cleanup': native_count, 'cleanup_errors': errors,
            'cleanup_seconds': time.monotonic() - started,
            'cleanup_outside_successful_compute_budget': True}


def _encoded_receipt(receipt, existing_bytes):
    # Iterate the byte-count fields until the JSON's own decimal width is fixed.
    receipt['terminal_receipt_encoded_bytes'] = 0
    receipt['encoded_total_bytes_with_receipt'] = existing_bytes
    for _ in range(10):
        raw = (json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        length = len(raw)
        if receipt['terminal_receipt_encoded_bytes'] == length and receipt['encoded_total_bytes_with_receipt'] == existing_bytes + length:
            return raw
        receipt['terminal_receipt_encoded_bytes'] = length
        receipt['encoded_total_bytes_with_receipt'] = existing_bytes + length
    raise SupervisionError('Terminal receipt byte-count did not converge')


def supervise(command, output_dir, wall_seconds=60, rss_bytes=1 << 30, export_bytes=32 << 20):
    """Run once. Return a durable receipt; STOP is never an automatic retry.

    The caller may create an empty output directory first. The worker may only
    publish below it. Supervisor files and the terminal proof share the encoded
    export budget. Failure proof is retained even when a failed payload exceeds
    that budget; it never admits the bank. No prior file is deleted or replaced.
    """
    started = time.monotonic()  # Before checks, Job creation, launch or imports.
    _require(type(command) in (list, tuple) and command and all(type(item) is str and item for item in command), 'Explicit argv required')
    _require(type(wall_seconds) in (int, float) and math.isfinite(wall_seconds) and 0 < wall_seconds <= MAX_WALL_SECONDS, 'Bounded wall budget')
    _require(type(rss_bytes) is int and 0 < rss_bytes <= MAX_RSS_BYTES, 'Bounded exact RSS bytes')
    _require(type(export_bytes) is int and 0 < export_bytes <= MAX_EXPORT_BYTES, 'Bounded exact export bytes')
    output = Path(output_dir).absolute()
    _require(output.resolve() == output and not any(path.is_symlink() for path in [output, *output.parents]), 'Plain resolved output directory')
    if output.exists():
        _require(output.is_dir() and not any(output.iterdir()), 'Supervisor only accepts a fresh empty directory')
    else:
        output.mkdir(parents=False, exist_ok=False)
    nonce = uuid.uuid4().hex
    owner = _identity(psutil.Process(os.getpid()))
    owner_username = psutil.Process(os.getpid()).username()
    env = os.environ.copy()
    env.update(DIFFSHEG_CPU_STARTED_MONOTONIC=repr(started), DIFFSHEG_CPU_OWNER_NONCE=nonce,
               DIFFSHEG_CPU_OWNER_PID=str(os.getpid()), DIFFSHEG_CPU_WALL_SECONDS=repr(wall_seconds),
               DIFFSHEG_CPU_EXPORT_RESERVED_BYTES=str(RECEIPT_RESERVE_BYTES), CUDA_VISIBLE_DEVICES='')
    root = Path(__file__).resolve().parents[1]
    sources = [_file_binding(Path(__file__).resolve(), root),
               _file_binding(root/'utils/rollout_process_supervisor.py', root)]
    receipt = {'schema': SCHEMA, 'status': 'STOP_INCOMPLETE_CPU_BANK_WORKER', 'completed': False,
               'nonce': nonce, 'owner': owner, 'aggregate_started_monotonic': started,
               'aggregate_deadline_monotonic': started + wall_seconds, 'wall_seconds': wall_seconds,
               'rss_bytes': rss_bytes, 'export_bytes': export_bytes, 'receipt_reserved_bytes': RECEIPT_RESERVE_BYTES,
               'command': list(command), 'command_sha256': hashlib.sha256(json.dumps(list(command)).encode()).hexdigest(),
               'worker_pid': None, 'worker_create_time': None, 'worker_returncode': None,
               'owned_identities': [], 'process_tree_peak_rss_bytes': 0, 'stop_reason': None,
               'budget_exceeded': False, 'automatic_retries': 0, 'launch_count': 0,
               'containment': 'windows_suspended_job' if os.name == 'nt' else 'linux_new_session',
               'rss_control': 'Parent-polled sum of live owned RSS, not an OS hard allocation limit',
               'source_bindings': sources, 'psutil_version': psutil.__version__,
               'supervisor_reads_bank_arrays': False, 'supervisor_imported_torch': 'torch' in sys.modules,
               'supervisor_invoked_model_or_cuda_api': False}
    process = job = None
    ledger = {}
    leader_pid = None
    stop = None
    stdout_path, stderr_path = output/RESERVED[0], output/RESERVED[1]
    try:
        with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
            if os.name == 'nt':
                from utils.rollout_process_supervisor import _WindowsJob
                job = _WindowsJob()
            else:
                _require(sys.platform.startswith('linux'), 'Only proven Windows/Linux ownership is admitted')
            _require(time.monotonic() - started < wall_seconds, 'Deadline before launch')
            options = {'creationflags': 0x08000000 | 0x00000004} if os.name == 'nt' else {'start_new_session': True}
            process = subprocess.Popen(list(command), stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
                                       env=env, shell=False, **options)
            leader_pid = process.pid
            receipt['launch_count'] = 1
            identity = _identity(psutil.Process(leader_pid))
            ledger[leader_pid] = {**identity, 'first_observed_monotonic': time.monotonic()}
            receipt.update(worker_pid=leader_pid, worker_create_time=identity['create_time'])
            if job is not None:
                job.attach_and_resume(process)
            while stop is None:
                code = process.poll()  # Reap the direct leader before tree proof.
                now = time.monotonic()
                live, zombies, rss, native_count = _tree_members(job, leader_pid, ledger, owner_username)
                receipt['process_tree_peak_rss_bytes'] = max(receipt['process_tree_peak_rss_bytes'], rss)
                if now - started >= wall_seconds:
                    stop = 'INCLUSIVE_PARENT_WALL_CAP'
                elif rss > rss_bytes:
                    stop = 'OWNED_PROCESS_TREE_RSS_CAP'
                elif _encoded_bytes(output) > max(0, export_bytes - RECEIPT_RESERVE_BYTES):
                    stop = 'ENCODED_EXPORT_CAP_OR_RECEIPT_RESERVE'
                else:
                    if code is not None:
                        if code != 0:
                            stop = 'WORKER_NONZERO_EXIT'
                        elif live or zombies or native_count:
                            stop = 'LEADER_EXITED_WITH_OWNED_DESCENDANTS'
                        else:
                            break
                if stop is None:
                    time.sleep(min(POLL_SECONDS, max(0., started + wall_seconds - time.monotonic())))
    except BaseException as error:
        stop = stop or 'SUPERVISION_OR_WORKER_LAUNCH_ERROR'
        receipt['supervision_error'] = repr(error)
    finally:
        receipt['execution_stopped_monotonic'] = time.monotonic()
        cleanup = _cleanup(process, job, ledger, leader_pid, owner_username)
        receipt.update(cleanup)
        if process is not None:
            receipt['worker_returncode'] = process.poll()
        if job is not None:
            try:
                _require(not job.members(), 'Native Job must be empty before close')
                job.close()
            except BaseException as error:
                receipt['cleanup_errors'].append('Job close: ' + repr(error))
                receipt['cleanup_verified'] = False
        receipt['owned_identities'] = list(ledger.values())
    if not receipt['cleanup_verified']:
        stop = stop or 'OWNED_CLEANUP_UNVERIFIED'
    if time.monotonic() - started >= wall_seconds:
        stop = stop or 'INCLUSIVE_PARENT_WALL_CAP_DURING_CLEANUP_OR_SEAL'
    receipt['stop_reason'] = stop
    receipt['budget_exceeded'] = bool(stop and ('WALL_CAP' in stop or 'RSS_CAP' in stop or 'EXPORT_CAP' in stop))
    receipt['elapsed_seconds_before_terminal_seal'] = time.monotonic() - started
    receipt['raw_log_bindings'] = [_file_binding(path, output) for path in (stdout_path, stderr_path)]
    _require(sources == [_file_binding(root/item['path'], root) for item in sources], 'Supervisor source identity changed')
    receipt['encoded_total_bytes_before_receipt'] = _encoded_bytes(output)
    if stop is None and receipt['launch_count'] == 1 and receipt['worker_returncode'] == 0 and receipt['cleanup_verified']:
        receipt.update(status='PASS_CPU_BANK_WORKER_OWNED_RESOURCE_AND_CLEANUP_GATES', completed=True)
    raw = _encoded_receipt(receipt, receipt['encoded_total_bytes_before_receipt'])
    if len(raw) > RECEIPT_RESERVE_BYTES or receipt['encoded_total_bytes_with_receipt'] > export_bytes:
        receipt.update(status='STOP_INCOMPLETE_CPU_BANK_WORKER', completed=False,
                       stop_reason=stop or 'ENCODED_EXPORT_CAP_AT_TERMINAL_SEAL', budget_exceeded=True)
        raw = _encoded_receipt(receipt, receipt['encoded_total_bytes_before_receipt'])
    if receipt['completed'] and time.monotonic() - started >= wall_seconds:
        receipt.update(status='STOP_INCOMPLETE_CPU_BANK_WORKER', completed=False,
                       stop_reason='INCLUSIVE_PARENT_WALL_CAP_BEFORE_TERMINAL_SEAL', budget_exceeded=True)
        raw = _encoded_receipt(receipt, receipt['encoded_total_bytes_before_receipt'])
    path = output/RESERVED[2]
    pending = output/('supervisor_receipt.' + nonce + '.pending')
    with pending.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    published = False
    late_stop = None
    try:
        if receipt['completed'] and (time.monotonic() - started >= wall_seconds or _encoded_bytes(output) > export_bytes):
            late_stop = 'TERMINAL_STAGE_WRITE_WALL_OR_EXPORT_CAP'
        if late_stop is None:
            os.link(pending, path)
            published = True
            pending.unlink()  # Only this invocation's newly created alias.
            if receipt['completed'] and (time.monotonic() - started >= wall_seconds or _encoded_bytes(output) > export_bytes):
                late_stop = 'FINAL_TERMINAL_PUBLICATION_WALL_OR_EXPORT_CAP'
    except BaseException as error:
        late_stop = 'TERMINAL_PUBLICATION_ERROR'
        receipt['terminal_publication_error'] = repr(error)
    if late_stop is not None:
        # Revoke only our fresh owned canonical publication, retaining its exact
        # bytes as rejected history. An old caller file is never overwritten.
        if published:
            rejected_path = output/('supervisor_receipt.' + nonce + '.rejected.json')
            os.link(path, rejected_path)
            path.unlink()
        receipt.update(status='STOP_TERMINAL_PUBLICATION_EXCEEDED_BUDGET', completed=False,
                       stop_reason=late_stop, budget_exceeded=('CAP' in late_stop),
                       historical_terminal_receipt_admitted=False)
        receipt['encoded_total_bytes_before_receipt'] = _encoded_bytes(output)
        failed_raw = _encoded_receipt(receipt, receipt['encoded_total_bytes_before_receipt'])
        with path.open('xb') as stream:
            stream.write(failed_raw); stream.flush(); os.fsync(stream.fileno())
    return receipt


if __name__ == '__main__':
    print(json.dumps({'schema': SCHEMA, 'status': 'API_ONLY_NO_WORKER_DISPATCH', 'worker_launches': 0}))
