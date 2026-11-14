"""Standard-library watchdog for isolated zero-update diagnostic workers.

The parent owns wall deadlines and observes process-tree RSS independently of
worker progress. CUDA allocator and gradient storage are worker telemetry plus
cooperative/allocator constraints, not a parent-enforced physical VRAM limit.
No shell, checkpoint loader, CUDA library or remote transport is used here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import time
import uuid


HEARTBEAT_KEYS = frozenset(('schema_version', 'nonce', 'pid', 'seq', 'case_id', 'stage',
                            'monotonic_seconds', 'cuda_allocated_bytes', 'cuda_reserved_bytes',
                            'cpu_gradient_storage_bytes', 'optimizer_updates'))
FINISH_KEYS = frozenset(('schema_version', 'nonce', 'pid', 'status', 'case_ids',
                        'optimizer_updates', 'training_authorized', 'heartbeat_seq'))
DEFAULTS = {'startup_grace_seconds': 60., 'heartbeat_timeout_seconds': 90., 'poll_seconds': .2,
            'terminate_grace_seconds': 2., 'kill_wait_seconds': 2.}
BUDGET_KEYS = frozenset(('wall_time_seconds', 'case_wall_time_seconds', 'host_rss_bytes',
                         'cuda_allocated_bytes', 'cpu_gradient_storage_bytes', 'case_ids',
                         'aggregate_started_monotonic', *DEFAULTS))
_RESERVED = ('worker.log', 'heartbeat.json', 'worker_finish.json', 'supervisor_receipt.json', 'stop_requested.json')
_MAX = {'wall_time_seconds': 3600., 'case_wall_time_seconds': 1800.,
        'host_rss_bytes': 32 << 30, 'cuda_allocated_bytes': 32 << 30,
        'cpu_gradient_storage_bytes': 8 << 30, **DEFAULTS}


def _finite_number(value, name, *, positive=True):
    if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError('Invalid finite budget value: ' + name)
    return float(value)


def _budget(value, entered):
    required = {'wall_time_seconds', 'case_wall_time_seconds', 'host_rss_bytes',
                'cuda_allocated_bytes', 'cpu_gradient_storage_bytes', 'case_ids'}
    optional = set(DEFAULTS) | {'aggregate_started_monotonic'}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - optional:
        raise ValueError('Unexpected or missing supervisor budget fields')
    budget = {**DEFAULTS, **value}
    for name in _MAX:
        number = _finite_number(budget[name], name)
        if number > _MAX[name]:
            raise ValueError('Supervisor budget exceeds the frozen maximum: ' + name)
        if name.endswith('_bytes') and type(budget[name]) is not int:
            raise ValueError('Resource bytes must be integers: ' + name)
    cases = budget['case_ids']
    if (not isinstance(cases, list) or not cases
            or any(not isinstance(case, str) or not case or len(case) > 256 for case in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError('Unique nonempty ordered case_ids are required')
    budget['case_ids'] = list(cases)
    started = budget.get('aggregate_started_monotonic', entered)
    _finite_number(started, 'aggregate_started_monotonic', positive=False)
    if started > entered:
        raise ValueError('Aggregate start cannot be later than supervisor entry')
    budget['aggregate_started_monotonic'] = started
    return budget


def _unique_pairs(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate JSON field: ' + name)
        result[name] = value
    return result


def _open_read_descriptor(path):
    if os.name != 'nt':
        return os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    # os.open on Windows omits delete sharing, intermittently blocking the
    # worker's atomic replace. Open an immutable old-file handle that permits
    # replacing its directory entry while this bounded read completes.
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80 | 0x200000, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (2, 3):
            raise FileNotFoundError(error, 'Telemetry file missing', str(path))
        raise ctypes.WinError(error)
    try:
        class AttributeTag(ctypes.Structure):
            _fields_ = [('attributes', wintypes.DWORD), ('tag', wintypes.DWORD)]
        attrs = AttributeTag()
        if not kernel.GetFileInformationByHandleEx(handle, 9, ctypes.byref(attrs), ctypes.sizeof(attrs)):
            raise ctypes.WinError(ctypes.get_last_error())
        if attrs.attributes & (0x400 | 0x10):
            raise ValueError('Telemetry cannot be a Windows reparse point or directory')
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None  # descriptor now owns the native handle.
        return descriptor
    finally:
        if handle is not None:
            kernel.CloseHandle(handle)


def _read_json(path, limit):
    """Reject FIFOs/symlinks/oversized files before potentially blocking reads."""
    if os.name != 'nt':
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('Telemetry must be a bounded regular file')
    handle = _open_read_descriptor(path)
    try:
        info = os.fstat(handle)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('Telemetry file type changed')
        with os.fdopen(handle, 'rb') as stream:
            handle = None
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError('Telemetry size cap exceeded')
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_pairs,
                           parse_constant=lambda item: (_ for _ in ()).throw(ValueError('Nonfinite JSON number')))
        return value, hashlib.sha256(raw).hexdigest()
    finally:
        if handle is not None:
            os.close(handle)


def _atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _heartbeat(value, *, nonce, pid, now, entered):
    if not isinstance(value, dict) or set(value) != HEARTBEAT_KEYS:
        raise ValueError('Heartbeat schema mismatch')
    if (type(value['schema_version']) is not int or value['schema_version'] != 1
            or value['nonce'] != nonce or type(value['pid']) is not int or value['pid'] != pid
            or not _integer(value['seq'], minimum=1) or type(value['optimizer_updates']) is not int
            or value['optimizer_updates'] != 0):
        raise ValueError('Heartbeat identity/sequence/update contract mismatch')
    if any(not isinstance(value[key], str) or not value[key] or len(value[key]) > 256
           for key in ('case_id', 'stage')):
        raise ValueError('Heartbeat case/stage missing')
    stamp = _finite_number(value['monotonic_seconds'], 'heartbeat monotonic_seconds', positive=False)
    if stamp < entered or stamp > now + 1.:
        raise ValueError('Heartbeat timestamp is outside the worker lifetime')
    for key in ('cuda_allocated_bytes', 'cuda_reserved_bytes', 'cpu_gradient_storage_bytes'):
        if not _integer(value[key]):
            raise ValueError('Heartbeat resource bytes must be nonnegative integers')
    if value['cuda_reserved_bytes'] < value['cuda_allocated_bytes']:
        raise ValueError('CUDA reserved cannot be below allocated')
    if value['stage'] in ('telemetry_error', 'worker_error', 'failed'):
        raise ValueError('Worker explicitly reported a failed telemetry/stage')
    return value


def _parse_linux_stat(text, page_size):
    end = text.rfind(')')
    if end < 0:
        raise ValueError('Malformed /proc stat')
    pid = int(text.split(' ', 1)[0]); fields = text[end + 2:].split()
    if len(fields) < 22:
        raise ValueError('Truncated /proc stat')
    return {'pid': pid, 'state': fields[0], 'ppid': int(fields[1]), 'pgrp': int(fields[2]),
            'start_ticks': int(fields[19]), 'rss_bytes': max(0, int(fields[21])) * page_size}


class _LinuxTree:
    def __init__(self, process):
        self.process, self.pgid, self.known = process, process.pid, {}
        self.page_size = os.sysconf('SC_PAGE_SIZE')

    def members(self):
        nodes = {}
        for entry in os.scandir('/proc'):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                text = (Path(entry.path) / 'stat').read_text(encoding='utf-8')
                nodes[pid] = _parse_linux_stat(text, self.page_size)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                if pid in self.known or pid == self.process.pid:
                    raise
                # Owned same-user descendants are readable; unrelated private
                # processes need not be included in this process-group query.
        selected = {pid for pid, node in nodes.items() if node['pgrp'] == self.pgid}
        selected |= {pid for pid, ticks in self.known.items() if pid in nodes and nodes[pid]['start_ticks'] == ticks}
        selected.add(self.process.pid)
        while True:
            more = {pid for pid, node in nodes.items() if node['ppid'] in selected}
            if more <= selected:
                break
            selected |= more
        owned = {pid: nodes[pid] for pid in selected if pid in nodes}
        self.known.update({pid: node['start_ticks'] for pid, node in owned.items()})
        return owned

    def soft_stop(self):
        self._signal(signal.SIGTERM)

    def hard_stop(self):
        self._signal(signal.SIGKILL)

    def _signal(self, number):
        members = self.members()
        try:
            os.killpg(self.pgid, number)
        except ProcessLookupError:
            pass
        for pid, node in members.items():
            if node['pgrp'] != self.pgid and node['state'] != 'Z':
                try:
                    os.kill(pid, number)
                except ProcessLookupError:
                    pass

    def close(self):
        pass


class _WindowsJob:
    """Job containment is installed while the primary child is suspended."""
    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ctypes, self.w = ctypes, wintypes
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
        k = self.kernel
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]; k.CreateJobObjectW.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]; k.OpenProcess.restype = wintypes.HANDLE
        k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        class Limits(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                        ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ('ReadOperationCount', 'WriteOperationCount',
                'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
        class Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', Limits), ('IoInfo', IO)] + [(name, ctypes.c_size_t) for name in
                ('ProcessMemoryLimit', 'JobMemoryLimit', 'PeakProcessMemoryUsed', 'PeakJobMemoryUsed')]
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
                ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        self.Counters = Counters
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        self.handle = k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended(); limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error()); self.close(); raise error
        self.process = None

    def attach_and_resume(self, process):
        c, w, k = self.ctypes, self.w, self.kernel
        self.process = process
        if not k.AssignProcessToJobObject(self.handle, w.HANDLE(int(process._handle))):
            raise c.WinError(c.get_last_error())
        class ThreadEntry(c.Structure):
            _fields_ = [('dwSize', w.DWORD), ('cntUsage', w.DWORD), ('th32ThreadID', w.DWORD),
                        ('th32OwnerProcessID', w.DWORD), ('tpBasePri', w.LONG), ('tpDeltaPri', w.LONG), ('dwFlags', w.DWORD)]
        k.CreateToolhelp32Snapshot.argtypes = [w.DWORD, w.DWORD]; k.CreateToolhelp32Snapshot.restype = w.HANDLE
        k.Thread32First.argtypes = [w.HANDLE, c.POINTER(ThreadEntry)]; k.Thread32Next.argtypes = [w.HANDLE, c.POINTER(ThreadEntry)]
        k.OpenThread.argtypes = [w.DWORD, w.BOOL, w.DWORD]; k.OpenThread.restype = w.HANDLE
        k.ResumeThread.argtypes = [w.HANDLE]; k.ResumeThread.restype = w.DWORD
        snapshot = k.CreateToolhelp32Snapshot(4, 0)
        if snapshot == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        tids, entry = [], ThreadEntry(); entry.dwSize = c.sizeof(entry)
        try:
            exists = k.Thread32First(snapshot, c.byref(entry))
            while exists:
                if entry.th32OwnerProcessID == process.pid:
                    tids.append(entry.th32ThreadID)
                exists = k.Thread32Next(snapshot, c.byref(entry))
        finally:
            k.CloseHandle(snapshot)
        if len(tids) != 1:
            raise RuntimeError('Suspended worker must have exactly one primary thread')
        thread = k.OpenThread(2, False, tids[0])  # THREAD_SUSPEND_RESUME
        if not thread:
            raise c.WinError(c.get_last_error())
        try:
            previous = k.ResumeThread(thread)
            if previous != 1:
                raise RuntimeError('Primary worker thread was not singly suspended')
        finally:
            k.CloseHandle(thread)

    def members(self):
        c, w, k = self.ctypes, self.w, self.kernel
        capacity = 64
        while capacity <= 65536:
            raw = c.create_string_buffer(8 + c.sizeof(c.c_size_t) * capacity)
            if k.QueryInformationJobObject(self.handle, 3, raw, c.sizeof(raw), None):
                count = c.c_ulong.from_buffer(raw, 4).value
                if count > capacity:
                    raise RuntimeError('Job process count exceeds its query buffer')
                ids = (c.c_size_t * count).from_buffer(raw, 8)
                break
            if c.get_last_error() != 234:  # ERROR_MORE_DATA
                raise c.WinError(c.get_last_error())
            capacity *= 2
        else:
            raise RuntimeError('Job process enumeration cap exceeded')
        result = {}
        for pid in list(ids):
            handle = k.OpenProcess(0x410, False, pid)  # QUERY_INFORMATION | VM_READ
            if not handle:
                if c.get_last_error() == 87:  # Process exited between snapshots.
                    continue
                raise c.WinError(c.get_last_error())
            try:
                code = w.DWORD()
                if not k.GetExitCodeProcess(handle, c.byref(code)):
                    raise c.WinError(c.get_last_error())
                if code.value != 259:
                    continue
                counters = self.Counters(); counters.cb = c.sizeof(counters)
                if not self.psapi.GetProcessMemoryInfo(handle, c.byref(counters), counters.cb):
                    if k.GetExitCodeProcess(handle, c.byref(code)) and code.value != 259:
                        continue
                    raise c.WinError(c.get_last_error())
                result[int(pid)] = {'pid': int(pid), 'state': 'running', 'rss_bytes': int(counters.WorkingSetSize)}
            finally:
                k.CloseHandle(handle)
        return result

    def soft_stop(self):
        # Windows has no portable SIGTERM for a hidden process tree. A stop file
        # allows cooperative exit; terminate the leader before the fixed Job kill.
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def hard_stop(self):
        if not self.kernel.TerminateJobObject(self.handle, 2):
            raise self.ctypes.WinError(self.ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle); self.handle = None


def _live(members):
    return {pid: item for pid, item in members.items() if item['state'] != 'Z'}


def _cleanup(process, tree, output, budget, reason):
    started = time.monotonic(); errors = []
    try:
        _atomic_json(output / 'stop_requested.json', {'schema_version': 1, 'reason': reason,
                                                     'execution_stopped_monotonic': started, 'budget_extension': False})
    except Exception as error:
        errors.append('stop marker: ' + str(error))
    try:
        tree.soft_stop()
    except Exception as error:
        errors.append('terminate: ' + str(error))
    soft_deadline = started + budget['terminate_grace_seconds']
    while time.monotonic() < soft_deadline:
        try:
            process.poll()
            if not _live(tree.members()) and process.poll() is not None:
                break
        except Exception as error:
            errors.append('cleanup query: ' + str(error)); break
        time.sleep(min(.05, max(0., soft_deadline - time.monotonic())))
    try:
        tree.hard_stop()
    except Exception as error:
        errors.append('kill: ' + str(error))
    kill_deadline = time.monotonic() + budget['kill_wait_seconds']
    members = {}
    while time.monotonic() < kill_deadline:
        try:
            process.poll(); members = tree.members()
            if not _live(members) and process.poll() is not None:
                break
        except Exception as error:
            errors.append('post-kill query: ' + str(error)); break
        time.sleep(min(.05, max(0., kill_deadline - time.monotonic())))
    verified = not _live(members) and process.poll() is not None and not errors
    return {'cleanup_verified': verified, 'cleanup_errors': errors,
            'remaining_running_pids': sorted(_live(members)),
            'remaining_zombie_pids': sorted(pid for pid, item in members.items() if item['state'] == 'Z'),
            'cleanup_seconds': time.monotonic() - started}


def supervise_worker(command, output, budget, *, cwd=None):
    """Launch once and return a sealed receipt; fail-closed stops never retry.

    output may be a pre-created fresh directory. Workers atomically replace
    heartbeat.json and write worker_finish.json before exit. The first case
    deadline starts at API entry, before startup/import/checkpoint loading.
    An earlier aggregate_started_monotonic includes outer validation/hashing.
    """
    entered = time.monotonic(); budget = _budget(budget, entered)
    if not isinstance(command, (tuple, list)) or not command or any(not isinstance(item, str) or not item for item in command):
        raise ValueError('Command must be a nonempty argument list; shells are unsupported')
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in _RESERVED):
        raise FileExistsError('Supervisor refuses existing worker/telemetry/receipt artifacts')
    nonce = uuid.uuid4().hex
    start = budget['aggregate_started_monotonic']; aggregate_deadline = start + budget['wall_time_seconds']
    case_index, case_started = 0, entered
    env = os.environ.copy()
    env.update(DIFFSHEG_SUPERVISOR_DIR=str(output), DIFFSHEG_SUPERVISOR_NONCE=nonce,
               DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC=repr(start),
               DIFFSHEG_SUPERVISOR_AGGREGATE_DEADLINE=repr(aggregate_deadline),
               DIFFSHEG_SUPERVISOR_FIRST_CASE_STARTED=repr(case_started))
    receipt = {'schema_version': 1, 'status': 'STOP_INCOMPLETE', 'completed': False, 'exit_code': None,
               'stop_reason': None, 'cleanup_verified': False, 'nonce': nonce, 'platform': os.name,
               'budget': budget, 'command_sha256': hashlib.sha256(json.dumps(list(command)).encode()).hexdigest(),
               'started_monotonic': start, 'supervisor_entered_monotonic': entered,
               'process_tree_peak_rss_bytes': 0, 'peak_reported_cuda_allocated_bytes': 0,
               'peak_reported_cuda_reserved_bytes': 0, 'peak_reported_cpu_gradient_storage_bytes': 0,
               'heartbeat_seq': 0, 'case_timings': [], 'finish_sha256': None, 'optimizer_updates': 0,
               'training_authorized': False, 'automatic_retries': 0, 'budget_extension': False,
               'resource_enforcement_scope': {
                   'wall': 'Parent deadline independent of worker/heartbeat; startup, loading, worker hashes and saves included',
                   'host_rss': 'Parent-polled sum of live owned process-tree RSS',
                   'cuda': 'Worker-reported current allocator telemetry plus worker allocator/cooperative limits; not hard physical VRAM',
                   'gradient_storage': 'Worker-reported tracked CPU gradient bytes; RSS remains an independent parent check',
                   'cleanup': 'Fixed bounded cleanup after execution stop; never extends successful compute budget'}}
    process, tree, last, last_digest, telemetry_pid = None, None, None, None, None
    stop = None
    try:
        if time.monotonic() >= aggregate_deadline:
            stop = 'AGGREGATE_WALL_DEADLINE_BEFORE_LAUNCH'
        else:
            with (output / 'worker.log').open('xb', buffering=0) as log:
                if os.name == 'nt':
                    tree = _WindowsJob()
                    process = subprocess.Popen(list(command), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | 4,
                                               shell=False)
                    tree.attach_and_resume(process)
                elif sys_platform_linux():
                    process = subprocess.Popen(list(command), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True, shell=False)
                    tree = _LinuxTree(process)
                else:
                    raise RuntimeError('Only Windows Job and Linux /proc supervisors are admitted')
                receipt['pid'] = process.pid
                while stop is None:
                    now = time.monotonic()
                    if now >= aggregate_deadline:
                        stop = 'AGGREGATE_WALL_DEADLINE'; break
                    if now - case_started >= budget['case_wall_time_seconds']:
                        stop = 'CASE_WALL_DEADLINE'; break
                    members = tree.members()
                    rss = sum(item['rss_bytes'] for item in _live(members).values())
                    receipt['process_tree_peak_rss_bytes'] = max(receipt['process_tree_peak_rss_bytes'], rss)
                    if rss > budget['host_rss_bytes']:
                        stop = 'PROCESS_TREE_RSS_CAP'; break
                    heartbeat_path = output / 'heartbeat.json'
                    try:
                        value, digest = _read_json(heartbeat_path, 8192)
                    except FileNotFoundError:
                        if last is not None:
                            stop = 'HEARTBEAT_DISAPPEARED'; break
                        if now - entered > budget['startup_grace_seconds']:
                            stop = 'HEARTBEAT_STARTUP_MISSING'; break
                    else:
                        # The Windows venv redirector is a leader that spawns the
                        # real Python worker. Bind its first telemetry PID only
                        # after independently observing it inside our owned Job
                        # or Linux tree; subsequent identity cannot change.
                        if telemetry_pid is None:
                            if not isinstance(value, dict) or set(value) != HEARTBEAT_KEYS:
                                raise ValueError('Heartbeat schema mismatch')
                            candidate = value.get('pid') if isinstance(value, dict) else None
                            if type(candidate) is not int or candidate not in _live(members):
                                raise ValueError('Heartbeat PID is not an observed live owned process')
                            telemetry_pid = candidate
                            receipt['telemetry_pid'] = candidate
                        value = _heartbeat(value, nonce=nonce, pid=telemetry_pid, now=time.monotonic(), entered=entered)
                        if last is None and value['case_id'] != budget['case_ids'][0]:
                            raise ValueError('First heartbeat did not declare the initial loading case')
                        if last is not None and (value['seq'] < last['seq'] or
                                (value['seq'] == last['seq'] and digest != last_digest)):
                            raise ValueError('Heartbeat sequence replay or mutation')
                        if last is not None and value['seq'] > last['seq'] and value['monotonic_seconds'] <= last['monotonic_seconds']:
                            raise ValueError('Heartbeat timestamp did not advance')
                        if value['case_id'] != budget['case_ids'][case_index]:
                            if case_index + 1 >= len(budget['case_ids']) or value['case_id'] != budget['case_ids'][case_index + 1]:
                                raise ValueError('Heartbeat case order/repeat differs from the frozen list')
                            receipt['case_timings'].append({'case_id': budget['case_ids'][case_index],
                                'started_monotonic': case_started, 'ended_monotonic': value['monotonic_seconds'],
                                'elapsed_seconds': value['monotonic_seconds'] - case_started})
                            case_index += 1; case_started = value['monotonic_seconds']
                        last, last_digest = value, digest
                        receipt['heartbeat_seq'] = value['seq']
                        for name in ('cuda_allocated_bytes', 'cuda_reserved_bytes', 'cpu_gradient_storage_bytes'):
                            key = 'peak_reported_' + name
                            receipt[key] = max(receipt[key], value[name])
                        if value['cuda_allocated_bytes'] > budget['cuda_allocated_bytes']:
                            stop = 'REPORTED_CUDA_ALLOCATED_CAP'; break
                        if value['cpu_gradient_storage_bytes'] > budget['cpu_gradient_storage_bytes']:
                            stop = 'REPORTED_CPU_GRADIENT_CAP'; break
                    if last is not None and time.monotonic() - last['monotonic_seconds'] > budget['heartbeat_timeout_seconds']:
                        stop = 'HEARTBEAT_STALE'; break
                    code = process.poll()
                    if code is not None:
                        receipt['exit_code'] = code
                        if code != 0:
                            stop = 'WORKER_EXIT_NONZERO'; break
                        if last is None:
                            stop = 'WORKER_EXIT_WITHOUT_HEARTBEAT'; break
                        try:
                            finish, finish_digest = _read_json(output / 'worker_finish.json', 16384)
                        except FileNotFoundError:
                            stop = 'WORKER_FINISH_MISSING'; break
                        if (not isinstance(finish, dict) or set(finish) != FINISH_KEYS
                                or type(finish['schema_version']) is not int or finish['schema_version'] != 1
                                or finish['nonce'] != nonce or type(finish['pid']) is not int or finish['pid'] != telemetry_pid
                                or finish['status'] != 'WORKER_COMPLETE_REQUIRES_REVIEW'
                                or finish['case_ids'] != budget['case_ids'] or case_index != len(budget['case_ids']) - 1
                                or type(finish['optimizer_updates']) is not int or finish['optimizer_updates'] != 0
                                or finish['training_authorized'] is not False or type(finish['heartbeat_seq']) is not int
                                or finish['heartbeat_seq'] != last['seq']):
                            raise ValueError('Worker finish identity/completion contract differs')
                        if _live(tree.members()):
                            stop = 'PROCESS_TREE_NOT_EXITED_WITH_WORKER'; break
                        now = time.monotonic()
                        if now >= aggregate_deadline or now - case_started >= budget['case_wall_time_seconds']:
                            stop = 'WALL_DEADLINE_DURING_FINISH_VALIDATION'; break
                        receipt['finish_sha256'] = finish_digest
                        receipt['case_timings'].append({'case_id': budget['case_ids'][case_index],
                            'started_monotonic': case_started, 'ended_monotonic': now, 'elapsed_seconds': now - case_started})
                        receipt.update(status='WORKER_COMPLETE_REQUIRES_REVIEW', completed=True, cleanup_verified=True)
                        break
                    remaining = min(aggregate_deadline - time.monotonic(),
                                    case_started + budget['case_wall_time_seconds'] - time.monotonic())
                    time.sleep(max(0., min(budget['poll_seconds'], remaining)))
    except Exception as error:
        stop = 'SUPERVISOR_ERROR_' + type(error).__name__
        receipt['error'] = str(error)
    finally:
        if stop is not None:
            receipt['stop_reason'] = stop
            receipt['execution_stopped_monotonic'] = time.monotonic()
            if process is not None and tree is not None:
                receipt.update(_cleanup(process, tree, output, budget, stop))
            elif process is not None:
                try:
                    process.kill(); process.wait(timeout=budget['kill_wait_seconds'])
                    receipt['cleanup_verified'] = True
                except Exception as error:
                    receipt['cleanup_errors'] = [str(error)]
            else:
                receipt['cleanup_verified'] = True
        if process is not None:
            receipt['exit_code'] = process.poll()
        if tree is not None:
            tree.close()  # Windows KILL_ON_JOB_CLOSE also contains cleanup failures.
        receipt['elapsed_seconds'] = time.monotonic() - start
        if receipt['completed'] and time.monotonic() >= aggregate_deadline:
            receipt.update(status='STOP_INCOMPLETE', completed=False, stop_reason='AGGREGATE_WALL_DEADLINE_DURING_PARENT_SEAL')
        _atomic_json(output / 'supervisor_receipt.json', receipt)
        # Receipt I/O also consumes the budget. An overrun can never be a PASS.
        sealed_elapsed = time.monotonic() - start
        if receipt['completed'] and (sealed_elapsed >= budget['wall_time_seconds'] or
                time.monotonic() - case_started >= budget['case_wall_time_seconds']):
            receipt.update(status='STOP_INCOMPLETE', completed=False, stop_reason='WALL_DEADLINE_DURING_PARENT_RECEIPT_SAVE',
                           elapsed_seconds=sealed_elapsed)
            _atomic_json(output / 'supervisor_receipt.json', receipt)
    return receipt


def sys_platform_linux():
    import sys
    return sys.platform.startswith('linux')
