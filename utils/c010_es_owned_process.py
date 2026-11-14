"""Owned Windows job/process and absolute budget primitives; no model imports.

Generic lifecycle code is testable with harmless child processes. Nothing here
enables the frozen ES protocol or starts a worker by importing this module.
"""
from dataclasses import dataclass, asdict
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Identity:
    pid: int
    created: int  # exact Windows FILETIME ticks, never rounded epoch floats

    @classmethod
    def observe(cls, pid):
        require(os.name == 'nt' and type(pid) is int and pid > 0, 'Windows positive process identity')
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.GetProcessTimes.argtypes = [wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle: raise OSError(ctypes.get_last_error(), 'Cannot open process identity')
        try:
            values = [wintypes.FILETIME() for _ in range(4)]
            if not api.GetProcessTimes(handle, *(ctypes.byref(v) for v in values)):
                raise OSError(ctypes.get_last_error(), 'Cannot read process FILETIME')
            return cls(pid, (int(values[0].dwHighDateTime)<<32)|int(values[0].dwLowDateTime))
        finally:
            api.CloseHandle(handle)

    def alive(self):
        import psutil
        try:
            return self.observe(self.pid).created == self.created and psutil.Process(self.pid).is_running()
        except (psutil.NoSuchProcess, OSError):
            return False


class WindowsJob:
    """Kill/query only kernel-owned members, including orphaned descendants."""
    def __init__(self, name, *, open_existing=False):
        require(os.name == 'nt', 'Windows Job Object required')
        require(type(name) is str and name.startswith('Local\\C010ES_')
                and len(name) == len('Local\\C010ES_')+48
                and all(c in '0123456789abcdef' for c in name[-48:]), 'Unique bounded job name')
        self.name, self.handle = name, None
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.api.CreateJobObjectW.restype = wintypes.HANDLE
        self.api.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        self.api.OpenJobObjectW.restype = wintypes.HANDLE
        self.api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.api.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                       wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        self.api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.api.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        if open_existing:
            self.handle = self.api.OpenJobObjectW(0x0004 | 0x0008, False, name)  # query/terminate
        else:
            self.handle = self.api.CreateJobObjectW(None, name)
            error = ctypes.get_last_error()
            if self.handle and error == 183:
                self.close()
                raise ValueError('Job already exists; no attempt reuse')
        require(bool(self.handle), 'Cannot create/open owned job: '+str(ctypes.get_last_error()))
        if not open_existing:
            class Basic(ctypes.Structure):
                _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in ('ReadOperationCount','WriteOperationCount',
                    'OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
            class Extended(ctypes.Structure):
                _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', IO), ('ProcessMemoryLimit', ctypes.c_size_t),
                    ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t),
                    ('PeakJobMemoryUsed', ctypes.c_size_t)]
            limits = Extended()
            limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                self.close()
                raise OSError(ctypes.get_last_error(), 'Cannot set kill-on-close')

    def attach(self, child):
        require(child.poll() is None, 'Child exited before job assignment')
        require(bool(self.api.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(child._handle)))),
                'Assign owned worker to job failed: '+str(ctypes.get_last_error()))
        require(child.pid in self.members(), 'Kernel job assignment not observed')

    def members(self):
        for count in (16, 128, 1024, 8192):
            class List(ctypes.Structure):
                _fields_ = [('assigned', wintypes.DWORD), ('listed', wintypes.DWORD),
                            ('pids', ctypes.c_size_t*count)]
            value, returned = List(), wintypes.DWORD()
            ok = self.api.QueryInformationJobObject(self.handle, 3, ctypes.byref(value), ctypes.sizeof(value), ctypes.byref(returned))
            if ok:
                require(value.listed <= count, 'Job process list overflow')
                return {int(value.pids[i]) for i in range(value.listed)}
            require(ctypes.get_last_error() == 234, 'Cannot query owned job members')
        raise ValueError('Owned job process count exceeded bounded query')

    def terminate(self):
        require(bool(self.api.TerminateJobObject(self.handle, 97)), 'Owned job termination failed')

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def output_sizes(folder):
    """No symlink/junction traversal. Count only the explicitly owned root."""
    original = Path(folder)
    require(not (getattr(original.lstat(), 'st_file_attributes', 0) & 0x400) and not original.is_symlink(),
            'Owned output root cannot be a reparse point')
    root = original.resolve(strict=True)
    total = logs = 0
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs+files:
            p = Path(base)/name
            s = p.lstat()
            require(not (getattr(s, 'st_file_attributes', 0) & 0x400) and not p.is_symlink(),
                    'Reparse point in owned outputs')
            require(p.resolve().is_relative_to(root), 'Output escaped owned attempt')
            if name in files:
                total += s.st_size
                if p.suffix in ('.txt', '.jsonl'):
                    logs += s.st_size
    return total, logs


def bounded_json(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf8')
    require(len(raw) <= 8 << 20, 'Bounded JSON output')
    path = Path(path)
    require(not path.exists(), 'Exclusive JSON output already exists')
    partial = path.with_name(path.name+'.partial_'+os.urandom(8).hex())
    try:
        with partial.open('xb') as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        if os.name == 'nt':
            os.rename(partial, path)  # atomic and fails on an existing Windows destination
        else:
            os.link(partial, path); partial.unlink()  # exclusive publication
    finally:
        if partial.exists(): partial.unlink()


def file_binding(path):
    p = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def make_token(folder, plan, *, clock=time.monotonic):
    now = clock()
    require(math.isfinite(now), 'Finite absolute monotonic start')
    nonce = os.urandom(24).hex()
    return dict(schema='c010_es_owned_attempt_v1', protocol_sha256=plan['protocol_sha256'],
        nonce=nonce, job_name='Local\\C010ES_'+nonce, owner=asdict(Identity.observe(os.getpid())),
        output_dir=str(Path(folder).resolve(strict=True)), start=now,
        worker_deadline=now+plan['limits']['worker_seconds'],
        watchdog_deadline=now+plan['limits']['watchdog_seconds'],
        owner_deadline=now+plan['limits']['owner_seconds'], limits=plan['limits'])


def python_command(script, args, *, venv_root):
    """Direct base interpreter avoids the Windows virtualenv redirector PID.

    -S avoids base-site execution. Add exactly the selected venv site and its
    normal .pth setup, preserving dependency resolution without a launcher child.
    This prepares argv only, and does not start a process.
    """
    base = Path(getattr(sys, '_base_executable', sys.executable)).resolve(strict=True)
    venv = Path(venv_root).resolve(strict=True)
    packages = venv/'Lib/site-packages'
    require(packages.is_dir(), 'Explicit Windows venv site-packages required')
    script = str(Path(script).resolve(strict=True))
    bootstrap = ('import sys,site,runpy;'
        'sys.prefix='+repr(str(venv))+';sys.exec_prefix=sys.prefix;'
        'site.addsitedir('+repr(str(packages))+');'
        'sys.argv='+repr([script]+list(args))+';'
        'runpy.run_path('+repr(script)+',run_name="__main__")')
    return [str(base), '-S', '-B', '-X', 'utf8', '-c', bootstrap]


def await_release(token_path, token_sha, stage, *, clock=time.monotonic, sleep=time.sleep):
    """Bootstrap only; no data/model access before assignment+owner handshake."""
    raw = Path(token_path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == token_sha and len(raw) < 65536, 'Bound owner token required')
    token = json.loads(raw)
    require(stage in ('worker', 'scorer'), 'Known owned stage')
    root = Path(token['output_dir']).resolve(strict=True)
    require(Path(token_path).resolve() == root/'owner_token_v1.json', 'Token must be inside own attempt')
    owner = Identity(**token['owner'])
    require(owner.alive() and clock() < token['worker_deadline'], 'Owner absent/expired before release')
    own = Identity.observe(os.getpid())
    import psutil
    require(owner.pid in [p.pid for p in psutil.Process().parents()], 'Original owner ancestry required')
    path = root/(stage+'_release_v1.json')
    while not path.exists():
        require(owner.alive() and clock() < token['worker_deadline'] and not (root/'STOP').exists(),
                'Unreleased child cancelled/deadline/owner gone')
        sleep(.05)
    release = json.loads(path.read_text('utf8'))
    expected_release = dict(nonce=token['nonce'], stage=stage, child=asdict(own), owner=token['owner'])
    if release != expected_release:
        bounded_json(root/(stage+'_identity_mismatch_v1.json'), dict(recorded=release, observed=expected_release))
        raise ValueError('Child release identity/nonce mismatch')
    job = WindowsJob(token['job_name'], open_existing=True)
    try:
        require(own.pid in job.members(), 'Released child not in kernel job')
    finally:
        job.close()
    return token


class ResourceGuard:
    """GPU worker calls check_local; owner/watchdog query whole-job identities."""
    def __init__(self, token, job, *, clock=time.monotonic):
        self.token, self.job, self.clock = token, job, clock
        self.known, self.peak_RSS = {}, 0

    def sample(self, deadline_kind='watchdog_deadline'):
        import psutil
        require(Identity(**self.token['owner']).alive(), 'Original owner no longer alive')
        require(self.clock() < self.token[deadline_kind], 'Absolute owned deadline')
        root = Path(self.token['output_dir'])
        require(not (root/'STOP').exists(), 'Owned stop marker')
        members = self.job.members()
        rss = 0
        for pid in members:
            try:
                identity = Identity.observe(pid)
                # PID reuse is legal only if kernel says the new process is also
                # owned; retain each distinct identity for final accounting.
                self.known[(pid, identity.created)] = identity
                rss += psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:
                continue
            except OSError:
                # The kernel snapshot may contain a process that just exited;
                # access failures for a STILL-owned live member remain fatal.
                require(pid not in self.job.members(), 'Cannot inspect a live owned process')
        self.peak_RSS = max(self.peak_RSS, rss)
        require(rss <= self.token['limits']['worker_RSS_bytes'], 'Whole owned job RSS cap')
        total, logs = output_sizes(root)
        require(total <= self.token['limits']['output_bytes'] and logs <= self.token['limits']['log_bytes'],
                'Owned output/log cap')
        return dict(pids=sorted(members), RSS_bytes=rss, output_bytes=total, log_bytes=logs)


def supervise_stage(command, stage, token, token_path, job, *, cwd, guard, clock=time.monotonic, sleep=time.sleep):
    """No shell, hidden child, handshake after Job assignment. No retry path."""
    require(stage in ('worker', 'scorer') and job.members() == set(), 'Prior owned stage must be empty')
    root = Path(token['output_dir'])
    guard.sample('worker_deadline')
    child = None
    failure = None
    identity = None
    try:
        with (root/(stage+'_stdout.txt')).open('x', encoding='utf8') as out, \
                (root/(stage+'_stderr.txt')).open('x', encoding='utf8') as err:
            child = subprocess.Popen(command, cwd=cwd, shell=False, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                         OMP_NUM_THREADS='4', MKL_NUM_THREADS='4'))
            identity = Identity.observe(child.pid)
            # Child bootstrap waits and cannot load data before this assignment.
            job.attach(child)
            bounded_json(root/(stage+'_release_v1.json'), dict(nonce=token['nonce'], stage=stage,
                child=asdict(identity), owner=token['owner']))
            while child.poll() is None:
                guard.sample()
                sleep(.1)
            require(child.returncode == 0, 'Owned '+stage+' exited with '+str(child.returncode))
            require(job.members() == set(), 'Owned root exited but descendants remain')
            guard.sample()
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc))
        if job.members():
            job.terminate()
        # If assignment failed, Popen still owns the exact original process
        # handle. Do not kill a PID retrieved from an untrusted file/list.
        if child is not None and child.poll() is None:
            child.kill()
        raise
    finally:
        if child is not None:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                failure = failure or dict(type='CleanupTimeout', message='Owned child not reaped')
        bounded_json(root/(stage+'_owner_receipt_v1.json'), dict(stage=stage, failure=failure,
            child=None if identity is None else asdict(identity), return_code=None if child is None else child.poll(),
            kernel_job_remaining=sorted(job.members()), peak_job_RSS_bytes=guard.peak_RSS,
            elapsed_from_original_owner=clock()-token['start'], automatic_retry=False))


def watchdog(token_path, token_sha, *, clock=time.monotonic, sleep=time.sleep):
    raw = Path(token_path).read_bytes()
    require(len(raw) < 65536 and hashlib.sha256(raw).hexdigest() == token_sha, 'Bound watchdog token')
    token = json.loads(raw)
    require(Identity(**token['owner']).alive(), 'Original watchdog owner required')
    import psutil
    require(token['owner']['pid'] in [p.pid for p in psutil.Process().parents()], 'Watchdog owner ancestry')
    job = WindowsJob(token['job_name'], open_existing=True)
    reason = None
    try:
        root = Path(token['output_dir'])
        while True:
            # Failure outranks DONE: a stale/malformed marker never extends time.
            if not Identity(**token['owner']).alive():
                reason = 'OWNER_GONE'; break
            if clock() >= token['watchdog_deadline']:
                reason = 'ABSOLUTE_WATCHDOG_DEADLINE'; break
            if (root/'STOP').exists():
                reason = 'STOP_MARKER'; break
            if (root/'OWNER_FINISHED').exists() and not job.members():
                break
            sleep(.1)
        if reason:
            job.terminate()
    finally:
        job.close()
    return dict(reason=reason, owner_identity=token['owner'], used_original_absolute_deadline=True)
