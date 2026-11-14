"""E178 owned worker containment and CPU stop producers.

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
LOG_ROOT = 'logs/e179_development_sampling_cold200_20261011/cpu_rehearsals'
SCHEMA = 'development_sampling_owned_capture_v1'
WORKER_SCHEMA = 'development_sampling_owned_worker_identity_v1'
RESOURCE_SCHEMA = 'development_sampling_owned_resources_v1'
STOP_CAPS = dict(wall_seconds=2, rss_bytes=64 << 20, export_bytes=1 << 20,
                 poll_seconds=.01, cleanup_grace_seconds=2)
TARGET_CAPS = dict(wall_seconds=60, rss_bytes=1 << 30, export_bytes=1 << 20)
COST_CAPS = dict(wall_seconds=900, field_calls=200, cuda_allocated_bytes=2 << 30,
                 host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
POLL_SECONDS = .01
CLEANUP_SECONDS = 2
SEAL_RESERVE_BYTES = 64 << 10
MAX_METADATA_BYTES = 1 << 20
DEPENDENCIES = [
    dict(path='assets/development_condition_bank_supervisor_v1.py', bytes=19143,
         sha256='159ce480c01e8dac2b5512a71be6111638591f16e081e3354b1d17db9af3fbb4'),
    dict(path='utils/rollout_process_supervisor.py', bytes=34068,
         sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')]
ADMISSION_BINDING = dict(path='assets/development_sampling_admission_v2.py', bytes=40258,
    sha256='09216245cdd38a35a1dff7a982f97a6c3fdf546e7c29f1a722e7ec55af67ebeb')
RESERVED_ENV = {'DIFFSHEG_OWNER_NONCE', 'DIFFSHEG_OWNER_PID', 'DIFFSHEG_OWNER_CREATE_TIME',
    'DIFFSHEG_OWNER_STARTED_MONOTONIC', 'DIFFSHEG_OWNER_START_EPOCH',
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
    path = Path(path)
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size <= maximum, 'Bounded regular metadata')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate metadata key')
            result[key] = value
        return result
    def bad(value):
        raise StopProbeError('Nonfinite metadata')
    def floating(value):
        result = float(value)
        require(math.isfinite(result), 'Nonfinite metadata')
        return result
    def integer(value):
        require(len(value.lstrip('-')) <= 20, 'Unbounded metadata integer')
        return int(value)
    return json.loads(path.read_bytes(), object_pairs_hook=pairs, parse_constant=bad,
                      parse_float=floating, parse_int=integer)


def _encoded_bytes(output):
    total = count = 0
    for path in Path(output).rglob('*'):
        info = path.lstat()
        require(not stat.S_ISLNK(info.st_mode), 'Output symlink rejected')
        if stat.S_ISDIR(info.st_mode):
            continue
        require(stat.S_ISREG(info.st_mode), 'Output special file rejected')
        count += 1
        require(count <= 256, 'Output artifact count cap')
        total += info.st_size
    return total


def worker_environment(owner, nonce, started, start_epoch, output, caps, worker_env=None, *, cpu_only=True):
    require(type(cpu_only) is bool and type(nonce) is str and re.fullmatch('[0-9a-f]{32}', nonce),
            'Typed CPU mode and ownership nonce')
    require(type(owner) is dict and set(owner) == {'pid', 'create_time'}, 'Exact owner identity')
    _integer(owner['pid'], 1); _number(owner['create_time'], 1)
    worker_env = {} if worker_env is None else worker_env
    require(type(worker_env) is dict and all(type(k) is str and type(v) is str for k, v in worker_env.items()),
            'Explicit string environment overrides')
    require(not RESERVED_ENV.intersection(worker_env), 'Caller cannot replace ownership fields')
    require(not any('\0' in k or '=' in k or '\0' in v for k, v in worker_env.items()), 'Valid environment strings')
    if cpu_only:
        require('CUDA_VISIBLE_DEVICES' not in worker_env or worker_env['CUDA_VISIBLE_DEVICES'] == '',
                'CPU-only caller cannot expose GPU')
    env = os.environ.copy()
    env.update(worker_env)
    env.update(DIFFSHEG_OWNER_NONCE=nonce, DIFFSHEG_OWNER_PID=str(owner['pid']),
        DIFFSHEG_OWNER_CREATE_TIME=repr(owner['create_time']),
        DIFFSHEG_OWNER_STARTED_MONOTONIC=repr(started), DIFFSHEG_OWNER_START_EPOCH=repr(start_epoch),
        DIFFSHEG_OWNER_WORKER_START_EPOCH=repr(time.time()),
        DIFFSHEG_OWNER_CAPS_JSON=canonical(caps), DIFFSHEG_OWNER_WALL_SECONDS=repr(caps['wall_seconds']),
        DIFFSHEG_OWNER_OUTPUT_DIR=str(output))
    if cpu_only:
        env['CUDA_VISIBLE_DEVICES'] = ''
    return env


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


def check_resources(value, owner, worker, nonce, caps):
    require(type(value) is dict and set(value) == {'schema','nonce','owner_pid','worker_pid','field_calls',
        'cuda_allocated_bytes','cuda_reserved_bytes'}, 'Exact worker budget telemetry')
    require(value['schema'] == RESOURCE_SCHEMA and value['nonce'] == nonce
            and type(value['owner_pid']) is int and value['owner_pid'] == owner['pid']
            and type(value['worker_pid']) is int and value['worker_pid'] == worker['pid'],
            'Resource telemetry belongs to observed worker')
    for key in ('field_calls','cuda_allocated_bytes','cuda_reserved_bytes'):
        _integer(value[key])
    require(value['cuda_reserved_bytes'] >= value['cuda_allocated_bytes'], 'CUDA reserved/allocated join')
    if value['field_calls'] > caps['field_calls']:
        return 'FIELD_CALL_LIMIT'
    if value['cuda_allocated_bytes'] > caps['cuda_allocated_bytes']:
        return 'CUDA_ALLOCATED_LIMIT'
    return None


def stop_reason(now, started, rss, encoded, caps):
    _number(now); _number(started); _integer(rss); _integer(encoded)
    require(now >= started, 'Monotonic clock must not move backwards')
    if now - started >= caps['wall_seconds']:
        return 'WALL_DEADLINE'
    if rss > caps.get('rss_bytes', caps.get('host_rss_bytes')):
        return 'OWNED_RSS_LIMIT'
    export = caps.get('export_bytes', caps.get('raw_export_bytes'))
    if encoded > export - SEAL_RESERVE_BYTES:
        return 'ENCODED_EXPORT_LIMIT'
    return None


def _cleanup(process, job, ledger, leader_pid, username, helpers, *, clock=time.monotonic, sleep=time.sleep, started=None):
    """One fixed 2-second cleanup grace; exact PID/ctime signalling only."""
    start = clock() if started is None else started
    deadline = start + CLEANUP_SECONDS
    errors = []
    live = zombies = []
    count = 0
    def observe():
        nonlocal live, zombies, count
        if process is not None:
            process.poll()
        live, zombies, _, count = helpers._tree_members(job, leader_pid, ledger, username)
        return not live and not zombies and count == 0
    try:
        empty = observe()
    except BaseException as error:
        errors.append('initial cleanup observation: '+repr(error)); empty = False
        live = list(ledger.values())
    for action, grace in [('terminate', .15), ('kill', CLEANUP_SECONDS)]:
        if empty or clock() >= deadline:
            break
        for identity in sorted(live, key=lambda row: row['create_time'], reverse=True):
            try:
                helpers._signal_identity(identity, action)
            except helpers.psutil.NoSuchProcess:
                pass
            except BaseException as error:
                errors.append(action+': '+repr(error))
        if action == 'kill' and job is not None:
            try:
                job.hard_stop()
            except BaseException as error:
                errors.append('owned Job hard stop: '+repr(error))
        stage_deadline = min(deadline, clock()+grace)
        while clock() < stage_deadline:
            try:
                empty = observe()
            except BaseException as error:
                errors.append('cleanup observation: '+repr(error)); break
            if empty:
                break
            sleep(min(POLL_SECONDS, max(0., stage_deadline-clock())))
    try:
        empty = observe()
    except BaseException as error:
        errors.append('final cleanup observation: '+repr(error))
        live, zombies, count = list(ledger.values()), [], -1
        empty = False
    if job is not None:
        try:
            require(not job.members(), 'Native Job empty before close')
        except BaseException as error:
            errors.append('Job final membership: '+repr(error)); empty = False
        finally:
            try:
                job.close()  # KILL_ON_JOB_CLOSE still contains only this owned Job.
            except BaseException as error:
                errors.append('Job close: '+repr(error)); empty = False
    elapsed = clock()-start
    return dict(cleanup_verified=empty and not errors and elapsed <= CLEANUP_SECONDS,
        remaining_running=[dict(pid=r['pid'],create_time=r['create_time']) for r in live],
        remaining_zombie=[dict(pid=r['pid'],create_time=r['create_time']) for r in zombies],
        native_owned_members_after_cleanup=count, cleanup_errors=errors), elapsed


def _write_exclusive(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    with Path(path).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return len(raw)


def _seal_capture(capture, output, name):
    before = _encoded_bytes(output)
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
    with (output/name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    require(_encoded_bytes(output) == expected, 'Encoded export exact after exclusive seal')
    return capture


def supervise_owned_worker(command, output_dir, *, caps, worker_env=None, cpu_only=True,
                           fixture_only=False, capture_name='owned_capture.json', metadata=None):
    """Run one explicit argv once, contain it natively, and retain terminal proof.

    The clock starts before dependency checks/import/launch. This parent polls
    process-tree RSS and exports; CUDA/call telemetry comes from the bound worker
    and supplements that worker's own per-call checks. It is not an OS RSS limit.
    No completed GPU evidence is claimed by this generic receipt.
    """
    started, start_epoch = time.monotonic(), time.time()
    caps = validate_caps(caps)
    require(type(command) in (list, tuple) and command and all(type(x) is str and x and '\0' not in x for x in command),
            'Explicit nonempty argv; no shell')
    require(type(cpu_only) is bool and type(fixture_only) is bool, 'Typed execution scope')
    require(metadata is None or type(metadata) is dict, 'Capture metadata dictionary')
    output = _plain(output_dir)
    require(output.is_relative_to(ROOT/'logs') and output.parent.is_dir(), 'Existing logs parent required')
    if output.exists():
        require(output.is_dir() and not any(output.iterdir()), 'Fresh empty owned output directory')
    else:
        output.mkdir(exist_ok=False)
    sources = verify_dependencies()
    sources += [binding(Path(__file__).resolve())]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    helpers = importlib.import_module('assets.development_condition_bank_supervisor_v1')
    psutil = helpers.psutil
    owner = helpers._identity(psutil.Process(os.getpid()))
    username = psutil.Process(os.getpid()).username()
    nonce = uuid.uuid4().hex
    env = worker_environment(owner, nonce, started, start_epoch, output, caps, worker_env, cpu_only=cpu_only)
    process = job = None
    leader_pid = None
    ledger = {}
    worker = None
    reason = None
    error = None
    peak = 0
    resources = None
    completed = False
    stop_at = started
    stdout_path, stderr_path = output/'worker_stdout.log', output/'worker_stderr.log'
    try:
        with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
            if os.name == 'nt':
                job = importlib.import_module('utils.rollout_process_supervisor')._WindowsJob()
            else:
                require(sys.platform.startswith('linux'), 'Native Windows Job/Linux session only')
            require(time.monotonic()-started < caps['wall_seconds'], 'Wall budget exhausted before launch')
            options = {'creationflags': 0x08000000 | 0x00000004} if os.name == 'nt' else {'start_new_session': True}
            process = subprocess.Popen(list(command), shell=False, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, env=env, **options)
            leader_pid = process.pid
            identity = helpers._identity(psutil.Process(leader_pid))
            ledger[leader_pid] = identity
            if job is not None:
                job.attach_and_resume(process)
            while True:
                code = process.poll()
                live, zombies, rss, native_count = helpers._tree_members(job, leader_pid, ledger, username)
                peak = max(peak, rss)
                if worker is None:
                    worker = _claim_from_stdout(stdout_path, owner, nonce, ledger)
                else:
                    require(_claim_from_stdout(stdout_path, owner, nonce, ledger) == worker, 'Worker custody header changed')
                encoded = _encoded_bytes(output)
                resource_path = output/'worker_resources.json'
                if caps == COST_CAPS and resource_path.exists():
                    require(worker is not None, 'Budget telemetry cannot precede custody observation')
                    candidate = _strict_load(resource_path, 4096)
                    if resources is not None:
                        require(candidate['field_calls'] >= resources['field_calls'], 'Field call ledger cannot decrease')
                    resources = candidate
                    reason = check_resources(candidate, owner, worker, nonce, caps)
                now = time.monotonic()
                reason = reason or stop_reason(now, started, rss, encoded, caps)
                if reason:
                    stop_at = now
                    break
                if code is not None:
                    stop_at = now
                    if code != 0:
                        reason = 'WORKER_NONZERO_EXIT'
                    elif worker is None:
                        reason = 'MISSING_ACTUAL_WORKER_CUSTODY'
                    elif live or zombies or native_count:
                        reason = 'LEADER_EXITED_WITH_OWNED_DESCENDANTS'
                    elif caps == COST_CAPS and resources is None:
                        reason = 'MISSING_FINAL_RESOURCE_TELEMETRY'
                    else:
                        completed = True
                    break
                time.sleep(min(POLL_SECONDS, max(0., started+caps['wall_seconds']-time.monotonic())))
    except BaseException as exception:
        error = repr(exception)
        reason = reason or 'SUPERVISION_OR_WORKER_LAUNCH_ERROR'
        stop_at = time.monotonic()
    finally:
        if reason:
            try:
                _write_exclusive(output/'stop_requested.json', dict(schema='development_sampling_owned_stop_requested_v1',
                    nonce=nonce, owner_pid=owner['pid'], reason=reason, execution_stopped_monotonic=stop_at,
                    automatic_retries=0, budget_extension=False))
            except BaseException as exception:
                error = (error+'; ' if error else '')+'stop marker: '+repr(exception)
        cleanup, cleanup_elapsed = _cleanup(process, job, ledger, leader_pid, username, helpers, started=stop_at)
    if not cleanup['cleanup_verified'] or error:
        completed = False
        reason = reason or 'OWNED_CLEANUP_UNVERIFIED'
    # A worker identity is never silently replaced by the launcher on failure.
    # Null worker is retained as inadmissible history rather than a false proof.
    execution_elapsed = stop_at-started
    elapsed = execution_elapsed+cleanup_elapsed
    receipt = dict(nonce=nonce, owner=owner, worker=worker,
        owned_identities=[dict(pid=row['pid'],create_time=row['create_time']) for row in ledger.values()],
        platform='windows' if os.name == 'nt' else 'linux',
        native_containment='WINDOWS_JOB' if os.name == 'nt' else 'LINUX_SESSION',
        **cleanup, completed=completed, worker_returncode=process.poll() if process is not None else None,
        stop_reason=reason, started_monotonic=started, elapsed_seconds=elapsed,
        execution_elapsed_seconds=execution_elapsed, cleanup_elapsed_seconds=cleanup_elapsed,
        resource_caps=caps, observed_worker_tree_peak_rss_bytes=peak,
        aggregate_encoded_bytes=0, automatic_retries=0, budget_extension=False)
    raw_logs = [binding(path) for path in (stdout_path, stderr_path) if path.is_file()]
    artifacts = [binding(path) for path in sorted(output.rglob('*')) if path.is_file()
                 and path not in (stdout_path, stderr_path)]
    captured_metadata = copy.deepcopy(metadata or {})
    if 'stop_kind' in captured_metadata:
        requested_kind = captured_metadata['stop_kind']
        expected_reason = 'WALL_DEADLINE' if requested_kind == 'wall' else 'OWNED_RSS_LIMIT'
        observed = reason == expected_reason and peak > 0 and worker is not None
        captured_metadata['observations'] = dict(cpu_only=cpu_only,model_calls=0,cuda_calls=0,
            arrays_decoded=False,trigger_observed=bool(observed))
    capture = dict(schema=SCHEMA, fixture_only=fixture_only, cpu_only=cpu_only,
        issued_utc=utc(time.time()), nonce=nonce, supervisor=receipt, raw_log_bindings=raw_logs,
        worker_artifact_bindings=artifacts, source_bindings=sources, command=list(command),
        command_sha256=hashlib.sha256(canonical(list(command)).encode('utf8')).hexdigest(),
        launch_count=int(process is not None), automatic_retries=0, budget_extension=False,
        source_unchanged=sources == [binding(ROOT/row['path']) for row in sources],
        supervision_error=error, worker_resources=resources, metadata=captured_metadata,
        arrays_decoded=False, model_calls=0 if cpu_only else None, cuda_calls=0 if cpu_only else None,
        gpu_evidence_admitted=False, sampling_dispatched=False, training_authorized=False)
    require(capture['source_unchanged'], 'Bound supervisor/helper source changed during owned run')
    return _seal_capture(capture, output, capture_name)


def validate_cpu_stop_capture(capture, kind):
    require(kind in ('wall', 'rss'), 'Declared CPU stop kind')
    receipt = capture['supervisor']
    reason = 'WALL_DEADLINE' if kind == 'wall' else 'OWNED_RSS_LIMIT'
    require(capture['fixture_only'] is True and capture['cpu_only'] is True
            and capture['metadata'].get('cpu_rehearsal_only') is True, 'CPU rehearsal scope')
    require(capture['supervision_error'] is None and capture['source_unchanged'] is True,
            'Owned observation has no source/supervision error')
    require(receipt['worker'] is not None and receipt['completed'] is False
            and receipt['stop_reason'] == reason and receipt['cleanup_verified'] is True,
            'Expected observed owned stop and verified cleanup')
    require(capture['metadata']['observations']['trigger_observed'] is True, 'Observed trigger required')
    require(receipt['elapsed_seconds'] <= 4.01 and receipt['cleanup_elapsed_seconds'] <= 2,
            'Predeclared stop/cleanup deadline')
    if kind == 'wall':
        require(2 <= receipt['execution_elapsed_seconds'] <= 2.01
                and 0 < receipt['observed_worker_tree_peak_rss_bytes'] <= STOP_CAPS['rss_bytes'],
                'Actual wall stop within unchanged polling tolerance')
    else:
        require(receipt['execution_elapsed_seconds'] < 2
                and receipt['observed_worker_tree_peak_rss_bytes'] > STOP_CAPS['rss_bytes'],
                'Actual owned RSS trigger precedes wall deadline')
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
    return importlib.import_module('assets.development_sampling_admission_v2')


def validate_target_seed(target, context, *, root=ROOT, now_epoch=None):
    """Validate real current target metadata/capture before a bound CPU stop."""
    admission = _admission()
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
    require(target['supervisor']['elapsed_seconds'] < 60
            and target['supervisor']['observed_worker_tree_peak_rss_bytes'] <= 1 << 30, 'Target bounded completion')
    admission.keys(target['observations'], ('actual_device_query','model_calls','checkpoint_read','archive_read'),
                   'Exact target query observations')
    require(admission.exact(target['observations'],dict(actual_device_query=True,model_calls=0,
            checkpoint_read=False,archive_read=False)), 'Real device query excludes model material')
    admission.binding_shape(target['producer'], expected_path=admission.PRODUCERS['target'], maximum=MAX_METADATA_BYTES)
    admission.binding_shape(target['raw_capture'], expected_path=admission.PROOF_ROOT+'/target_capture.json',
                            maximum=MAX_METADATA_BYTES)
    for row in (target['producer'], target['raw_capture']):
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES)
    # These are source-code bytes, never the bank/checkpoint/encoder material.
    for row in context['source_bindings'].values():
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES)
    capture = admission.strict_json(admission.confined(target['raw_capture']['path'], root))
    expected = {key:value for key,value in target.items() if key != 'raw_capture'}
    expected['schema'] = 'development_sampling_admission_raw_capture_v1'
    require(admission.exact(capture, expected), 'Inherited target raw capture exact join')
    target_module = importlib.import_module('assets.probe_development_sampling_target_v2')
    host_id, boot_id = target_module.current_host_boot_identity()
    require(host_id == target['identity']['host_id'] and boot_id == target['identity']['boot_id'],
            'Inherited target must be current local host and boot')
    for row in (target['producer'], target['raw_capture']):
        admission.verify_binding(row, root, maximum=MAX_METADATA_BYTES)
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


def publish_stop_pair(raw_path, proof_path, raw_bytes, proof_bytes, *, post_raw_validate, post_validate):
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
    except BaseException:
        for path,identity in reversed(created):
            _revoke_created_publication(path,identity)
        raise


def run_stop_proof(kind, target, context, output_dir, *, root=ROOT):
    """Explicit CPU-only stop bound to a validated current GPU target identity.

    A CPU rehearsal never calls this path. This function publishes the canonical
    raw capture and proof only after actual stop/cleanup and target freshness
    pass. The target's device identity is inherited; this CPU job never queries
    Torch or opens model/array material.
    """
    require(kind in ('wall', 'rss'), 'Only declared production stop kinds')
    admission = _admission()
    _, expires = validate_target_seed(target, context, root=root)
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
    validate_target_seed(target,context,root=root)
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
    raw['schema'] = 'development_sampling_admission_raw_capture_v1'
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
        validate_target_seed(target,context,root=root)
        require(time.time() < expires, 'Target expired during stop publication')
        require(time.monotonic()-capture['supervisor']['started_monotonic'] <= 4.01,
                'Stop plus cleanup/publication exceeds unchanged aggregate cap')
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
    publish_stop_pair(raw_path,proof_path,raw_bytes,proof_bytes,
                      post_raw_validate=post_raw_validate,post_validate=post_validate)
    return record


def _cpu_worker(kind):
    require(kind in ('wall','rss') and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Owned CPU worker only')
    nonce = os.environ.get('DIFFSHEG_OWNER_NONCE','')
    require(re.fullmatch('[0-9a-f]{32}',nonce), 'Owned worker nonce environment')
    owner_pid = int(os.environ['DIFFSHEG_OWNER_PID'])
    require(owner_pid > 0 and owner_pid != os.getpid(), 'Owned worker parent identity')
    require(canonical(json.loads(os.environ['DIFFSHEG_OWNER_CAPS_JSON'])) == canonical(STOP_CAPS),
            'Fixed CPU stop worker caps')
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
        request = admission.validate_request(admission.strict_json(admission.confined(args.request)))
        target = admission.strict_json(admission.confined(args.target_proof))
        output = ROOT/args.output if not Path(args.output).is_absolute() else Path(args.output)
        record = run_stop_proof(args.production_stop,target,request['context'],output)
        print(canonical(dict(status='CURRENT_CPU_STOP_PROOF_REQUIRES_INDEPENDENT_REVIEW',
            fixture_only=False,kind=record['kind'],proof=admission.metadata_binding(admission.PROOF_PATHS[record['kind']],ROOT),
            gpu_evidence_admitted=False,sampling_dispatched=False)))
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
        execution_elapsed_seconds=capture['supervisor']['execution_elapsed_seconds'],
        cleanup_elapsed_seconds=capture['supervisor']['cleanup_elapsed_seconds'],
        owned_tree_peak_rss_bytes=capture['supervisor']['observed_worker_tree_peak_rss_bytes'],
        gpu_evidence_admitted=False,model_calls=0,cuda_calls=0)))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (StopProbeError,OSError,KeyError,TypeError,ValueError,RecursionError) as error:
        print(canonical(dict(status='NOT_ADMITTED',error=str(error),automatic_retries=0,
            gpu_evidence_admitted=False)),file=sys.stderr)
        raise SystemExit(2)
