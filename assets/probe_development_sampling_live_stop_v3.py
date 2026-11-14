"""Short real CPU wall/RSS stops. Default/unknown arguments do no file I/O.

These tighter diagnostic thresholds do not issue any GPU proof or capability.
The immutable original 900-second owner includes launch, stop and cleanup.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e192_live_monitor_stop_20261011_v3'
SOURCE = 'assets/probe_development_sampling_live_stop_v3.py'
CASES = {'wall': {'wall_seconds': 2},
         'rss': {'wall_seconds': 8, 'host_rss_bytes': 64 << 20}}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def raw_binding(path):
    path = Path(path)
    before = path.stat(); raw = path.read_bytes(); after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Stable file')
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def load_json(path):
    raw = Path(path).read_bytes()
    require(len(raw) <= 1 << 20, 'Bounded metadata')
    def pairs(rows):
        value = {}
        for key, item in rows:
            require(key not in value, 'Duplicate metadata key'); value[key] = item
        return value
    return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def publish(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    require(len(raw) < 1 << 20, 'Bounded CPU metadata export')
    with Path(path).open('xb') as stream:
        stream.write(raw); stream.flush()
        __import__('os').fsync(stream.fileno())


def install_sources(rows):
    """Explicit raw-source imports; neither package initializers nor pyc run."""
    import importlib.abc
    import importlib.util
    import types
    rows = {r['path'][:-3].replace('/', '.'): r for r in rows
            if r['path'].endswith('.py') and r['path'].startswith(('assets/', 'utils/'))}
    class Loader(importlib.abc.Loader):
        def __init__(self, row): self.row = row
        def create_module(self, spec): return None
        def exec_module(self, module):
            row = self.row; path = ROOT/row['path']
            require(raw_binding(path) == row, 'Frozen module bytes before compile')
            raw = path.read_bytes()
            require(len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256'], 'Compiled bytes')
            module.__file__ = str(path); module.__cached__ = None
            exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
            require(raw_binding(path) == row, 'Frozen module bytes after compile')
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in {'torch','numpy','models','datasets','pynvml','nvidia','paramiko','requests'}:
                raise RuntimeError('CPU diagnostic forbids framework/network module: '+fullname)
            if fullname in rows:
                return importlib.util.spec_from_file_location(fullname, str(ROOT/rows[fullname]['path']), loader=Loader(rows[fullname]))
    for name in ('assets', 'utils'):
        require(name not in sys.modules, 'Fresh source-only package')
        package = types.ModuleType(name); package.__path__ = [str(ROOT/name)]; sys.modules[name] = package
    finder = Finder(); sys.meta_path.insert(0, finder)
    return finder


def snapshot(rows):
    result = []
    for row in rows:
        path = ROOT/row['path']
        for ancestor in (path, *path.parents):
            info = ancestor.lstat()
            require(not ancestor.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain source ancestry')
        require(raw_binding(path) == row, 'Original source bytes')
        st = path.stat()
        result.append(dict(**row, device=st.st_dev, inode=st.st_ino, mtime_ns=st.st_mtime_ns))
    return result


def recheck(rows):
    for row in rows:
        path = ROOT/row['path']; st = path.stat()
        require((st.st_dev, st.st_ino, st.st_mtime_ns) == (row['device'], row['inode'], row['mtime_ns']), 'Original inode/time unchanged')
        require(raw_binding(path) == {k: row[k] for k in ('path','bytes','sha256')}, 'Original SHA unchanged')


def join_close(observation, binding):
    require(observation['status'] == 'ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED' and observation['physical_handle_closed'] is True,
            'Physical original Popen close required')
    require(len(observation['calls']) == 8 and observation['calls'][-1]['return_value'] == 0
            and observation['calls'][-1]['last_error'] == 6, 'Eight stages and native INVALID_HANDLE')
    for key in ('pid','popen_object_id','handle_object_id','handle_value','native_create_time_100ns'):
        require(observation['original_process'][key] == binding[key], 'Original Popen identity join: '+key)
    return dict(schema='e192_original_popen_close_receipt_v1', observation=observation,
        original_worker_close_binding=binding, original_handle_closed=True,
        original_identity_join_verified=True, gpu_capability_issued=False, model_calls=0)


def stop_original_process(process, *, attached, owner_check, deadline_tick, frequency_hz, remember):
    """An unassigned suspended Popen remains owned even when its Job is empty."""
    fallback_used = False
    if not attached:
        fallback_used = True
        try: process.kill()
        except BaseException as error: remember('unassigned_original_popen_kill', error)
    try:
        now = owner_check()
        process.wait(timeout=max(.001, min(2, (deadline_tick-now['tick'])/frequency_hz)))
    except BaseException as error:
        remember('original_popen_wait', error)
        # A failed Job termination or wait must also attempt the original held
        # process, without restarting the clock or replacing that first error.
        fallback_used = True
        try:
            process.kill()
            now = owner_check()
            process.wait(timeout=max(.001, min(2, (deadline_tick-now['tick'])/frequency_hz)))
        except BaseException as secondary: remember('original_popen_fallback', secondary)
    return fallback_used


def close_original_process(process, *, original, registered_binding, physical_close, remember):
    binding = None
    try:
        binding = registered_binding()
        require(original is not None and binding == original, 'Original registered handle identity preserved')
    except BaseException as error:
        remember('original_popen_identity', error); binding = None
    # Missing custody is an evidence failure, but cannot skip the physical
    # cleanup of the original held, terminated Popen handle.
    observation = physical_close(process)
    try:
        joined = join_close(observation, original) if binding is not None else None
    except BaseException as error:
        error.popen_close_observation = observation
        raise
    return joined, observation


def cpu_role(role, case):
    import os
    import subprocess
    import time
    require(sys.flags.isolated == sys.flags.no_site == 1 and sys.dont_write_bytecode, 'Isolated base source-only worker')
    directory = OUT/('actual_'+case)
    request_path = directory/'worker_request_v1.json'
    binding = raw_binding(request_path)
    require(str(binding['bytes']) == os.environ.get('DIFFSHEG_LIVE_REQUEST_BYTES')
        and binding['sha256'] == os.environ.get('DIFFSHEG_LIVE_REQUEST_SHA256'), 'Original parent CPU request')
    request = load_json(request_path)
    require(request['case'] == case and request['cpu_only'] is True and request['model_calls'] == 0, 'CPU role scope')
    require(str(Path(sys.executable).absolute()) == request['base_executable'], 'Direct bound base interpreter')
    install_sources(request['sources']); snapshot(request['sources'])
    require(not any(key == '__PYVENV_LAUNCHER__' or key == 'VIRTUAL_ENV' or key.startswith('PYTHON') for key in os.environ), 'Sanitized CPU environment')
    if role == 'worker':
        subprocess.Popen([request['base_executable'], '-I', '-S', '-B', str(ROOT/SOURCE), '--cpu-child', case],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=str(ROOT), env=dict(os.environ), creationflags=8, shell=False)
        publish(directory/'worker_ready_v1.json', dict(pid=os.getpid(), parent_pid=os.getppid(), case=case, cpu_only=True, model_calls=0))
    else:
        # stdlib memory pressure only; no scientific bank or model is decoded.
        publish(directory/'child_ready_v1.json', dict(pid=os.getpid(), parent_pid=os.getppid(), case=case,
            requested_test_bytes=(80 << 20) if case == 'rss' else 1, cpu_only=True, model_calls=0))
        started = time.monotonic()
        while not (directory/'pressure_allowed_v1.json').exists():
            require(time.monotonic()-started < 15, 'Bounded wait for parent membership check')
            time.sleep(.01)
        pressure = bytearray(80 << 20) if case == 'rss' else bytearray(1)
        for index in range(0, len(pressure), 4096): pressure[index] = 1
    time.sleep(15)
    raise RuntimeError('CPU diagnostic escaped its shorter original-owner stop threshold')


def cpu_once(case):
    import importlib
    import os
    import socket
    import subprocess
    import time
    import uuid
    require(os.name == 'nt' and sys.flags.isolated == sys.flags.no_site == 1 and sys.dont_write_bytecode, 'Windows isolated base CPU probe')
    directory = OUT/('actual_'+case)
    require(not directory.exists() and not (OUT/('consumed_'+case+'_v1.json')).exists(), 'No retry of CPU diagnostic')
    protocol = load_json(OUT/'protocol_v1.json'); controls = load_json(OUT/'control_receipt_v1.json'); peer = load_json(OUT/'source_peer_review_v1.json')
    require(controls['status'] == peer['status'] == 'PASS' and peer['blocking_findings'] == [], 'Passed checks and independent source review')
    require(controls['protocol'] == raw_binding(OUT/'protocol_v1.json') and peer['protocol'] == raw_binding(OUT/'protocol_v1.json'), 'Current protocol gate')
    for row in peer['source_bindings']: require(raw_binding(ROOT/row['path']) == row, 'Current independently reviewed source')
    rows = protocol['native_source_bindings']; install_sources(rows)
    qpc = importlib.import_module('assets.development_sampling_qpc_contract_v1')
    clock = qpc.clock_module(); native_clock = clock.NativeQPC()
    publish(OUT/('consumed_'+case+'_v1.json'), dict(case=case, maximum_attempts=1, automatic_retries=0, protocol=raw_binding(OUT/'protocol_v1.json')))
    socket.socket = socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('CPU probe forbids network'))
    first = native_clock.sample()  # All original owned reads and native Job work follow this.
    first_receipt = json.loads(json.dumps(native_clock.last_receipt, allow_nan=False))
    descriptor = None; sources = runtime_snapshot = runtime_load = None; process = job = monitor = None
    stdout = stderr = None; close_receipt = job_close = original = None; errors = []; primary = None
    physical_close_observation = None
    stop_sample = end_sample = None; stop_receipt = end_receipt = None
    peak = 0; members_at_stop = None; child = None; remaining = None; last_sample = first
    resource_reader_overwrite_tested = False; job_attached = False; original_process_fallback_used = False
    def remember(stage, error):
        nonlocal primary
        if primary is None: primary = error
        item = dict(stage=stage, type=type(error).__name__, message=str(error))
        if hasattr(error, 'popen_close_observation'): item['popen_close_observation'] = error.popen_close_observation
        errors.append(item)
    def owner_check():
        nonlocal last_sample
        now = native_clock.sample()
        last_sample = now
        require(all(now[k] == first[k] for k in ('backend','host_id','boot_id','frequency_hz')) and
            first['tick'] <= now['tick'] < first['tick']+900*first['frequency_hz'], 'Original owner domain/deadline unchanged')
        return now
    def cleanup_sample(stage):
        try: return owner_check()
        except BaseException as error:
            remember(stage, error); return last_sample
    try:
        directory.mkdir()
        sources = snapshot(rows); owner_check()
        runtime = importlib.import_module('assets.development_sampling_cpu_runtime_v1')
        profile = runtime.validate_profile(protocol['runtime_profile']); runtime_snapshot = runtime.capture_runtime(profile)
        psutil, runtime_load = runtime.load_psutil(profile, runtime_snapshot); owner_check()
        own = psutil.Process(os.getpid())
        require(own.exe() == profile['base_executable'] and own.cmdline() == [profile['base_executable'],'-I','-S','-B',str(ROOT/SOURCE),'--cpu-once',case], 'Original direct producer argv')
        descriptor = clock.make_descriptor(first, owner_nonce=uuid.uuid4().hex, owner_pid=own.pid,
            owner_create_time=float(own.create_time()), wall_seconds=900)
        require(descriptor['owner_deadline_tick'] == first['tick']+900*first['frequency_hz'], 'Unextended first-sample owner')
        custody = importlib.import_module('assets.development_sampling_native_custody_v3')
        closer = importlib.import_module('assets.development_sampling_popen_close_v1')
        live = importlib.import_module('assets.development_sampling_live_monitor_v1')
        job = custody.create_native_job(descriptor)
        request = dict(case=case, cpu_only=True, model_calls=0, base_executable=profile['base_executable'],
            sources=rows, descriptor=descriptor)
        publish(directory/'worker_request_v1.json', request); request_binding = raw_binding(directory/'worker_request_v1.json')
        env = {k:v for k,v in os.environ.items() if not (k.startswith('PYTHON') or k in ('VIRTUAL_ENV','__PYVENV_LAUNCHER__'))}
        env.update(CUDA_VISIBLE_DEVICES='', DIFFSHEG_LIVE_REQUEST_BYTES=str(request_binding['bytes']),
            DIFFSHEG_LIVE_REQUEST_SHA256=request_binding['sha256'])
        stdout = (directory/'worker_stdout.txt').open('xb'); stderr = (directory/'worker_stderr.txt').open('xb')
        owner_check()
        process = subprocess.Popen([profile['base_executable'],'-I','-S','-B',str(ROOT/SOURCE),'--cpu-worker',case],
            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, cwd=str(ROOT), env=env, shell=False, creationflags=12)
        job.duplicate_to(process); original = custody.original_worker_close_binding(job, process)
        job.attach_and_resume(process); job_attached = True; owner_check()
        def tree_rss():
            nonlocal peak, members_at_stop
            members_at_stop = job.members(); value = sum(row['rss_bytes'] for row in members_at_stop.values()); peak = max(peak, value)
            return value
        monitor = live.Monitor(descriptor=descriptor, sample_reader=native_clock.sample,
            host_rss_reader=tree_rss, fixture_only=True, diagnostic_caps=CASES[case])
        # Exercise the real initialization overwrite without losing tree RSS.
        monitor.resource_reader = lambda: dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        resource_reader_overwrite_tested = True
        while True:
            ready = directory/'child_ready_v1.json'
            if ready.exists() and child is None:
                child = load_json(ready); require(child['parent_pid'] == process.pid and child['cpu_only'] is True, 'Actual direct Job descendant')
                require(child['pid'] in job.members(), 'Ready child observed inside original Job')
                publish(directory/'pressure_allowed_v1.json', dict(child_pid=child['pid'], original_job_membership_observed=True))
            monitor.check('parent_live_observation')
            require(process.poll() is None, 'Worker remains live until resource STOP')
            encoded = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
            require(encoded+(256 << 10) <= 32 << 20, 'Observed namespace plus parent seal reserve')
            time.sleep(.01)
    except BaseException as error:
        remember('execution', error); stop_sample = cleanup_sample('execution_stop_sample')
        stop_receipt = json.loads(json.dumps(native_clock.last_receipt, allow_nan=False))
    finally:
        if stop_sample is None: stop_sample = cleanup_sample('cleanup_stop_sample')
        # Native cleanup shares the original900s owner; it never resets it.
        try:
            if job is not None: job.hard_stop()
        except BaseException as error: remember('job_hard_stop', error)
        try:
            if process is not None:
                original_process_fallback_used = stop_original_process(process, attached=job_attached,
                    owner_check=owner_check, deadline_tick=first['tick']+900*first['frequency_hz'],
                    frequency_hz=first['frequency_hz'], remember=remember)
        except BaseException as error: remember('original_popen_stop', error)
        try:
            if job is not None:
                deadline = min(first['tick']+900*first['frequency_hz'], stop_sample['tick']+2*first['frequency_hz'])
                while job.members() and owner_check()['tick'] < deadline: time.sleep(.01)
                remaining = len(job.members()); require(remaining == 0, 'Entire original Job empty after STOP')
        except BaseException as error: remember('job_empty', error)
        try:
            if process is not None:
                close_receipt, physical_close_observation = close_original_process(process, original=original,
                    registered_binding=lambda: custody.original_worker_close_binding(job, process),
                    physical_close=closer.close_original_popen_handle, remember=remember)
        except BaseException as error: remember('original_popen_close', error)
        try:
            if job is not None: job_close = job.close()
        except BaseException as error: remember('original_job_close', error)
        for stream in (stdout, stderr):
            if stream is not None:
                try: stream.close()
                except BaseException as error: remember('worker_stream_close', error)
        end_sample = cleanup_sample('cleanup_end_sample')
        end_receipt = json.loads(json.dumps(native_clock.last_receipt, allow_nan=False))
    expected = 'WALL_LIMIT' if case == 'wall' else 'HOST_RSS_LIMIT'
    reason = getattr(primary, 'reason', None)
    try:
        if sources is not None: recheck(sources)
        if runtime_snapshot is not None: require(runtime.recheck_runtime(runtime_snapshot), 'Original runtime files unchanged')
    except BaseException as error: remember('source_runtime_recheck', error)
    passed = (reason == expected and len(errors) == 1 and child is not None and
        process is not None and process.returncode == 2 and remaining == 0 and
        close_receipt is not None and job_close is not None and job_close['close_handle_checked'] is True)
    value = dict(schema='e192_cpu_resource_stop_capture_v1', status='PASS_CPU_OWNED_RESOURCE_STOP' if passed else 'FAIL_CPU_OWNED_RESOURCE_STOP',
        diagnostic_case=case, diagnostic_caps=CASES[case], original_owner_descriptor=descriptor,
        first_sample=first, stop_sample=stop_sample, cleanup_end_sample=end_sample,
        monitor_decision_sample=monitor.last_sample if monitor is not None else None,
        first_native_clock_receipt=first_receipt, stop_native_clock_receipt=stop_receipt,
        cleanup_end_native_clock_receipt=end_receipt,
        actual_owner_elapsed_seconds=(end_sample['tick']-first['tick'])/first['frequency_hz'],
        stop_reason=reason, original_primary_type=type(primary).__name__ if primary else None,
        original_primary_message=str(primary) if primary else None,
        expected_stop_observation=errors[0] if reason == expected and errors else None,
        errors=errors[1:] if reason == expected else errors,
        original_source_snapshot=sources, original_runtime_snapshot=runtime_snapshot,
        original_runtime_load_receipt=runtime_load if runtime_snapshot else None,
        worker_returncode=process.returncode if process else None, job_remaining_members=remaining,
        observed_job_peak_rss_bytes=peak, job_members_at_stop=members_at_stop, child_identity=child,
        original_popen_close_receipt=close_receipt, original_job_close_receipt=job_close,
        original_popen_physical_close_observation=physical_close_observation,
        original_job_attach_completed=job_attached, original_process_fallback_used=original_process_fallback_used,
        monitor_receipt=monitor.receipt() if monitor is not None else getattr(primary,'job_monitor_receipt',None),
        resource_reader_overwrite_tested=resource_reader_overwrite_tested, owner_deadline_extended=False, os_hard_rss_limit=False,
        duplicate_query_handle_explicit_close_verified=False, inherited_helper_transient_closes_all_checked=False,
        actual_gpu_launches=0, actual_model_calls=0, optimizer_updates=0, arrays_decoded=False,
        checkpoint_read_or_deserialized=False, actual_gpu_proof_issued=False, training_authorized=False,
        quality='NOT_EVALUATED', automatic_retries=0)
    try:
        require(directory.is_dir(), 'Original case directory exists for capture')
        owner_check(); publish(directory/'capture_v1.json', value); owner_check()
        require(sum(path.stat().st_size for path in directory.iterdir())+(256 << 10) <= 32 << 20, 'Final diagnostic export cap')
    except BaseException as secondary:
        if primary is not None:
            primary.native_stop_publication_secondary = dict(type=type(secondary).__name__, message=str(secondary))
            raise primary
        raise
    print(json.dumps({k:value[k] for k in ('status','diagnostic_case','stop_reason','actual_owner_elapsed_seconds','observed_job_peak_rss_bytes','worker_returncode','job_remaining_members')},sort_keys=True))
    if not passed and primary is not None:
        primary.native_stop_capture = value
        raise primary
    return 0 if passed else 2


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO', cpu_only=True, cases=CASES, maximum_attempts_per_case=1,
        actual_gpu_launches=0, model_calls=0, native_calls=0, actual_gpu_proof_issued=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ['--describe']): print(json.dumps(describe(), sort_keys=True)); return 0
    if len(args) != 2 or args[1] not in CASES: return 2
    if args[0] == '--cpu-once': return cpu_once(args[1])
    if args[0] in ('--cpu-worker','--cpu-child'):
        cpu_role(args[0][6:], args[1]); return 0
    return 2


if __name__ == '__main__': raise SystemExit(main())
