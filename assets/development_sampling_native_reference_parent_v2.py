"""One explicit native CPU reference worker, never a real GPU admission issuer."""
from pathlib import Path
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
import types
import uuid

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e195_native_cpu_reference_20261011_v2'
SUPPORT_PATH = 'assets/development_sampling_native_reference_support_v2.py'
WORKER_PATH = 'assets/development_sampling_native_reference_worker_v2.py'
EXPECTED_SOURCE_PATHS = tuple(sorted([
    'assets/development_sampling_cpu_hook_backend_v1.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_job_admission_v1.py',
    'assets/development_sampling_job_admission_v3.py',
    'assets/development_sampling_job_coordinator_v1.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_native_reference_parent_v1.py',
    'assets/development_sampling_native_reference_parent_v2.py',
    'assets/development_sampling_native_reference_support_v1.py',
    'assets/development_sampling_native_reference_support_v2.py',
    'assets/development_sampling_native_reference_worker_v1.py',
    'assets/development_sampling_native_reference_worker_v2.py',
    'assets/development_sampling_numpy_runtime_v1.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/probe_development_sampling_native_reference_v1.py',
    'assets/probe_development_sampling_native_reference_v2.py',
    'tests/regression/development_sampling_native_reference_parent_v1_checks.py',
    'tests/regression/development_sampling_native_reference_parent_v2_checks.py',
    'tests/regression/development_sampling_native_reference_worker_v1_checks.py',
    'tests/regression/development_sampling_numpy_runtime_v1_checks.py',
    'utils/rollout_process_supervisor.py',
]))


def _bootstrap_read(path, maximum):
    def ident(info):
        return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                    mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
    for member in (path, *path.parents):
        info = member.lstat()
        if member.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Plain bootstrap input ancestry')
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
        raise ValueError('Bounded positive bootstrap input before allocation')
    with path.open('rb') as stream:
        if ident(os.fstat(stream.fileno())) != ident(before):
            raise ValueError('Original bootstrap input handle')
        raw = stream.read(maximum + 1)
        if ident(os.fstat(stream.fileno())) != ident(before):
            raise ValueError('Stable bootstrap input handle')
    if ident(path.stat()) != ident(before) or len(raw) != before.st_size:
        raise ValueError('Stable original bootstrap input path')
    return raw, ident(before)


def _bootstrap():
    # This small bootstrap binds its support source before executing it. The
    # complete closure is rechecked under the original owner QPC below.
    raw, unused = _bootstrap_read(OUT / 'protocol_v1.json', 2 << 20)
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate protocol key')
            result[key] = value
        return result
    protocol = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite protocol')))
    json.dumps(protocol, allow_nan=False)
    rows = protocol['sources']
    selected = [row for row in rows if row['binding']['path'] == SUPPORT_PATH]
    if len(selected) != 1:
        raise ValueError('Exact bootstrap support source')
    row = selected[0]
    source = ROOT / SUPPORT_PATH
    code, captured = _bootstrap_read(source, 1 << 20)
    if captured != row['identity']:
        raise ValueError('Original bootstrap source identity')
    if (len(code) != row['binding']['bytes']
            or hashlib.sha256(code).hexdigest() != row['binding']['sha256']):
        raise ValueError('Original bootstrap raw source')
    module = types.ModuleType('_e195_source_bootstrap')
    module.__file__ = str(source)
    exec(compile(code, str(source), 'exec', dont_inherit=True), module.__dict__)
    module.install_source_finder(rows)
    from assets import development_sampling_native_reference_support_v2 as support
    return support, protocol


def run_parent():
    if os.name != 'nt' or not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise ValueError('Concrete isolated no-site Windows CPU parent required')
    support, protocol = _bootstrap()
    require = support.require
    require(protocol['schema'] == 'e195_native_cpu_reference_protocol_v1'
            and protocol['caps'] == support.CAPS
            and protocol['diagnostic_caps'] == support.DIAGNOSTIC_CAPS
            and [row['binding']['path'] for row in protocol['sources']] == list(EXPECTED_SOURCE_PATHS),
            'Original fixed CPU protocol and diagnostic sublimits')
    require(os.environ.get('E195_CPU_ONLY') == '1' and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
            'Explicit CPU-only closed environment')
    from assets import development_sampling_qpc_contract_v1 as qpc
    clock_module = qpc.clock_module(root=ROOT)
    clock = clock_module.NativeQPC()
    first = clock.sample()
    # All source/runtime rechecks, imports, worker startup and exports following
    # this first native sample belong to one original owner, never a new clock.
    descriptor = None
    deadline = first['tick'] + support.DIAGNOSTIC_CAPS['wall_seconds'] * first['frequency_hz']
    last_tick = first['tick']
    critical = [dict(stage='owner_start', sample=first, receipt=clock.last_receipt)]
    peak_rss, polls, peak_exports = 0, 0, 0
    process = job = binding = None
    worker_done = None
    errors = []
    original_errors = []
    cleanup = None
    stop_sample = None
    before_runtime = after_runtime = None
    parent = worker = None
    def remember(stage, error):
        if not any(error is item for item in original_errors):
            original_errors.append(error)
            errors.append(support.failure(stage, error))
    def sample(stage=None):
        nonlocal last_tick
        value = clock.sample()
        if descriptor is None:
            require(all(value[key] == first[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz'))
                    and value['tick'] >= last_tick, 'Original bootstrap QPC domain')
        else:
            qpc.require_domain(descriptor, value)
            require(value['tick'] >= last_tick, 'Original parent counter cannot regress')
        last_tick = value['tick']
        if stage is not None:
            require(len(critical) < 64, 'Bounded critical native clock receipts')
            critical.append(dict(stage=stage, sample=value, receipt=clock.last_receipt))
        return value
    def check():
        nonlocal polls, peak_rss, peak_exports
        now = sample()
        require(now['tick'] < deadline, 'Native CPU diagnostic WALL_LIMIT')
        if descriptor is not None:
            require(now['tick'] < descriptor['owner_deadline_tick'], 'Original full900 owner expired')
        if job is not None:
            members = job.members()
            if process is None:
                require(not members, 'Unlaunched original Job must remain empty')
            else:
                require(set(members) <= {process.pid},
                        'Only the original direct CPU worker may inhabit its Job')
            rss = sum(row['rss_bytes'] for row in members.values())
            peak_rss = max(peak_rss, rss)
            require(rss <= support.DIAGNOSTIC_CAPS['host_rss_bytes'], 'Native Job HOST_RSS_LIMIT')
        used = support.export_bytes(OUT)
        peak_exports = max(peak_exports, used)
        require(used + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'], 'Recursive EXPORT_LIMIT')
        polls += 1
    try:
        require(protocol['source_peer_review_required'] is True, 'Reviewed exact source required')
        review = support.read_json(OUT / 'source_peer_review_v1.json')
        require(review['status'] == 'PASS' and review['sources'] == protocol['sources']
                and review['blocking_findings'] == [],
                'Peer review joins complete original source closure')
        support.recheck_sources(protocol['sources'], check=check)
        from assets import development_sampling_cpu_runtime_v1 as runtime
        profile = runtime.validate_profile(protocol['runtime_profile'])
        runtime.validate_isolated_worker(profile)
        before_runtime = runtime.capture_runtime(profile)
        require(before_runtime == protocol['runtime_snapshot'], 'Original protocol runtime snapshot')
        psutil, load_receipt = runtime.load_psutil(profile, before_runtime)
        check()
        owner_process = psutil.Process(os.getpid())
        parent = dict(pid=os.getpid(), birth=float(owner_process.create_time()), executable=owner_process.exe())
        expected_parent_argv = [profile['base_executable'], '-I', '-S', '-B', str(Path(__file__).absolute()), '--cpu-parent']
        require(owner_process.cmdline() == expected_parent_argv
                and os.path.normcase(parent['executable']) == os.path.normcase(profile['base_executable']),
                'Original direct isolated parent image and argv')
        descriptor = clock_module.make_descriptor(first, owner_nonce=uuid.uuid4().hex,
            owner_pid=parent['pid'], owner_create_time=parent['birth'], wall_seconds=900)
        from assets import development_sampling_numpy_runtime_v1 as numpy_runtime
        require(numpy_runtime.recheck(protocol['numpy_snapshot'], check=check),
                'Fresh complete bound NumPy/DLL snapshot before worker launch')
        from assets import development_sampling_native_custody_v3 as native
        from assets import development_sampling_popen_close_v1 as closer
        job = native.create_native_job(descriptor)
        command = [profile['base_executable'], '-I', '-S', '-B', str(ROOT / WORKER_PATH), '--cpu-worker']
        environment = {key: os.environ[key] for key in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP') if key in os.environ}
        environment.update(E195_CPU_ONLY='1', CUDA_VISIBLE_DEVICES='', DIFFSHEG_E195_OUT=str(OUT))
        check()
        with (OUT / 'worker_stdout_v1.txt').open('xb', buffering=0) as stdout, (OUT / 'worker_stderr_v1.txt').open('xb', buffering=0) as stderr:
            process = subprocess.Popen(command, cwd=str(ROOT), env=environment, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, shell=False, creationflags=profile['worker_creation_flags'])
            duplicate = job.duplicate_to(process)
            binding = native.original_worker_close_binding(job, process)
            worker = dict(pid=process.pid, native_birth_100ns=binding['native_create_time_100ns'],
                          executable=profile['base_executable'], command=command)
            request = dict(schema='e195_native_cpu_reference_request_v1', descriptor=descriptor,
                runtime_snapshot=before_runtime, numpy_snapshot=protocol['numpy_snapshot'],
                sources=protocol['sources'], query_handle=duplicate, parent=parent, worker=worker,
                nonce=descriptor['owner_nonce'], caps=support.CAPS, diagnostic_caps=support.DIAGNOSTIC_CAPS)
            support.publish(OUT / 'request_v1.json', request)
            job.attach_and_resume(process)
            sample('worker_resumed')
            while process.poll() is None:
                check()
                time.sleep(.01)
            require(process.returncode == 0, 'Original worker nonzero exit: ' + str(process.returncode))
            check()
        worker_done = support.read_json(OUT / 'worker_done_v1.json')
        require(worker_done['status'] == 'PASS_CPU_NATIVE_REFERENCE_WORKER'
                and worker_done['descriptor'] == descriptor
                and worker_done['worker_observation']['worker']['pid'] == process.pid
                and worker_done['original_query_close_receipt']['closed'] is True
                and worker_done['original_query_close_receipt']['close_handle_checked'] is True,
                'Original complete CPU worker and explicitly checked query handle close')
        result = worker_done['result']
        require(result['cpu_body_calls'] == result['hook_field_calls'] == 6600
                and worker_done['journal_receipt']['completed_windows'] == 33
                and worker_done['journal_receipt']['completed_chains'] == 2
                and result['model_calls'] == result['cuda_api_calls'] == result['optimizer_updates'] == 0,
                'Exact complete synthetic support, no GPU/model work')
        support.recheck_sources(protocol['sources'], check=check)
        require(numpy_runtime.recheck(protocol['numpy_snapshot'], check=check), 'Original NumPy closure after worker')
        after_runtime = runtime.capture_runtime(profile)
        require(after_runtime == before_runtime, 'Original parent runtime files unchanged')
        check()
        sample('completion_before_cleanup')
    except BaseException as error:
        remember('parent_execution', error)
    finally:
        try:
            stop_sample = sample('stop_before_cleanup')
        except BaseException as error:
            remember('cleanup_clock_before', error)
        # This must not depend on a returning owner clock or assigned Popen.
        try:
            from assets import development_sampling_popen_close_v1 as closer
            cleanup = support.cleanup_original(process, job, closer.close_original_popen_handle, remember)
            if process is not None:
                observation = cleanup['popen_close']
                require(type(observation) is dict and observation['physical_handle_closed'] is True,
                        'Original Popen physical close required')
                if binding is not None:
                    require(all(observation['original_process'][key] == binding[key] for key in
                        ('pid', 'popen_object_id', 'handle_object_id', 'handle_value', 'native_create_time_100ns')),
                        'Physical close joined to the original registered Popen/Handle/birth')
            if job is not None:
                require(cleanup['job_empty'] and cleanup['job_close']['close_handle_checked'],
                        'Original Job empty and checked close required')
        except BaseException as error:
            remember('cleanup_terminal', error)
        try:
            end = sample('cleanup_end')
            require(end['tick'] < deadline, 'Cleanup exceeded original CPU diagnostic sublimit')
            if stop_sample is not None:
                require(0 <= end['tick']-stop_sample['tick'] <= 2*first['frequency_hz'],
                        'Original stop plus two-second cleanup interval exceeded')
        except BaseException as error:
            remember('cleanup_clock_after', error)
    passed = (not errors and worker_done is not None and cleanup is not None
              and cleanup['failure_facts'] == [] and cleanup['ledger_failure_facts'] == [])
    receipt = dict(schema='e195_native_cpu_reference_parent_v1',
        status='PASS_NATIVE_COMPLETE_CPU_REFERENCE' if passed else 'FAIL_NATIVE_CPU_REFERENCE_ORIGINAL_ATTEMPT',
        cpu_only=True, descriptor=descriptor, diagnostic_caps=support.DIAGNOSTIC_CAPS,
        parent=parent, worker=worker, original_close_binding=binding,
        worker_returncode=None if process is None else process.returncode,
        launch_count=int(process is not None), worker_completion=worker_done,
        cleanup=cleanup, primary_failure=errors[0] if errors else None, secondary_failures=errors[1:],
        cleanup_stop_sample=stop_sample, cleanup_grace_seconds=2,
        critical_qpc=critical, last_tick=last_tick, parent_resource_polls=polls,
        native_job_peak_rss_bytes=peak_rss, recursive_export_peak_bytes=peak_exports,
        runtime_before=before_runtime, runtime_after=after_runtime,
        elapsed_ticks=last_tick-first['tick'], elapsed_seconds=(last_tick-first['tick'])/first['frequency_hz'],
        actual_gpu_launches=0, model_calls=0, cuda_api_calls=0, optimizer_updates=0,
        scientific_arrays_decoded=False, checkpoint_deserialized=False, training_authorized=False,
        sealed_holdout_read=False, gpu_capability_issued=False, real_reference_issued=False,
        automatic_retries=0, original_owner_extended=False, budget_extension=False,
        runtime_scope='Bound project/NumPy/psutil/direct Python files; not complete stdlib or OS DLL closure',
        frozen_helper_member_temporary_close_checked=False)
    receipt['parent_deadlock_watchdog_implemented'] = False
    support.require(support.export_bytes(OUT) + len(support.canonical(receipt).encode('utf8'))
                    + support.SEAL_RESERVE < support.CAPS['raw_export_bytes'], 'Receipt within recursive export cap')
    support.publish(OUT / 'parent_receipt_v1.json', receipt)
    return 0 if passed else 2


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO', cpu_only=True, model_calls=0,
            gpu_capability_issued=False, real_execution_admitted=False), sort_keys=True))
        return 0
    if args != ['--cpu-parent']:
        return 2
    return run_parent()


if __name__ == '__main__':
    raise SystemExit(main())
