"""E195 isolated CPU reference worker; no GPU or scientific admission.

The parent owns the original Job and starts its raw QPC lifetime before this
worker is launched. A request is metadata, never a capability. This worker
independently observes its current process and QUERY-only duplicated Job,
executes the frozen complete scheduler with newly generated synthetic arrays,
and explicitly closes that verified duplicate on every subsequent path.
Import and the default CLI perform no file, native, array or process work.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import re
import stat
import sys
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e195_native_cpu_reference_20261011_v2'
SOURCE = 'assets/development_sampling_native_reference_worker_v2.py'
SUPPORT = 'assets/development_sampling_native_reference_support_v2.py'
SCHEMA = 'e195_native_cpu_reference_worker_v1'
REQUEST_SCHEMA = 'e195_native_cpu_reference_request_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
DIAGNOSTIC_CAPS = dict(wall_seconds=120, host_rss_bytes=512 << 20)
SEAL_RESERVE = 256 << 10
MAX_METADATA_BYTES = 2 << 20
SOURCE_DEPENDENCIES = (
    SOURCE, SUPPORT,
    'assets/development_sampling_numpy_runtime_v1.py',
    'assets/development_sampling_cpu_runtime_v1.py',
    'assets/development_sampling_native_custody_v3.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_cpu_hook_backend_v1.py',
    'assets/development_sampling_job_coordinator_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_popen_close_v1.py',
    'utils/rollout_process_supervisor.py',
)


class WorkerError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise WorkerError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False)


def strict_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_METADATA_BYTES,
            'Bounded exact UTF8 worker request bytes')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate worker metadata key')
            result[key] = value
        return result
    def constant(value):
        raise WorkerError('Nonfinite worker metadata')
    try:
        value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
                           parse_constant=constant)
        canonical(value)  # Also reject finite JSON literals that overflow to inf.
        return value
    except (ValueError, TypeError, UnicodeError) as error:
        raise WorkerError('Strict finite UTF8 worker metadata required') from error


def validate_environment(environment):
    require(type(environment) is dict and all(type(key) is str and type(value) is str
            for key, value in environment.items()), 'String worker environment')
    require(len({key.casefold() for key in environment}) == len(environment),
            'Unambiguous worker environment keys')
    allowed = {'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'E195_CPU_ONLY',
               'CUDA_VISIBLE_DEVICES', 'DIFFSHEG_E195_OUT'}
    require(all(key.upper() in allowed for key in environment),
            'Only the declared minimal worker environment')
    require(environment.get('E195_CPU_ONLY') == '1'
            and environment.get('CUDA_VISIBLE_DEVICES') == ''
            and environment.get('DIFFSHEG_E195_OUT') == str(OUT),
            'Explicit CPU scope and fixed original output namespace')
    return True


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, *, directory=False):
    path = Path(path)
    for ancestor in (path, *path.parents):
        info = ancestor.lstat()
        require(not ancestor.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Original worker file ancestry without links/reparse points')
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Original regular worker file/directory')
    require(info.st_ino > 0, 'Original positive worker inode')
    return info


def _read_original(path, *, maximum=MAX_METADATA_BYTES):
    path = Path(path)
    before = _identity(_plain(path))
    require(0 < before['size'] <= maximum, 'Bounded positive worker bootstrap file')
    with path.open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == before, 'Original bootstrap open inode')
        raw = stream.read(before['size'] + 1)
        require(_identity(os.fstat(stream.fileno())) == before, 'Original bootstrap handle unchanged')
    require(_identity(_plain(path)) == before and len(raw) == before['size'],
            'Original bootstrap path unchanged')
    return raw, before


def validate_request(value):
    keys = {'schema', 'descriptor', 'runtime_snapshot', 'numpy_snapshot', 'sources',
            'query_handle', 'parent', 'worker', 'nonce', 'caps', 'diagnostic_caps'}
    require(type(value) is dict and set(value) == keys and value['schema'] == REQUEST_SCHEMA,
            'Closed E195 CPU reference request')
    require(type(value['query_handle']) is int and 0 < value['query_handle'] < (1 << 63),
            'Positive original query handle metadata')
    require(type(value['nonce']) is str and re.fullmatch('[0-9a-f]{32}', value['nonce']) is not None,
            'Fresh owner nonce metadata')
    require(type(value['caps']) is dict and canonical(value['caps']) == canonical(CAPS)
            and type(value['diagnostic_caps']) is dict
            and canonical(value['diagnostic_caps']) == canonical(DIAGNOSTIC_CAPS),
            'Original full caps and exact CPU diagnostic sublimits')
    descriptor, parent, worker = value['descriptor'], value['parent'], value['worker']
    require(type(descriptor) is dict and value['nonce'] == descriptor.get('owner_nonce')
            and type(parent) is dict and set(parent) == {'pid', 'birth', 'executable'}
            and type(parent['pid']) is int and parent['pid'] > 0
            and type(parent['birth']) is float and parent['birth'] > 0
            and parent['pid'] == descriptor.get('owner_pid')
            and parent['birth'] == descriptor.get('owner_create_time')
            and type(parent['executable']) is str,
            'Original parent PID/birth joins immutable descriptor')
    require(type(worker) is dict and set(worker) == {'pid', 'native_birth_100ns', 'executable', 'command'}
            and type(worker['pid']) is int and worker['pid'] > 0
            and type(worker['native_birth_100ns']) is int and worker['native_birth_100ns'] > 0
            and type(worker['executable']) is str and type(worker['command']) is list
            and worker['command'] == [worker['executable'], '-I', '-S', '-B', str(ROOT / SOURCE), '--cpu-worker']
            and all(type(part) is str for part in worker['command']),
            'Exact isolated direct-base worker command metadata')
    require(type(value['runtime_snapshot']) is dict and type(value['numpy_snapshot']) is dict
            and type(value['runtime_snapshot'].get('profile')) is dict
            and type(value['numpy_snapshot'].get('profile')) is dict,
            'Explicit original CPU and NumPy runtime snapshots')
    rows = value['sources']
    require(type(rows) is list and len(SOURCE_DEPENDENCIES) <= len(rows) <= 256,
            'Bounded complete worker source rows')
    paths = []
    for row in rows:
        require(type(row) is dict and set(row) == {'binding', 'identity'}, 'Closed original source row')
        binding, identity = row['binding'], row['identity']
        require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}, 'Closed source binding')
        path = binding['path']
        require(type(path) is str and path and ':' not in path and '\\' not in path
                and not path.startswith('/') and all(part not in ('', '.', '..') for part in path.split('/')),
                'Canonical relative source path')
        require(type(binding['bytes']) is int and 0 < binding['bytes'] <= 1 << 20
                and type(binding['sha256']) is str
                and re.fullmatch('[0-9a-f]{64}', binding['sha256']) is not None,
                'Exact bounded source binding bytes and hash')
        require(type(identity) is dict and set(identity) == {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns'}
                and all(type(identity[key]) is int and identity[key] > 0 for key in identity)
                and identity['size'] == binding['bytes'], 'Original source physical identity')
        paths.append(path)
    require(paths == sorted(set(paths)) and set(SOURCE_DEPENDENCIES) <= set(paths),
            'Sorted unique full worker dependency closure')
    canonical(value)
    return value


def _load_support(rows):
    row = next(row for row in rows if row['binding']['path'] == SUPPORT)
    raw, identity = _read_original(ROOT / SUPPORT, maximum=1 << 20)
    require(identity == row['identity'] and len(raw) == row['binding']['bytes']
            and hashlib.sha256(raw).hexdigest() == row['binding']['sha256'],
            'Original bound bootstrap support source')
    require('assets' not in sys.modules, 'Fresh isolated assets package registry')
    module = types.ModuleType('_e195_source_bootstrap')
    module.__file__ = str(ROOT / SUPPORT)
    module.__package__ = None
    module.__cached__ = None
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return module


def _checked_query_close(api, handle):
    """Close only an independently verified original Job duplicate, once."""
    c, w, kernel = api
    receipt = dict(handle=handle, close_attempts=1, close_handle_checked=False,
                   invalid_handle_observed=False, noninheritable_verified=False,
                   closed=False, calls=[], secondary_failures=[])
    primary = None
    def remember(error):
        nonlocal primary
        try:
            message = str(error)[:1024]
        except BaseException:
            message = '<exception message unavailable>'
        item = dict(type=type(error).__name__, message=message)
        if primary is None:
            primary = error
            receipt['failure'] = item
        else:
            receipt['secondary_failures'].append(item)
    # This function receives a previously verified original Job handle.
    # Inheritance/observation failures cannot skip its single close attempt.
    try:
        c.set_last_error(0)
        flags = w.DWORD()
        result = kernel.GetHandleInformation(w.HANDLE(handle), c.byref(flags))
        error = c.get_last_error()
        receipt['calls'].append(dict(api='GetHandleInformation.before', return_value=int(result),
                                     last_error=error, flags=int(flags.value)))
        if not result:
            raise c.WinError(error)
        require(flags.value & 1 == 0, 'Original query Job duplicate is noninheritable')
        receipt['noninheritable_verified'] = True
    except BaseException as error:
        remember(error)
    try:
        c.set_last_error(0)
        result = kernel.CloseHandle(w.HANDLE(handle))
        error = c.get_last_error()
        receipt['calls'].append(dict(api='CloseHandle', return_value=int(result), last_error=error))
        if not result:
            raise c.WinError(error)
        receipt['close_handle_checked'] = True
    except BaseException as error:
        remember(error)
    try:
        c.set_last_error(0)
        flags = w.DWORD()
        result = kernel.GetHandleInformation(w.HANDLE(handle), c.byref(flags))
        error = c.get_last_error()
        receipt['calls'].append(dict(api='GetHandleInformation.after', return_value=int(result), last_error=error))
        require(result == 0 and error == 6, 'Verified original query handle is physically invalid after close')
        receipt['invalid_handle_observed'] = receipt['closed'] = True
    except BaseException as error:
        remember(error)
    if primary is not None:
        primary.query_close_receipt = receipt
        raise primary
    return receipt


def _result_metadata(result):
    value = {key: item for key, item in result.items() if key != 'normalized_outputs'}
    value['synthetic_output_metadata'] = [dict(name=name, shape=list(array.shape), dtype=str(array.dtype),
        bytes=array.nbytes, sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())
        for name, array in sorted(result['normalized_outputs'].items())]
    return value


def run_worker(environment=None):
    validate_environment(dict(os.environ) if environment is None else environment)
    require(os.name == 'nt' and sys.flags.isolated == sys.flags.no_site == 1
            and sys.flags.ignore_environment == 1 and sys.dont_write_bytecode is True,
            'Actual Windows direct-base isolated no-site no-bytecode worker')
    require(not any(name in sys.modules for name in ('torch', 'numpy', 'psutil', 'models', 'datasets')),
            'Fresh CPU worker before heavy package loading')
    _plain(OUT, directory=True)
    request_raw, request_identity = _read_original(OUT / 'request_v1.json')
    request = validate_request(strict_json(request_raw))
    bootstrap = _load_support(request['sources'])
    finder = bootstrap.install_source_finder(request['sources'])
    import importlib
    support = importlib.import_module('assets.development_sampling_native_reference_support_v2')
    qpc = importlib.import_module('assets.development_sampling_qpc_contract_v1')
    clock = qpc.clock_module()
    native_clock = clock.NativeQPC()
    first = native_clock.sample()  # Before fresh source/runtime/native Job view checks.
    first_receipt = json.loads(json.dumps(native_clock.last_receipt, allow_nan=False))
    descriptor = request['descriptor']
    qpc.validate_descriptor(descriptor)
    qpc.require_domain(descriptor, first)
    require(descriptor['wall_seconds'] == 900, 'Original immutable 900s owner descriptor')
    last_sample = first
    diagnostic_deadline = descriptor['owner_start_tick'] + 120 * descriptor['frequency_hz']
    primary = None
    failures = []
    native = api = psutil = monitor = backend = journal = result = None
    query_verified = False
    query_close = None
    runtime_receipt = numpy_receipt = observation = None
    cleanup_end = None
    coordinator_attempted = False
    peak_rss = 0
    def remember(stage, error):
        nonlocal primary
        if primary is None:
            primary = error
        item = support.failure(stage, error)
        for name in ('cpu_job_partial_receipt', 'query_close_receipt'):
            if hasattr(error, name):
                item[name] = getattr(error, name)
        failures.append(item)
    def owner_check():
        nonlocal last_sample
        now = native_clock.sample()
        tick = qpc.require_domain(descriptor, now)
        require(last_sample['tick'] <= tick < descriptor['owner_deadline_tick'],
                'Original native worker domain/deadline cannot regress or extend')
        last_sample = now
        return now
    def execution_check():
        now = owner_check()
        require(now['tick'] < diagnostic_deadline, 'Original CPU120s diagnostic deadline')
        return now
    def check_export():
        require(support.export_bytes(OUT) + SEAL_RESERVE <= CAPS['raw_export_bytes'],
                'Entire recursive CPU exports plus parent seal reserve')
    def tree_rss():
        nonlocal peak_rss
        members = native._member_ids(api, request['query_handle'])
        require(members == [request['worker']['pid']], 'Only this original worker belongs to the original Job')
        native._in_job(api, int(api[2].GetCurrentProcess()), request['query_handle'])
        value = int(psutil.Process(request['worker']['pid']).memory_info().rss)
        peak_rss = max(peak_rss, value)
        return value
    try:
        # Source-bound native query happens before NumPy/runtime work. Once
        # its Job type is verified, every subsequent failure owns this close.
        native = importlib.import_module('assets.development_sampling_native_custody_v3')
        api = native._windows()
        members = native._member_ids(api, request['query_handle'])
        query_verified = True
        require(members == [os.getpid()] and os.getpid() == request['worker']['pid'],
                'Original query Job contains this exact single worker')
        native._in_job(api, int(api[2].GetCurrentProcess()), request['query_handle'])
        require(native._native_birth(api, int(api[2].GetCurrentProcess()), os.getpid())
                == request['worker']['native_birth_100ns'], 'Current worker original native birth')
        execution_check()
        support.recheck_sources(request['sources'], check=execution_check)
        runtime = importlib.import_module('assets.development_sampling_cpu_runtime_v1')
        runtime_snapshot = request['runtime_snapshot']
        profile = runtime.validate_isolated_worker(runtime_snapshot['profile'])
        require(runtime.recheck_runtime(runtime_snapshot), 'Original eight CPU runtime files current in worker')
        psutil, runtime_receipt = runtime.load_psutil(profile, runtime_snapshot)
        execution_check()
        process = psutil.Process(os.getpid())
        parent = psutil.Process(request['parent']['pid'])
        require(process.ppid() == parent.pid and parent.create_time() == request['parent']['birth']
                and parent.exe() == request['parent']['executable'] == profile['base_executable']
                and process.exe() == request['worker']['executable'] == profile['base_executable']
                and process.cmdline() == request['worker']['command'],
                'Independently observed direct parent/worker image, birth and argv')
        observation = dict(owner=dict(pid=parent.pid, birth=parent.create_time(), executable=parent.exe()),
            worker=dict(pid=process.pid, parent_pid=process.ppid(), birth=process.create_time(),
                native_birth_100ns=request['worker']['native_birth_100ns'],
                executable=process.exe(), command=process.cmdline()),
            original_query_job_members=members, actual_query_job_view=True,
            first_qpc_sample=first, inherited_descriptor=descriptor)
        support.publish(OUT / 'worker_consumed_v1.json', dict(schema=SCHEMA, nonce=request['nonce'],
            maximum_attempts=1, entered_attempts=1, automatic_retries=0, cpu_only=True,
            actual_authority=False, observation=observation))
        check_export()
        numpy_runtime = importlib.import_module('assets.development_sampling_numpy_runtime_v1')
        numpy_snapshot = request['numpy_snapshot']
        numpy_runtime.validate_profile(numpy_snapshot['profile'])
        require(numpy_runtime.recheck(numpy_snapshot, check=execution_check),
                'Original complete declared NumPy files current in worker')
        np, numpy_receipt = numpy_runtime.load_numpy(numpy_snapshot['profile'], numpy_snapshot,
                                                    check=execution_check)
        execution_check()
        live = importlib.import_module('assets.development_sampling_live_monitor_v3')
        cpu = importlib.import_module('assets.development_sampling_cpu_hook_backend_v1')
        coordinator = importlib.import_module('assets.development_sampling_job_coordinator_v1')
        job_support = importlib.import_module('assets.development_sampling_job_support_v1')
        monitor = live.Monitor(descriptor=descriptor, sample_reader=native_clock.sample,
            host_rss_reader=tree_rss, fixture_only=True, diagnostic_caps=DIAGNOSTIC_CAPS)
        backend = cpu.CpuHookBackend.__new__(cpu.CpuHookBackend)
        cpu.CpuHookBackend.__init__(backend, monitor)
        journal = job_support.Journal(OUT / 'reference_journal', monitor, mode='reference')
        coordinator_attempted = True
        result = coordinator.run_cpu_job('reference', backend, monitor, journal,
            clock=lambda: execution_check()['tick'] / descriptor['frequency_hz'])
        execution_check()
        check_export()
        support.recheck_sources(request['sources'], check=execution_check)
        require(runtime.recheck_runtime(runtime_snapshot)
                and numpy_runtime.recheck(numpy_snapshot, check=execution_check),
                'Original runtime sources unchanged after complete scheduler')
        require(_identity(_plain(OUT / 'request_v1.json')) == request_identity
                and (OUT / 'request_v1.json').read_bytes() == request_raw,
                'Original request physical custody unchanged at completion')
        require(parent.create_time() == request['parent']['birth']
                and process.ppid() == parent.pid and process.cmdline() == request['worker']['command']
                and native._native_birth(api, int(api[2].GetCurrentProcess()), os.getpid())
                == request['worker']['native_birth_100ns'], 'Original live process join remains current')
        tree_rss()
        execution_check()
    except BaseException as error:
        remember('worker_execution', error)
    finally:
        # Frozen coordinator closes once when entered. Initialization and
        # pre-scheduler failures still attempt a registered original backend.
        if backend is not None and getattr(backend, 'close_count', 0) == 0:
            try:
                backend.close()
            except BaseException as error:
                remember('initialization_backend_cleanup', error)
        if query_verified:
            try:
                query_close = _checked_query_close(api, request['query_handle'])
            except BaseException as error:
                query_close = getattr(error, 'query_close_receipt', None)
                remember('original_query_handle_close', error)
        try:
            cleanup_end = execution_check()
        except BaseException as error:
            remember('original_worker_cleanup_clock', error)
    value = dict(schema=SCHEMA, status='PASS_CPU_NATIVE_REFERENCE_WORKER' if primary is None else 'FAIL_CPU_NATIVE_REFERENCE_WORKER',
        cpu_only=True, fixture_only=True, nonce=request['nonce'], descriptor=descriptor,
        caps=CAPS, diagnostic_caps=DIAGNOSTIC_CAPS, first_qpc_sample=first,
        first_native_clock_receipt=first_receipt, cleanup_end_sample=cleanup_end,
        worker_observation=observation, runtime_load_receipt=runtime_receipt,
        numpy_load_receipt=numpy_receipt, query_job_view_verified=query_verified,
        original_query_close_receipt=query_close, observed_job_peak_rss_bytes=peak_rss,
        independent_query_access_mask_observed=False,
        query_only_access_provenance='SOURCE_BOUND_PARENT_DUPLICATE_HANDLE_DESIRED_ACCESS4',
        result=None if result is None else _result_metadata(result),
        monitor_receipt=None if monitor is None else monitor.receipt(),
        journal_receipt=None if journal is None else journal.receipt(),
        coordinator_attempted=coordinator_attempted, failures=failures,
        primary_failure=None if not failures else failures[0], secondary_failures=failures[1:],
        frozen_coordinator_native_flag_scope='COMPONENT_ONLY; PARENT_ATTESTS_ACTUAL_PROCESS',
        cpu_backend_model_hook_strong_refs_retained_until_worker_exit=True,
        numpy_source_bytecode_cache_bypassed=None if numpy_receipt is None else numpy_receipt['source_bytecode_cache_bypassed'],
        scientific_arrays_decoded=False,
        checkpoint_read_or_deserialized=False, actual_gpu_launches=0, model_calls=0,
        cuda_api_calls=0, optimizer_updates=0, numerical_rk4_integration=False,
        actual_authority=False, gpu_capability_issued=False, reference_authority=False,
        scientific_completion=False, quality='NOT_EVALUATED', training_authorized=False,
        sealed_holdout_read=False, automatic_retries=0, original_owner_extended=False,
        parent_cleanup_verified=False, entire_python_abi_os_dependency_closure=False)
    try:
        execution_check()
        check_export()
        support.publish(OUT / 'worker_done_v1.json', value)
        execution_check()
        check_export()
    except BaseException as error:
        if primary is not None:
            primary.worker_publication_secondary = support.failure('worker_done_publication', error)
            raise primary
        raise
    if primary is not None:
        primary.native_reference_worker_receipt = value
        raise primary
    return value


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', fixed_namespace=str(OUT),
        cpu_only=True, fixture_only=True, resource_caps=dict(CAPS), diagnostic_caps=dict(DIAGNOSTIC_CAPS),
        actual_gpu_launches=0, model_calls=0, native_calls=0, process_launches=0,
        scientific_arrays_decoded=False, optimizer_updates=0, actual_authority=False,
        training_authorized=False, maximum_attempts=1, automatic_retries=0)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True))
        return 0
    if args != ['--cpu-worker']:
        return 2
    try:
        result = run_worker()
    except BaseException as error:
        sys.stderr.write(type(error).__name__ + ': ' + str(error)[:2048] + '\n')
        return 2
    print(json.dumps({key: result[key] for key in ('schema', 'status', 'cpu_only', 'model_calls')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
