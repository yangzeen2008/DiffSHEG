"""Explicit E202 CPU component timings; no Job or execution capability.

The original frozen functions run only through measure_guard_cost(). Timed
proxies are private to these diagnostic module copies. Nested API/method times
overlap their enclosing component times and must not be summed. The export
directory is the current archived E201 directory, not its former live state.
Import and describe do not read files, query a process, or sample a clock.
"""
from pathlib import Path
import copy
import hashlib
import math
import os
import stat
import time
import types

ROOT = Path(__file__).absolute().parents[1]
EXPORT_RELATIVE = 'logs/e201_native_model_init_20261011'
SCHEMA = 'development_sampling_guard_cost_v1'
ITERATIONS = 64
CPU_WALL_SECONDS = 60
SELF_RSS_BYTES = 512 << 20
SOURCE_FIELDS = ('device', 'inode', 'size', 'mtime_ns', 'ctime_ns')
RUNTIME_FIELDS = ('device', 'inode', 'size', 'mtime_ns')
RUNTIME_RELATIVE = frozenset({
    '.venv/pyvenv.cfg', '.venv/Lib/site-packages/psutil/__init__.py',
    '.venv/Lib/site-packages/psutil/_common.py',
    '.venv/Lib/site-packages/psutil/_ntuples.py',
    '.venv/Lib/site-packages/psutil/_psutil_windows.pyd',
    '.venv/Lib/site-packages/psutil/_pswindows.py'})
FROZEN_BINDINGS = (
    dict(path='assets/development_sampling_identity_pass_v1.py', bytes=7991,
         sha256='709e1129735e099609cbe3ae24cd9353f3afa92309f70eadf47e3fa36ee2ad08'),
    dict(path='assets/development_sampling_qpc_contract_v1.py', bytes=6952,
         sha256='2dde5e1b0ffdf6c25d41beff7accc7e7b54f90752596806ef6bae6f96ffdf0a4'),
    dict(path='assets/development_sampling_owned_clock_v1.py', bytes=24437,
         sha256='53f3cf9623a06741b50dbd75b719c82b0411db5f357629994a54aabea95546a0'),
    dict(path='assets/development_sampling_native_custody_v3.py', bytes=36211,
         sha256='f9456ff537315f67a85527b6e956f5768ced09e9167268ee7362edee656b15f3'),
    dict(path='assets/development_sampling_cpu_runtime_v1.py', bytes=17740,
         sha256='3f27f4237c9a5b6fa90aa3ce67e08fa7e411612465b46478c5e218f45b7056b9'),
    dict(path='assets/development_sampling_native_reference_support_v2.py', bytes=11872,
         sha256='0ac4485eea1873dcba98d573ab4cc0452c2c09e6c0be36f0376af1bdfa19a8cc'))


class GuardCostError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise GuardCostError(message)


def _binding(value, *, runtime=False):
    _require(type(value) is dict and set(value) == {'path', 'bytes', 'sha256'},
             'Closed binding metadata')
    name = value['path']
    _require(type(name) is str and name and '\x00' not in name, 'Plain binding path')
    path = Path(name)
    _require('..' not in path.parts, 'No parent traversal')
    if path.is_absolute():
        _require(runtime and str(path) == name, 'Canonical absolute runtime image')
    else:
        _require(not path.drive and ':' not in name and '\\' not in name
                 and path.as_posix() == name and name not in ('.', ''),
                 'Canonical relative binding')
    maximum = 16 << 20 if path.is_absolute() else 1 << 20
    _require(type(value['bytes']) is int and 0 <= value['bytes'] <= maximum
             and (value['bytes'] > 0 or (not runtime and name == 'utils/__init__.py')),
             'Original per-file byte bound')
    digest = value['sha256']
    _require(type(digest) is str and len(digest) == 64
             and all(char in '0123456789abcdef' for char in digest), 'Lowercase SHA-256')
    return path


def _validate_inputs(source_rows, runtime_snapshot, root, export_directory, iterations):
    # Complete schema validation precedes perf_counter, imports, lstat or native I/O.
    plain_path_types = (str, type(Path()))
    _require(type(root) in plain_path_types and type(export_directory) in plain_path_types,
             'Plain explicit paths without PathLike callbacks')
    root, export_directory = Path(root), Path(export_directory)
    _require(root.is_absolute() and '..' not in root.parts and root == ROOT,
             'Canonical repository root')
    _require(export_directory == root / EXPORT_RELATIVE,
             'Only current archived E201 export directory')
    _require(type(iterations) is int and iterations == ITERATIONS, 'Exactly 64 diagnostic rounds')
    _require(type(source_rows) is list and 1 <= len(source_rows) <= 128,
             'Bounded source rows')
    paths, by_path, source_bytes = [], {}, 0
    for row in source_rows:
        _require(type(row) is dict and set(row) == {'binding', 'identity'}, 'Closed source row')
        path = _binding(row['binding'])
        _require(not path.is_absolute() and path.suffix == '.py', 'Relative Python source')
        ident = row['identity']
        _require(type(ident) is dict and set(ident) == set(SOURCE_FIELDS)
                 and all(type(ident[key]) is int and ident[key] > 0
                         for key in ('device', 'inode', 'mtime_ns', 'ctime_ns'))
                 and type(ident['size']) is int and ident['size'] == row['binding']['bytes'],
                 'Original five-field source identity')
        name = row['binding']['path']; paths.append(name); by_path[name] = row
        source_bytes += row['binding']['bytes']
    _require(paths == sorted(set(paths)) and source_bytes <= 16 << 20,
             'Sorted unique original source closure and aggregate cap')
    for binding in FROZEN_BINDINGS:
        _require(binding['path'] in by_path and by_path[binding['path']]['binding'] == binding,
                 'Exact original measured-function raw binding')
    _require(type(runtime_snapshot) is dict
             and set(runtime_snapshot) == {'schema', 'profile', 'files'}
             and type(runtime_snapshot['schema']) is str
             and runtime_snapshot['schema'] == 'development_sampling_cpu_runtime_snapshot_v1',
             'Original complete CPU runtime snapshot')
    files, profile = runtime_snapshot['files'], runtime_snapshot['profile']
    _require(type(files) is list and len(files) == 8, 'Exactly eight runtime files')
    runtime_paths, bindings = [], []
    for row in files:
        _require(type(row) is dict
                 and set(row) == {'binding', 'path', 'device', 'inode', 'size', 'mtime_ns'},
                 'Closed original runtime row')
        _binding(row['binding'], runtime=True)
        _require(type(row['path']) is str and row['path'] == row['binding']['path']
                 and all(type(row[key]) is int and row[key] > 0 for key in RUNTIME_FIELDS)
                 and row['size'] == row['binding']['bytes'], 'Original four-field runtime identity')
        runtime_paths.append(row['path']); bindings.append(row['binding'])
    _require(runtime_paths == sorted(set(runtime_paths)), 'Sorted unique runtime files')
    images = [Path(name) for name in runtime_paths if Path(name).is_absolute()]
    _require({name for name in runtime_paths if not Path(name).is_absolute()} == RUNTIME_RELATIVE
             and len(images) == 2 and images[0].parent == images[1].parent
             and {path.name for path in images} == {'python.exe', 'python39.dll'},
             'Original six relative runtime files and adjacent base images')
    profile_keys = {'schema', 'fixture_only', 'execution_ready', 'base_executable', 'base_version',
                    'launch_flags', 'worker_creation_flags', 'child_creation_flags',
                    'venv_config_binding', 'psutil_bindings', 'image_bindings'}
    _require(type(profile) is dict and set(profile) == profile_keys
             and type(profile['schema']) is str and profile['schema'] == 'development_sampling_cpu_runtime_v1'
             and profile['fixture_only'] is True and profile['execution_ready'] is False,
             'CPU-only base runtime profile remains a declaration')
    _require(type(profile['base_executable']) is str
             and profile['base_executable'] in runtime_paths
             and Path(profile['base_executable']).name == 'python.exe', 'Original base executable')
    _require(type(profile['base_version']) is list and profile['base_version'] == [3, 9, 13]
             and all(type(value) is int for value in profile['base_version'])
             and type(profile['launch_flags']) is list and profile['launch_flags'] == ['-I', '-S', '-B']
             and all(type(value) is str for value in profile['launch_flags'])
             and type(profile['worker_creation_flags']) is int and profile['worker_creation_flags'] == 12
             and type(profile['child_creation_flags']) is int and profile['child_creation_flags'] == 8,
             'Exact original base runtime metadata')
    _binding(profile['venv_config_binding'], runtime=True)
    _require(type(profile['psutil_bindings']) is list and len(profile['psutil_bindings']) == 5
             and type(profile['image_bindings']) is list and len(profile['image_bindings']) == 2,
             'Complete typed profile raw bindings')
    for binding in profile['psutil_bindings'] + profile['image_bindings']:
        _binding(binding, runtime=True)
    expected = {row['path']: row['binding'] for row in files}
    _require(profile['venv_config_binding'] == expected['.venv/pyvenv.cfg']
             and type(profile['psutil_bindings']) is list and profile['psutil_bindings'] ==
             [expected[name] for name in sorted(RUNTIME_RELATIVE - {'.venv/pyvenv.cfg'})]
             and type(profile['image_bindings']) is list and profile['image_bindings'] ==
             [expected[str(path)] for path in images], 'Profile joins the original eight raw bindings')
    _require(not set(paths) & set(runtime_paths), 'No source/runtime alias')
    return copy.deepcopy(source_rows), copy.deepcopy(runtime_snapshot), root, export_directory


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, *, directory=False):
    info = path.lstat()
    _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
             'Plain diagnostic source ancestry')
    _require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
             'Expected directory or regular diagnostic source')
    return info


def _load_frozen(row, root, *, execute=True):
    # Private module copies, no repository initializer or pyc execution.
    path = root / row['binding']['path']
    for ancestor in reversed(path.parents):
        _plain(ancestor, directory=True)
    before = _plain(path)
    _require(_identity(before) == row['identity'], 'Original measured-function source identity')
    with path.open('rb') as stream:
        _require(_identity(os.fstat(stream.fileno())) == row['identity'], 'Original opened source')
        raw = stream.read(row['binding']['bytes'] + 1)
        _require(_identity(os.fstat(stream.fileno())) == row['identity'], 'Stable opened source')
    _require(_identity(_plain(path)) == row['identity'] and len(raw) == row['binding']['bytes']
             and hashlib.sha256(raw).hexdigest() == row['binding']['sha256'], 'Exact raw source bytes')
    if not execute:
        return None
    module = types.ModuleType('_e202_guard_probe_' + row['binding']['sha256'])
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
    return module


def _require_runtime_code(runtime, original):
    # -B disables writing pyc, but does not guarantee an existing pyc was ignored.
    # Compare every source-defined function against the private raw compilation;
    # the canonical module's original psutil provenance registry stays untouched.
    def functions(module):
        return {name: value for name, value in module.__dict__.items()
                if type(value) is types.FunctionType and value.__module__ == module.__name__}
    expected, current = functions(original), functions(runtime)
    _require(expected and set(expected) == set(current)
             and all(current[name].__code__ == function.__code__
                     for name, function in expected.items()),
             'Canonical runtime functions match original raw-compiled source')
    return len(expected)


class _Timings:
    def __init__(self):
        self.rows = {}
        self.errors = []

    def call(self, name, operation, *args, **kwargs):
        start = None; failed = False
        try:
            start = time.perf_counter()
        except BaseException as error:
            self.errors.append(dict(component=name, type=type(error).__name__, message=str(error)[:1024]))
        try:
            return operation(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            # A timer error must not mask the native operation's primary error
            # or prevent its returned handle from reaching the ownership ledger.
            try:
                if start is not None:
                    elapsed = time.perf_counter() - start
                    _require(math.isfinite(elapsed) and elapsed >= 0, 'Finite diagnostic elapsed duration')
                    row = self.rows.setdefault(name, dict(seconds=[], failures=0))
                    row['seconds'].append(elapsed); row['failures'] += int(failed)
            except BaseException as error:
                self.errors.append(dict(component=name, type=type(error).__name__, message=str(error)[:1024]))

    def receipt(self):
        result = {}
        for name, row in sorted(self.rows.items()):
            values = sorted(row['seconds']); count = len(values)
            middle = count // 2
            median = values[middle] if count % 2 else (values[middle - 1] + values[middle]) / 2
            total = sum(values)
            result[name] = dict(calls=count, failures=row['failures'], min_seconds=values[0],
                                p50_seconds=median, max_seconds=values[-1], total_seconds=total,
                                mean_seconds=total / count)
        return result


class _KernelProbe:
    def __init__(self, api, timings, pid):
        self.api, self.timings, self.pid = api, timings, pid
        self.owned, self.close_ledger = {}, []

    def __getattr__(self, name):
        _require(name in ('OpenProcess', 'GetProcessId', 'GetProcessTimes', 'GetExitCodeProcess',
                         'CloseHandle'), 'Only original self-observer kernel functions')
        original = getattr(self.api[2], name)

        def invoke(*args):
            if name == 'OpenProcess':
                _require(args == (0x1000, False, self.pid), 'Self PID query-only non-inheritable OpenProcess')
            handle = None
            if name == 'CloseHandle':
                handle = int(args[0].value)
                _require(handle in self.owned and not self.owned[handle]['close_attempted'],
                         'Unique original observer handle close attempt')
                self.owned[handle]['close_attempted'] = True
            try:
                result = self.timings.call('nested.kernel.' + name, original, *args)
            except BaseException as error:
                if name == 'CloseHandle':
                    fact = self.owned[handle]
                    fact.update(close_handle_returned=None, close_handle_checked=False,
                                close_failure_type=type(error).__name__,
                                close_source='ORIGINAL_OBSERVER_FINALLY')
                    self.close_ledger.append(dict(fact))
                raise
            if name == 'OpenProcess' and result:
                handle = int(result)
                _require(handle not in self.owned, 'Fresh observer open has no retained handle alias')
                self.owned[handle] = dict(original_handle=handle, observer_pid=self.pid,
                                         access=0x1000, inheritable=False, close_attempted=False)
            if name == 'CloseHandle':
                fact = self.owned[handle]
                fact.update(close_handle_returned=bool(result), last_error=int(self.api[0].get_last_error()),
                            close_handle_checked=bool(result), close_source='ORIGINAL_OBSERVER_FINALLY')
                self.close_ledger.append(dict(fact))
                if result:
                    del self.owned[handle]
            return result
        return invoke

    def cleanup_unattempted(self):
        # Normally empty: original _observe_process owns its checked finally.
        errors = []
        c, w, k = self.api
        for handle, fact in list(self.owned.items()):
            if fact['close_attempted']:
                errors.append(dict(type='GuardCostError', message='Original close failed; no retry',
                                   original_handle=handle))
                continue
            fact['close_attempted'] = True
            try:
                returned = self.timings.call('nested.emergency.CloseHandle', k.CloseHandle, w.HANDLE(handle))
                fact.update(close_handle_returned=bool(returned), last_error=int(c.get_last_error()),
                            close_handle_checked=bool(returned), close_source='PROBE_FINALLY_UNATTEMPTED_ONLY')
                self.close_ledger.append(dict(fact))
                _require(bool(returned), 'Unattempted observer query handle cleanup must succeed')
                del self.owned[handle]
            except BaseException as error:
                errors.append(dict(type=type(error).__name__, message=str(error)[:1024], original_handle=handle))
        return errors


class _ProcessProbe:
    def __init__(self, process, timings):
        self.process, self.timings = process, timings

    def __getattr__(self, name):
        _require(name in ('create_time', 'exe', 'ppid', 'cmdline', 'memory_info'),
                 'Only original self-observer psutil methods')
        original = getattr(self.process, name)
        def invoke():
            return self.timings.call('nested.psutil.' + name, original)
        return invoke


class _PsutilProbe:
    def __init__(self, psutil, timings, pid):
        self.psutil, self.timings, self.pid = psutil, timings, pid

    def Process(self, pid):
        _require(type(pid) is int and pid == self.pid, 'Only fresh current-process observer')
        process = self.timings.call('nested.psutil.Process_construct', self.psutil.Process, pid)
        return _ProcessProbe(process, self.timings)


def measure_guard_cost(source_rows, runtime_snapshot, *, root, export_directory, iterations=ITERATIONS):
    """Run exactly 64 explicit CPU rounds; return observation-only measurements.

    No caller callback, PID, native API, Job, owner descriptor, or capability is
    accepted. NativeQPC is queried without minting any owner/deadline. Runtime
    setup uses its original full snapshot and raw loader, not a rebuilt profile.
    Any failure is re-raised unchanged with guard_cost_partial_receipt attached.
    """
    sources, snapshot, root, export_directory = _validate_inputs(
        source_rows, runtime_snapshot, root, export_directory, iterations)
    _require(os.name == 'nt', 'Windows current-process CPU observation only')
    cpu_start = time.perf_counter(); cpu_deadline = cpu_start + CPU_WALL_SECONDS
    _require(math.isfinite(cpu_start) and math.isfinite(cpu_deadline), 'Finite CPU diagnostic timer')
    timings = _Timings(); rows = {row['binding']['path']: row for row in sources}
    facts = dict(schema=SCHEMA, status='CPU_COMPONENT_DIAGNOSTIC_PENDING', iterations=ITERATIONS,
                 rounds_completed=0, timing_clock='perf_counter_DIAGNOSTIC_ONLY',
                 source_files=len(sources), runtime_files=len(snapshot['files']),
                 measured_source_bindings=copy.deepcopy(list(FROZEN_BINDINGS)),
                 actual_authority=False, execution_ready=False, model_calls=0, field_calls=0,
                 gpu_calls=0, process_launches=0, jobs_created=0, capability_consumptions=0,
                 scientific_completion=False, training_authorized=False, ttl_extended=False,
                 original_guard_executed=False, nested_timings_are_not_additive=True,
                 observer_scope='CURRENT_DIAGNOSTIC_PROCESS_ONLY',
                 omitted_actual_guard_components=['original_parent_worker_pair', 'Job_membership',
                     'Job_member_list', 'duplicated_QUERY_flags', 'owned_STOP', 'execution_deadline',
                     'allowed_sys_path', 'live_concurrent_publication'],
                 export_directory=str(export_directory), export_scope='CURRENT_ARCHIVED_E201_DIRECTORY',
                 original_live_export_state_reconstructed=False, filesystem_snapshot_atomic=False,
                 setup_raw_binding_checks_excluded_from_component_timings=True,
                 cpu_wall_seconds=CPU_WALL_SECONDS, self_rss_cap_bytes=SELF_RSS_BYTES,
                 cpu_start_perf_counter=cpu_start, cpu_deadline_perf_counter=cpu_deadline,
                 cpu_deadline_anchor='ONCE_BEFORE_SETUP', cpu_deadline_extended=False,
                 cpu_deadline_check_scope='SETUP_BOUNDARIES_AND_EVERY_ROUND_AND_SELF_OBSERVER_RETURN',
                 cpu_timer_execution_authority=False, blocking_calls_interruptible=False,
                 operating_system_watchdog_used=False, self_peak_observed_rss_bytes=0,
                 rss_observation_scope='ORIGINAL_SELF_OBSERVER_RETURN_ONLY_NOT_SETUP_OR_BLOCKING_CALLS',
                 cleanup_failures=[], primary_failure=None)
    probe = None; primary = None
    def cpu_checkpoint(label):
        now = time.perf_counter()
        _require(math.isfinite(now) and now >= cpu_start, 'Finite monotonic CPU diagnostic timer')
        facts['cpu_last_checkpoint'] = dict(label=label, elapsed_seconds=now - cpu_start)
        _require(now < cpu_deadline, 'Fixed 60-second cooperative CPU diagnostic limit exhausted')
    try:
        cpu_checkpoint('setup_before')
        modules = {}
        for binding in FROZEN_BINDINGS:
            cpu_checkpoint('source_load_before')
            modules[binding['path']] = timings.call('setup.load.' + binding['path'],
                                                    _load_frozen, rows[binding['path']], root)
            cpu_checkpoint('source_load_after')
        identity = modules['assets/development_sampling_identity_pass_v1.py']
        qpc = modules['assets/development_sampling_qpc_contract_v1.py']
        clock_module = modules['assets/development_sampling_owned_clock_v1.py']
        native = modules['assets/development_sampling_native_custody_v3.py']
        # Only the canonical registry loads psutil. The private source copy is
        # solely a code comparison reference; its _OWNED is never accessed.
        from assets import development_sampling_cpu_runtime_v1 as runtime
        runtime_path = str(root / 'assets/development_sampling_cpu_runtime_v1.py')
        _require(type(runtime) is types.ModuleType and runtime.__file__ == runtime_path
                 and getattr(getattr(runtime, '__spec__', None), 'origin', None) == runtime_path,
                 'Canonical original runtime module and registry')
        facts['canonical_runtime_function_count'] = _require_runtime_code(
            runtime, modules['assets/development_sampling_cpu_runtime_v1.py'])
        facts['canonical_runtime_code_matches_frozen_copy'] = True
        cpu_checkpoint('canonical_runtime_verified')
        support = modules['assets/development_sampling_native_reference_support_v2.py']
        runtime._validate_snapshot(snapshot, root)
        identity._validated_plan(sources, snapshot['files'], root)
        psutil, runtime_receipt = timings.call('setup.bound_psutil_load', runtime.load_psutil,
                                              snapshot['profile'], snapshot, root=root)
        facts['runtime_load_receipt'] = runtime_receipt
        cpu_checkpoint('bound_psutil_load_after')
        api = timings.call('setup.original_windows_api', native._windows)
        cpu_checkpoint('windows_api_after')
        pid = os.getpid(); facts['observer_pid'] = pid
        probe = _KernelProbe(api, timings, pid)
        observed_api = (api[0], api[1], probe)
        observed_psutil = _PsutilProbe(psutil, timings, pid)

        # Wrap only this raw-loaded module copy's private fixed native factory.
        original_factory = clock_module._load_native_api
        def timed_clock_factory():
            original = timings.call('nested.qpc.native_api_load', original_factory)
            wrapped = {}
            for name in ('counter', 'frequency', 'identity'):
                function = original[name]
                def invoke(function=function, name=name):
                    return timings.call('nested.qpc.' + name, function)
                wrapped[name] = invoke
            return wrapped
        clock_module._load_native_api = timed_clock_factory
        clock = clock_module.NativeQPC(); initial_domain = None; last_tick = None
        original_plain = support.plain
        plain_counts = dict(directory=0, file=0)
        def timed_plain(path, directory=False):
            plain_counts['directory' if directory else 'file'] += 1
            return timings.call('nested.export.plain_directory' if directory else 'nested.export.plain_file',
                                original_plain, path, directory=directory)
        support.plain = timed_plain
        export_values = []; first_identity = None; plain_rounds = []
        for index in range(ITERATIONS):
            cpu_checkpoint('round_' + str(index + 1) + '_before')
            round_plain_start = dict(plain_counts)
            facts['identity_pass_last_result'] = timings.call('component.identity_pass',
                identity.identity_pass, sources, snapshot['files'], root=root)
            for position in ('before', 'after'):
                sample = timings.call('component.qpc_sample_' + position, clock.sample)
                qpc.validate_sample(sample)
                domain = tuple(sample[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz'))
                _require(initial_domain is None or domain == initial_domain, 'Diagnostic QPC domain stable')
                _require(last_tick is None or sample['tick'] >= last_tick, 'Diagnostic QPC monotonic')
                initial_domain, last_tick = domain, sample['tick']
                facts['qpc_sample_last'] = sample
                facts['qpc_receipt_last'] = timings.call('component.clock_receipt_' + position,
                                                        native._clock_receipt, clock, sample)
            cpu_checkpoint('self_observer_before')
            observed, argv, rss = timings.call('component.process_self', native._observe_process,
                                               observed_psutil, observed_api, pid)
            _require(first_identity is None or observed == first_identity, 'Same self process identity')
            first_identity = observed
            facts['self_observation_last'] = dict(identity=observed, argv_items=len(argv), rss_bytes=rss)
            facts['self_peak_observed_rss_bytes'] = max(facts['self_peak_observed_rss_bytes'], rss)
            _require(type(rss) is int and 0 <= rss <= SELF_RSS_BYTES,
                     'Returned self-process RSS remains within fixed CPU diagnostic cap')
            cpu_checkpoint('self_observer_after_original_finally_close')
            exported = timings.call('component.export_bytes', support.export_bytes, export_directory)
            _require(type(exported) is int and 0 <= exported + support.SEAL_RESERVE <=
                     support.CAPS['raw_export_bytes'], 'Archived diagnostic export remains within original cap')
            export_values.append(exported)
            plain_rounds.append({key: plain_counts[key] - round_plain_start[key] for key in plain_counts})
            _require(not timings.errors, 'Diagnostic timer observations failed')
            cpu_checkpoint('round_' + str(index + 1) + '_after')
            facts['rounds_completed'] = index + 1
        facts['archived_export'] = dict(min_bytes=min(export_values), max_bytes=max(export_values),
            samples=len(export_values), per_round_plain_calls=dict(
                directory=plain_counts['directory'] / ITERATIONS,
                file=plain_counts['file'] / ITERATIONS), plain_calls_total=copy.deepcopy(plain_counts),
            per_round_plain_min={key: min(row[key] for row in plain_rounds) for key in plain_counts},
            per_round_plain_max={key: max(row[key] for row in plain_rounds) for key in plain_counts},
            per_round_counts_are_average=True, original_live_file_count_known=False)
        facts['qpc_sample_calls_expected'] = 2 * ITERATIONS
        facts['original_observer_fresh_Process_per_round'] = True
        facts['psutil_create_time_may_use_original_Process_internal_cache'] = True
        facts['psutil_ppid_includes_original_windows_ppid_map'] = True
        facts['status'] = 'PASS_CPU_COMPONENT_DIAGNOSTIC_ONLY'
    except BaseException as error:
        primary = error
        facts['status'] = 'FAIL_CPU_COMPONENT_DIAGNOSTIC'
        facts['primary_failure'] = dict(type=type(error).__name__, message=str(error)[:2048])
    finally:
        if probe is not None:
            facts['cleanup_failures'] = probe.cleanup_unattempted()
            facts['observer_close_ledger'] = copy.deepcopy(probe.close_ledger)
            facts['observer_unclosed_handles'] = copy.deepcopy(list(probe.owned.values()))
            if probe.owned or facts['cleanup_failures']:
                facts['status'] = 'FAIL_CPU_COMPONENT_DIAGNOSTIC'
                if primary is None:
                    primary = GuardCostError('Original diagnostic observer handle cleanup failed')
                    facts['primary_failure'] = dict(type=type(primary).__name__, message=str(primary))
        facts['timings'] = timings.receipt()
        facts['timing_observation_failures'] = copy.deepcopy(timings.errors)
        try:
            cpu_end = time.perf_counter()
            _require(math.isfinite(cpu_end) and cpu_end >= cpu_start, 'Finite diagnostic terminal timer')
            facts['cpu_end_perf_counter'] = cpu_end
            facts['cpu_elapsed_seconds'] = cpu_end - cpu_start
        except BaseException as error:
            facts['timing_observation_failures'].append(dict(component='terminal_cpu_elapsed',
                type=type(error).__name__, message=str(error)[:1024]))
            facts['status'] = 'FAIL_CPU_COMPONENT_DIAGNOSTIC'
            if primary is None:
                primary = error
                facts['primary_failure'] = dict(type=type(error).__name__, message=str(error)[:2048])
    if primary is not None:
        primary.guard_cost_partial_receipt = copy.deepcopy(facts)
        raise primary
    return facts


def describe():
    return dict(schema=SCHEMA, default_file_reads=0, default_native_calls=0,
                default_clock_samples=0, process_launches=0, jobs_created=0,
                iterations=ITERATIONS, explicit_call_required=True, actual_authority=False,
                cpu_wall_seconds=CPU_WALL_SECONDS, self_rss_cap_bytes=SELF_RSS_BYTES,
                blocking_calls_interruptible=False, operating_system_watchdog_used=False,
                execution_ready=False, model_calls=0, field_calls=0, gpu_calls=0,
                ttl_extended=False, scientific_completion=False,
                nested_timings_are_not_additive=True, export_scope='CURRENT_ARCHIVED_E201_DIRECTORY')
