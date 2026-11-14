"""Source-bound synthetic guard replay; no original module is imported or run.

Logical ticks and fake observations test source order and veto/partial behavior.
They are not native elapsed time, fresh process facts, physical release, or
admission. The default production guard and cleanup remain unchanged.
"""
import ast
import builtins
import copy
import hashlib
import math
import re
import types
from pathlib import PureWindowsPath

SCHEMA = 'development_sampling_full_guard_protocol_v1'
SOURCE_NAMES = (
    'assets/development_sampling_native_model_init_bootstrap_v10.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
    'assets/development_sampling_native_model_init_parent_v10.py',
    'assets/development_sampling_cleanup_ledger_shield_v1.py')
CASE_NAMES = ('success_no_wait', 'success_two_wait', 'typed_stop_budget_veto',
    'inclusive_deadline_veto', 'identity_or_birth_veto', 'query_or_resource_veto',
    'parent_unshielded_ledger_failure', 'parent_shielded_ledger_failure')
_ORIGINAL = ((54316, 'c2d828e5a27a0c6ffa6a515877bbf125aabb86756758d1843657ee9b7de44b71'),
    (6952, '2dde5e1b0ffdf6c25d41beff7accc7e7b54f90752596806ef6bae6f96ffdf0a4'),
    (3018, '065ee5575799692759eb2f1df344eb74584c6f3d91e563411ad2fb20eb5b8799'),
    (39029, '662b3b78924df99c37a9c620b495ee2dcb0954dcff70227df4aefc7ff32e0abd'))
_BOOT_FUNCTIONS = ('require', '_sample', '_stop', '_check', '_identity_checks', '_process_observation')
_CONFIG = {'ticks', 'members', 'stop', 'failures', 'identities', 'argv', 'rss', 'flags',
    'in_job', 'export_bytes', 'sys_path', 'failure', 'framework_enabled', 'descriptor'}
_SAFE = {name: getattr(builtins, name) for name in ('__build_class__', 'object', 'property',
    'type', 'dict', 'list', 'tuple', 'set', 'str', 'int', 'float', 'bool', 'len', 'range',
    'all', 'any', 'max', 'min', 'sorted', 'callable', 'getattr', 'hasattr', 'BaseException',
    'RuntimeError', 'ValueError', 'FileNotFoundError')}


def source_names():
    return SOURCE_NAMES


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', synthetic_only=True,
        original_module_top_levels_executed=False, registration_attempts=0,
        native_calls=0, process_launches=0, model_calls=0, gpu_calls=0,
        actual_authority=False, production_wired=False, checkpoint_payload_reads=0,
        timing_kind='SCRIPTED_LOGICAL_TICKS_NOT_NATIVE_ELAPSED', case_names=list(CASE_NAMES),
        monitor_full_gate_count=5, monitor_full_gate_count_kind='STATIC_SOURCE_GRAPH_ONLY',
        monitor_full_gate_count_replayed=False, native_callback_cost_projection=False,
        actual_handles_created=False, fixture_integer_handles_are_synthetic=True,
        full_context_validation_replayed=False, live_entry_terminal_gate_replayed=False)


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _error(error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(type=type(error).__name__, message=message)


def _json(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if type(value) in (list, tuple):
        return [_json(item) for item in value]
    if type(value) is dict:
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, BaseException):
        return _error(value)
    return dict(synthetic_unserialized_type=type(value).__name__)


def _nodes(tree, names, *, method=None):
    found = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    result = []
    for name in names:
        _need(name in found, 'Exact source definition missing: ' + name)
        result.append(copy.deepcopy(found[name]))
    if method is not None:
        owner, name = method
        members = [node for node in found[owner].body if isinstance(node, ast.FunctionDef) and node.name == name]
        _need(len(members) == 1, 'Exact original cleanup clock method required')
        result.append(copy.deepcopy(members[0]))
    return result


def _constants(tree, names):
    found = {node.targets[0].id: node for node in tree.body if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    result = []
    for name in names:
        _need(name in found, 'Exact source constant missing: ' + name)
        node = found[name]
        for member in ast.walk(node.value):
            _need(isinstance(member, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.BinOp,
                ast.LShift, ast.Sub, ast.Add, ast.Load, ast.Call, ast.Name, ast.keyword)),
                'Closed constant expression required')
            if isinstance(member, ast.Name):
                _need(member.id == 'dict', 'Only literal dictionary constructor allowed')
            if isinstance(member, ast.Call):
                _need(isinstance(member.func, ast.Name) and member.func.id == 'dict', 'Pure constant only')
        result.append(copy.deepcopy(node))
    return result


def _compile(nodes, path, globals_):
    for node in nodes:
        for member in ast.walk(node):
            _need(not isinstance(member, (ast.Import, ast.AsyncFunctionDef)), 'No dynamic original import')
            if isinstance(member, ast.ImportFrom):
                _need(member.module == 'assets' and member.level == 0 and all(alias.name in (
                    'development_sampling_identity_plan_v1', 'development_sampling_process_observer_v1',
                    'development_sampling_worker_singleton_barrier_v1', 'development_sampling_qpc_contract_v1',
                    'development_sampling_native_custody_v3') for alias in member.names), 'Closed inline import map')
            if isinstance(member, ast.Attribute):
                error_type_label = (member.attr == '__name__' and isinstance(member.value, ast.Call)
                    and isinstance(member.value.func, ast.Name) and member.value.func.id == 'type'
                    and len(member.value.args) == 1 and not member.value.keywords
                    and isinstance(member.value.args[0], ast.Name) and member.value.args[0].id == 'error')
                _need(not member.attr.startswith('__') or error_type_label, 'No object capability traversal')
            if isinstance(member, ast.Name):
                _need(member.id not in ('open', 'eval', 'exec', 'compile', '__import__'), 'No source I/O or loader')
            if isinstance(member, (ast.FunctionDef, ast.ClassDef)):
                _need(not member.decorator_list or all(isinstance(d, ast.Name) and d.id == 'property'
                    for d in member.decorator_list), 'Closed pure definition decorators')
    namespace = dict(globals_, __builtins__=dict(_SAFE, __import__=globals_.get('_import')), __name__='_synthetic_bound')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), namespace)
    return namespace


def load_bound_sources(payloads, bindings):
    """Bind provided bytes only. No filesystem reads, original imports, or handles."""
    _need(type(payloads) is dict and type(bindings) is dict
        and set(payloads) == set(bindings) == set(SOURCE_NAMES), 'Exact five-source closed bundle')
    trees, saved = {}, {}
    for index, path in enumerate(SOURCE_NAMES):
        raw, binding = payloads[path], bindings[path]
        _need(type(raw) is bytes and 0 < len(raw) <= 128 << 10 and type(binding) is dict
            and set(binding) == {'path', 'bytes', 'sha256'} and binding['path'] == path
            and type(binding['bytes']) is int and binding['bytes'] == len(raw)
            and type(binding['sha256']) is str and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Exact raw source binding')
        if index < 4:
            _need((len(raw), binding['sha256']) == _ORIGINAL[index], 'Immutable original source required')
        trees[path] = ast.parse(raw.decode('utf8'), filename=path)
        saved[path] = dict(binding)
    boot, qpc, barrier, parent, shield = [trees[path] for path in SOURCE_NAMES]
    selected = (
        _constants(boot, ('PARENT', 'STOP_SCHEMA', 'CAPS', 'DIAGNOSTIC_CAPS', 'PROCESS_PARENT_QUERY_RECEIPT_CAP'))
            + _nodes(boot, _BOOT_FUNCTIONS, method=('NativeWorkerObservation', 'cleanup_sample')),
        _constants(qpc, ('BACKEND', 'SCHEMA', 'CLEANUP_SCHEMA', 'MAX_TICK', 'SAMPLE_KEYS', 'DESCRIPTOR_KEYS'))
            + _nodes(qpc, ('QPCContractError', 'require', 'integer', 'keys', 'validate_sample', 'validate_descriptor', 'require_domain')),
        _constants(barrier, ('SCHEMA', 'MAX_BARRIER_ITERATIONS', 'WAIT_SECONDS'))
            + _nodes(barrier, ('SingletonBarrierError', '_require', '_pid', '_members', 'wait_singleton')),
        _nodes(parent, ('_require', '_cleanup_original')),
        _constants(shield, ('SCHEMA',)) + _nodes(shield, ('CleanupAttempt', '_error', 'cleanup_with_guarded_ledger')))
    # Compile only pure definitions/constants; source-origin lines remain intact.
    q = _compile(selected[1], SOURCE_NAMES[1], dict(math=math, re=re))
    b = _compile(selected[2], SOURCE_NAMES[2], {})
    s = _compile(selected[4], SOURCE_NAMES[4], {})
    return types.SimpleNamespace(bindings=saved, nodes=selected, qpc=types.SimpleNamespace(**q),
        barrier=types.SimpleNamespace(**b), shield=types.SimpleNamespace(**s), source_map=[
            dict(path=path, definitions=[dict(name=getattr(node, 'name', node.targets[0].id if isinstance(node, ast.Assign) else ''),
                start_line=node.lineno, end_line=node.end_lineno,
                ast_sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf8')).hexdigest())
                for node in nodes]) for path, nodes in zip(SOURCE_NAMES, selected)])


class _Box:
    def __init__(self):
        self.value = 0


class SyntheticGuard:
    """Own fake record; it is never a NativeWorkerObservation or live registry entry."""
    def __init__(self, bundle, config=None):
        config = {} if config is None else config
        _need(type(config) is dict and set(config) <= _CONFIG, 'Closed synthetic configuration')
        self.config, self.bundle = config, bundle
        self.trace, self.leaf_counts, self.last_error = [], {}, None
        self._indices, self._current_stop = {}, None
        self.root = PureWindowsPath('C:/synthetic/DiffSHEG')
        sample = dict(backend='WINDOWS_QPC_RAW_V1', host_id='a' * 64,
            boot_id='00000000-0000-0000-0000-000000000000', frequency_hz=10, tick=100)
        descriptor = dict(schema=bundle.qpc.SCHEMA, **{k: sample[k] for k in sample if k != 'tick'},
            owner_nonce='b' * 32, owner_pid=100, owner_create_time=1.0,
            owner_start_tick=100, owner_deadline_tick=9100, wall_seconds=900)
        descriptor = copy.deepcopy(config.get('descriptor', descriptor))
        owner = dict(pid=100, native_create_time_100ns=10000, image='synthetic-python', parent_pid=99)
        worker = dict(pid=101, native_create_time_100ns=10100, image='synthetic-python', parent_pid=100)
        command = ['synthetic-python', '-I', '-S', '-B', 'synthetic-worker.py']
        ctx = dict(descriptor=descriptor, owner=owner, worker=worker, command=command)
        self.clock = types.SimpleNamespace(sample=lambda: self._leaf('clock.sample', self._sample_value))
        k = types.SimpleNamespace(GetCurrentProcess=lambda: 101,
            GetHandleInformation=lambda handle, flags: self._leaf('query.flags', lambda: self._flags(flags)))
        c = types.SimpleNamespace(byref=lambda value: value,
            set_last_error=lambda value: self._leaf('query.set_last_error', lambda: None))
        api = (c, types.SimpleNamespace(DWORD=_Box, HANDLE=lambda value: value), k)
        native = types.SimpleNamespace(_clock_receipt=lambda clock, value: self._leaf('clock.receipt',
            lambda: dict(synthetic_only=True, sample=copy.deepcopy(value))),
            _in_job=lambda api, process, query: self._leaf('native.in_job', self._in_job),
            _member_ids=lambda api, query: self._leaf('native.members', lambda: self._next('members', [[101]])))
        psutil = types.SimpleNamespace(Process=lambda pid: types.SimpleNamespace(memory_info=lambda:
            types.SimpleNamespace(rss=self._leaf('rss', lambda: self.config.get('rss', 1024)))))
        self.state = dict(context=ctx, clock=self.clock, qpc=bundle.qpc, last_tick=100, last_sample=sample,
            native=native, api=api, psutil=psutil, pid=101, query=7, protocol=dict(runtime_profile=dict(base_executable='synthetic-python')),
            support=types.SimpleNamespace(SEAL_RESERVE=256 << 10), identity_plan='SYNTHETIC_DECLARATION_ONLY',
            identity_pass_invocations=0, identity_pass_last_result=None, process_observer_invocations=0,
            process_parent_query_receipts=[], trace=[], failure=config.get('failure'), closed=False,
            frameworks_enabled=config.get('framework_enabled', False), peak_rss_bytes=0,
            stop_observation=None, singleton_barrier_last=None, singleton_barrier_calls=0,
            clock_api=None, cleanup_clock_failures=[])
        metadata = types.SimpleNamespace(check_plan=lambda plan: self._leaf('identity.check_plan',
            lambda: dict(synthetic_only=True, actual_authority=False, observed_plan=plan)))
        observer = types.SimpleNamespace(observe_process_with_receipt=lambda psutil, api, pid: self._observe(pid))
        self.modules = dict(development_sampling_identity_plan_v1=metadata,
            development_sampling_process_observer_v1=observer, development_sampling_worker_singleton_barrier_v1=bundle.barrier,
            development_sampling_qpc_contract_v1=bundle.qpc, development_sampling_native_custody_v3=native)
        globals_ = dict(copy=copy, os=types.SimpleNamespace(getpid=lambda: 101), ROOT=self.root,
            sys=types.SimpleNamespace(path=config.get('sys_path', ['synthetic-base', str(self.root)])),
            _BOOT=dict(initial_sys_path=('synthetic-base',)), OUT=self, _import=self._import,
            time=types.SimpleNamespace(sleep=lambda seconds: self._leaf('sleep', lambda: seconds)),
            capture_metadata=lambda name: self._leaf('stop.capture', lambda: dict(value=copy.deepcopy(self._current_stop),
                binding=dict(path='SYNTHETIC/STOP.json', bytes=0, sha256=None), synthetic_only=True)),
            export_bytes=lambda: self._leaf('export_bytes', lambda: config.get('export_bytes', 0)),
            _record=lambda receiver: self._record(receiver))
        self.bound = _compile(bundle.nodes[0], SOURCE_NAMES[0], globals_)

    def _record(self, receiver):
        _need(receiver is self, 'Only this synthetic receiver')
        return self.state

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        _need(name == 'assets' and level == 0 and fromlist and all(item in self.modules for item in fromlist),
            'Only explicit synthetic inline imports')
        return types.SimpleNamespace(**{item: self.modules[item] for item in fromlist})

    def _next(self, name, default):
        values = self.config.get(name, default)
        _need(type(values) is list and 0 < len(values) <= 64, 'Bounded scripted list: ' + name)
        index = self._indices.get(name, 0)
        self._indices[name] = index + 1
        return copy.deepcopy(values[min(index, len(values) - 1)])

    def _leaf(self, stage, operation):
        _need(len(self.trace) < 4096, 'Bounded synthetic leaf trace')
        counts = self.leaf_counts.setdefault(stage, dict(attempted=0, returned=0))
        counts['attempted'] += 1
        row = dict(stage=stage, sequence=len(self.trace) + 1, attempted=True, returned=False)
        self.trace.append(row)
        try:
            failure = self.config.get('failures', {}).get(stage)
            if type(failure) is list:
                _need(0 < len(failure) <= 64, 'Bounded failure script')
                failure = failure[min(counts['attempted'] - 1, len(failure) - 1)]
            if failure is not None:
                _need(isinstance(failure, BaseException), 'Explicit synthetic exception object')
                raise failure
            value = operation()
            counts['returned'] += 1
            row.update(returned=True, value=_json(value))
            return value
        except BaseException as error:
            row['failure'] = _error(error)
            raise

    def _sample_value(self):
        value = self._next('ticks', [100 + i for i in range(1, 65)])
        if type(value) is dict:
            return value
        return dict(backend='WINDOWS_QPC_RAW_V1', host_id='a' * 64,
            boot_id='00000000-0000-0000-0000-000000000000', frequency_hz=10, tick=value)

    def _observe(self, pid):
        role = 'OWNER' if pid == 100 else 'WORKER'
        def operation():
            identity = self.config.get('identities', {}).get(role, self.state['context'][role.lower()])
            argv = (['synthetic-python', '-I', '-S', '-B', str(self.root / self.bound['PARENT']),
                '--native-model-init-parent'] if role == 'OWNER' else self.state['context']['command'])
            argv = self.config.get('argv', {}).get(role, argv)
            return (copy.deepcopy(identity), copy.deepcopy(argv), self.config.get('rss', 1024)), dict(synthetic_only=True, returned=True)
        return self._leaf('observer.' + role, operation)

    def _in_job(self):
        _need(self.config.get('in_job', True) is True, 'Synthetic Job membership veto')
        return True

    def _flags(self, flags):
        flags.value = self.config.get('flags', 0)
        return True

    def __truediv__(self, name):
        _need(name == 'STOP.json', 'Only synthetic STOP path')
        return self

    def lstat(self):
        def operation():
            stop = self.config.get('stop')
            if type(stop) is list:
                stop = self._next('stop', [])
            if stop is None or stop == 'absent':
                raise FileNotFoundError('Synthetic absent STOP')
            if stop is True:
                stop = dict(schema=self.bound['STOP_SCHEMA'], owner_nonce=self.state['context']['descriptor']['owner_nonce'],
                    owner_pid=100, owner_native_create_time_100ns=10000, stop=True)
            self._current_stop = stop
            return dict(synthetic_only=True)
        return self._leaf('stop.lstat', operation)

    def check(self, label='synthetic'):
        try:
            return self.bound['_check'](self.state, label)
        except BaseException as error:
            self.last_error = error
            raise

    def cleanup_sample(self, label='synthetic_cleanup'):
        try:
            return self.bound['cleanup_sample'](self, label)
        except BaseException as error:
            self.last_error = error
            raise

    def receipt(self):
        fields = ('context', 'last_tick', 'last_sample', 'clock_api', 'failure', 'cleanup_clock_failures',
            'identity_pass_invocations', 'identity_pass_last_result', 'process_observer_invocations',
            'process_parent_query_receipts', 'singleton_barrier_last', 'singleton_barrier_calls',
            'peak_rss_bytes', 'stop_observation', 'trace')
        return dict(schema=SCHEMA, synthetic_only=True, actual_authority=False,
            state=_json({name: self.state[name] for name in fields}), trace=copy.deepcopy(self.trace),
            leaf_counts=copy.deepcopy(self.leaf_counts), last_error=None if self.last_error is None else _error(self.last_error),
            original_registration_bypassed_for_synthetic_record=True, physical_release_certified=False)


def build_synthetic_guard(bundle, *, config=None):
    return SyntheticGuard(bundle, config)


def _parent_case(name, bundle, config):
    config = dict(config)
    failures = dict(config.get('failures', {}))
    failures.setdefault('clock.sample', RuntimeError('synthetic cleanup clock failure'))
    failures.setdefault('parent.remember', OSError('synthetic ledger callback failure'))
    config['failures'] = failures
    guard = build_synthetic_guard(bundle, config=config)
    call = guard._leaf
    job = types.SimpleNamespace(handle=7, hard_stop=lambda: call('parent.job.hard_stop', lambda: True),
        close=lambda: call('parent.job.close', lambda: dict(synthetic_only=True, close_returned=True)))
    process = types.SimpleNamespace(wait=lambda timeout: call('parent.popen.wait', lambda: 0),
        poll=lambda: call('parent.popen.poll', lambda: 0), kill=lambda: call('parent.popen.kill', lambda: None))
    debug = types.SimpleNamespace(job_stop=None, cleanup_drained=False,
        begin_cleanup=lambda descriptor, wait_deadline: call('parent.debug.begin', lambda: None),
        drain_cleanup=lambda: call('parent.debug.drain', lambda: dict(synthetic_only=True)),
        observe_original_exit=lambda cleanup: call('parent.debug.exit', lambda: dict(synthetic_only=True)),
        close_owned_queries_after_failed_drain=lambda: call('parent.debug.query_closes', lambda: dict(synthetic_only=True)))
    closer = types.SimpleNamespace(close_original_popen_handle=lambda p: call('parent.popen.close',
        lambda: dict(synthetic_only=True, close_returned=True)))
    native = types.SimpleNamespace(_member_ids=lambda api, handle: call('parent.job.members', lambda: []),
        _job=lambda j: dict(api='SYNTHETIC_ORACLE'), original_worker_close_binding=lambda j, p: 'SYNTHETIC_BINDING')
    guard.modules['development_sampling_native_custody_v3'] = native
    globals_ = dict(copy=copy, _import=guard._import,
        time=types.SimpleNamespace(monotonic=lambda: call('parent.monotonic', lambda: 1.0),
            sleep=lambda seconds: call('parent.sleep', lambda: None)))
    bound = _compile(bundle.nodes[3], SOURCE_NAMES[3], globals_)
    original = bound['_cleanup_original']
    remember = lambda stage, error: call('parent.remember', lambda: None)
    result, escaped = None, None
    try:
        if name == 'parent_shielded_ledger_failure':
            result = bundle.shield.cleanup_with_guarded_ledger(original, process, job,
                'SYNTHETIC_BINDING', closer, remember, debug, guard.clock, guard.state['context']['descriptor'],
                attempt=bundle.shield.CleanupAttempt())
        else:
            result = original(process, job, 'SYNTHETIC_BINDING', closer, remember,
                debug, guard.clock, guard.state['context']['descriptor'])
    except BaseException as error:
        escaped = error
    trace = guard.receipt()
    later = ['parent.job.hard_stop', 'parent.debug.drain', 'parent.debug.exit', 'parent.popen.wait',
        'parent.popen.poll', 'parent.popen.close', 'parent.job.members', 'parent.job.close']
    attempted = [row['stage'] for row in guard.trace]
    if name == 'parent_unshielded_ledger_failure':
        matches = escaped is failures['parent.remember'] and result is None and not any(stage in attempted for stage in later)
    else:
        matches = (escaped is None and type(result) is dict and result.get('ledger_shield_status') == 'RETURNED_WITH_LEDGER_FAILURES'
            and result['ledger_shield']['first_observed_cleanup_failure'] == dict(stage='original_cleanup_clock',
                **_error(failures['clock.sample'])) and result['ledger_shield']['ledger_callback_attempts'] == 1
            and result['ledger_shield']['ledger_callback_returned'] == 0
            and [stage for stage in attempted if stage in later] == later)
    return dict(name=name, synthetic_only=True, actual_authority=False, operation_returned=escaped is None,
        facts=_json(result), error=None if escaped is None else _error(escaped), receipt=trace,
        outcome_matches_expected=matches, physical_release_certified=False,
        incomplete_cleanup_facts_unknown=result is None, original_execution_failure_unknown=True)


def run_case(name, bundle, *, config=None):
    """Fixed source-order cases; a surprise exception never becomes replay PASS."""
    _need(type(name) is str and name in CASE_NAMES, 'Fixed synthetic case name')
    _need(config is None or type(config) is dict, 'Plain synthetic case configuration')
    config = {} if config is None else dict(config)
    if name.startswith('parent_'):
        return _parent_case(name, bundle, config)
    defaults = {
        'success_no_wait': {}, 'success_two_wait': dict(members=[[101, 103], [101, 103], [101]]),
        'typed_stop_budget_veto': dict(stop=True), 'inclusive_deadline_veto': dict(ticks=[2500]),
        'identity_or_birth_veto': dict(identities={'WORKER': dict(pid=101, native_create_time_100ns=999,
            image='synthetic-python', parent_pid=100)}), 'query_or_resource_veto': dict(flags=1)}
    guard = build_synthetic_guard(bundle, config=defaults[name] | config)
    returned, error = None, None
    try:
        returned = guard.check(name)
    except BaseException as caught:
        error = caught
    expected = {'typed_stop_budget_veto': 'OWNED_STOP',
        'inclusive_deadline_veto': 'Original inclusive model-init deadline expired; never renewed',
        'identity_or_birth_veto': 'Original live owner/worker native births/images/argv',
        'query_or_resource_veto': 'Original non-inheritable query handle'}
    if name.startswith('success_'):
        waits = 2 if name == 'success_two_wait' else 0
        matches = error is None and type(returned) is float and returned > 0 and guard.state['failure'] is None
        matches = matches and guard.state['singleton_barrier_last']['waits'] == waits
    else:
        matches = type(error) is RuntimeError and str(error) == expected[name] and guard.state['failure'] is not None
    return dict(name=name, synthetic_only=True, actual_authority=False, operation_returned=error is None,
        remaining_original_seconds=returned, error=None if error is None else _error(error),
        outcome_matches_expected=bool(matches), receipt=guard.receipt(), scientific_completion=False,
        physical_release_certified=False)
