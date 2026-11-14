"""Seven fixture repair diagnostics bound to the frozen failed subject.

Only explicit source bytes, metadata, scripted leaves, and private denials are
used. Historical test methods, live registration, native API, Torch, models,
checkpoint payloads, and GPU work are never invoked by this suite.
"""
import ast
import builtins
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import types
import unittest
from unittest import mock

from assets import development_sampling_current_native_protocol_v6 as library
from assets import development_sampling_native_model_init_bootstrap_v16 as boot
from assets import development_sampling_native_model_init_parent_v16 as parent
from assets import development_sampling_native_model_init_worker_v16 as worker
from assets import probe_development_sampling_native_model_init_v16 as outer
from assets import development_sampling_model_init_admission_v16 as admission
from assets import development_sampling_actual_model_monitor_v16 as monitors
from assets import development_sampling_native_gpu_target_v16 as target
from assets import development_sampling_source_bound_model_init_backend_v16 as backend
from assets.probe_development_sampling_source_cost_v7 import SourceCostError
from assets import development_sampling_inference_source_loader_v17 as loader
from assets import development_sampling_full_guard_protocol_v1 as leaves
from assets import development_sampling_guard_timing_v1 as timing
from assets import development_sampling_diagnostic_spans_v1 as spans
from assets import development_sampling_cleanup_ledger_shield_v1 as shield
from assets import development_sampling_qpc_contract_v1 as qpc

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e228_native_executor_integration_cpu_20261012'
BOOT = 'assets/development_sampling_native_model_init_bootstrap_v16.py'
PARENT = 'assets/development_sampling_native_model_init_parent_v16.py'
SOURCE = 'tests/regression/development_sampling_native_executor_integration_v1_checks.py'
DRIVER = 'assets/probe_development_sampling_native_executor_integration_v1.py'
MODULE = 'tests.regression.development_sampling_native_executor_integration_v1_checks'
CASE_FACTS = {}


def save(case, **facts):
    CASE_FACTS[case] = json.loads(json.dumps(dict(synthetic_only=True,
        admission_contract_CPU_only=True, actual_authority=False, can_launch=False,
        native_calls=0, model_calls=0, gpu_calls=0, live_capabilities_issued=0,
        physical_release_certified=False, fixture_repair_diagnostics_only=True,
        original_current50_acceptance_proven=False, original_failed_attempt_not_rewritten=True,
        native_registry_modified=False, **facts), allow_nan=False))


def binding(path, raw):
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def source_inputs():
    protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
    rows = {r['binding']['path']:r['binding'] for r in protocol['frozen_probe_sources']}
    payloads = {}
    for path, expected in rows.items():
        raw = (ROOT / path).read_bytes()
        if binding(path, raw) != expected: raise AssertionError('Frozen selected source: ' + path)
        payloads[path] = raw
    return protocol, payloads, rows


def source_node(path, name):
    unused, payloads, bindings = source_inputs()
    tree = ast.parse(payloads[path], filename=path)
    for piece in name.split('.'):
        tree = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == piece)
    return copy.deepcopy(tree)


class MatrixFixture:
    def __init__(self):
        self.cpu_protocol, self.payloads, self.bindings = source_inputs()
        self.contract = copy.deepcopy(json.loads((OUT / 'integration_plan_v1.json').read_bytes())['current_native_contract'])
        self.blueprint = copy.deepcopy(self.contract['blueprint'])
        self.protocol_binding = binding(OUT.relative_to(ROOT).as_posix()+'/protocol_v1.json',
            (OUT/'protocol_v1.json').read_bytes())
        self.cases = list(self.contract['control_contract']['cases'])
        self.marker = dict(attempt=1, automatic_retries=0, protocol_binding=self.protocol_binding)
        self.stdout = dict(status='PASS', tests=50, failures=0, errors=0, skipped=0,
            native_jobs=0, model_calls=0, optimizer_updates=0, arrays_decoded=False, control_attempts=1)
        self.log = '\n'.join(name+' ... ok' for name in self.cases)+'\n\nRan 50 tests in 0.001s\n\nOK\n'
        self.peer = dict(status='PASS', blocking_findings=[], protocol_binding=self.protocol_binding,
            frozen_probe_sources=copy.deepcopy(self.cpu_protocol['frozen_probe_sources']))
        self.receipt = dict(schema=library.RECEIPT_SCHEMA, status='PASS', tests=50, fresh_tests=50,
            retained_tests=0, failures=0, errors=0, skipped=0, control_attempts=1,
            protocol_binding=self.protocol_binding, contract_sha256=library.canonical_contract_sha256(self.contract),
            sources=copy.deepcopy(self.contract['sources']), log_binding=None, stdout_binding=None,
            marker_binding=None, source_review_binding=None, observations=copy.deepcopy(library.OBSERVATIONS))
        self.refresh_raw()

    def refresh_raw(self):
        def encoded(value): return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        self.rawstderr = self.log.encode(); self.raw_stdout = encoded(self.stdout)
        self.raw_marker = encoded(self.marker); self.raw_peer = encoded(self.peer)
        prefix = OUT.relative_to(ROOT).as_posix()+'/'
        self.log_binding = binding(prefix+'controls_stderr_v1.txt', self.rawstderr)
        self.stdout_binding = binding(prefix+'controls_stdout_v1.txt', self.raw_stdout)
        self.marker_binding = binding(prefix+'controls_consumed_v1.json', self.raw_marker)
        self.peer_binding = binding(prefix+'source_peer_review_v1.json', self.raw_peer)
        self.receipt.update(log_binding=self.log_binding, stdout_binding=self.stdout_binding,
            marker_binding=self.marker_binding, source_review_binding=self.peer_binding)

    def compile(self):
        return library.compile_protocol(self.blueprint, payloads=self.payloads, bindings=self.bindings)

    def validate(self):
        return library.validate_protocol(self.contract, payloads=self.payloads, bindings=self.bindings)

    def verify(self):
        return library.verify_saved_controls(self.contract, self.receipt, self.raw_marker, self.rawstderr,
            raw_stdout=self.raw_stdout, protocol_binding=self.protocol_binding,
            log_binding=self.log_binding, stdout_binding=self.stdout_binding,
            marker_binding=self.marker_binding, source_review=self.raw_peer,
            source_review_binding=self.peer_binding, payloads=self.payloads, bindings=self.bindings)

    def replace_source(self, path, raw):
        bound = binding(path, raw); self.payloads[path] = raw; self.bindings[path] = bound
        for row in self.blueprint['frozen_probe_sources']:
            if row['binding']['path'] == path:
                row['binding'] = copy.deepcopy(bound); row['identity']['size'] = len(raw)
        if path == SOURCE: self.blueprint['control_source_binding'] = copy.deepcopy(bound)


def historical_fixture_inputs(protocol):
    baseline_raw = (OUT/'preservation_baseline_v1.json').read_bytes()
    if binding(OUT.relative_to(ROOT).as_posix()+'/preservation_baseline_v1.json', baseline_raw) != protocol['preservation_baseline_binding']:
        raise AssertionError('Frozen historical fixture baseline binding')
    protected = json.loads(baseline_raw)['protected_snapshots']
    declared = protocol['historical_cpu_fixture_source_snapshots']
    paths = leaves.source_names()
    if {r['binding']['path'] for r in declared} != set(paths) or len(declared) != len(paths):
        raise AssertionError('Exactly five historical synthetic fixture sources')
    payloads = {}; bindings = {}
    def identity(info):
        return dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,
            mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
    for row in declared:
        bound = row['binding']; path = ROOT/bound['path']
        if row not in protected or set(row['identity']) != {'device','inode','size','mtime_ns','ctime_ns'}:
            raise AssertionError('Historical fixture is protected without rewritten identity')
        if any(type(v) is not int for v in row['identity'].values()):
            raise AssertionError('Typed historical fixture identity')
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or getattr(before,'st_file_attributes',0)&0x400:
            raise AssertionError('Plain historical fixture file')
        if identity(before) != row['identity'] or not 0 < bound['bytes'] <= 1<<20:
            raise AssertionError('Historical fixture identity before read')
        with path.open('rb') as stream:
            if identity(os.fstat(stream.fileno())) != row['identity']:
                raise AssertionError('Historical fixture original held handle')
            raw = stream.read((1<<20)+1)
            if identity(os.fstat(stream.fileno())) != row['identity']:
                raise AssertionError('Historical fixture original handle after read')
        if identity(path.lstat()) != row['identity'] or binding(bound['path'],raw) != bound:
            raise AssertionError('Historical fixture stable path/raw after read')
        payloads[bound['path']] = raw; bindings[bound['path']] = bound
    return payloads, bindings


def current_guard(config=None, timer=None):
    protocol, payloads, bindings = source_inputs()
    paths = leaves.source_names()
    historical_payloads, historical_bindings = historical_fixture_inputs(protocol)
    bundle = leaves.load_bound_sources(historical_payloads, historical_bindings)
    guard = leaves.build_synthetic_guard(bundle, config=config)
    guard.modules['development_sampling_process_observer_v2'] = guard.modules['development_sampling_process_observer_v1']
    namespace = guard.bound
    original_import = namespace['__builtins__']['__import__']
    def imported(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'assets.development_sampling_guard_timing_v1' and not level and tuple(fromlist) == ('GuardTiming',):
            return timing
        return original_import(name, globals, locals, fromlist, level)
    namespace['__builtins__'] = dict(namespace['__builtins__'], __import__=imported)
    namespace['__name__'] = 'e228_selected_current_bootstrap_v16_fixture_repair'
    namespace['PARENT'] = boot.PARENT
    guard.state['context']['command'] = ['synthetic-python','-I','-S','-B',str(guard.root/boot.WORKER),'--native-model-init-worker']
    namespace['time'].perf_counter_ns = Timer() if timer is None else timer
    names = ('require','_identity_checks','_process_observation','_sample','_stop',
        '_guard_timing_note','_guard_timing_for','_guard_timing_receipt','_timed_guard_call',
        '_check_unobserved','_check_instrumented','_check')
    tree = ast.parse(payloads[BOOT], filename=BOOT)
    constants = [copy.deepcopy(n) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id in ('PARENT','STOP_SCHEMA','CAPS','DIAGNOSTIC_CAPS',
            'PROCESS_PARENT_QUERY_RECEIPT_CAP') for t in n.targets)]
    nodes = constants + [source_node(BOOT, n) for n in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), BOOT, 'exec'), namespace)
    guard.state.update(guard_timing=timing.GuardTiming(namespace['time'].perf_counter_ns), guard_timing_failure=None)
    guard.current_source_binding = bindings[BOOT]
    if namespace['_check'].__code__.co_filename != BOOT: raise AssertionError('Current selected guard function origin')
    return guard


def guard_facts(guard):
    return dict(source_binding=guard.current_source_binding,
        selected_module=guard.bound['__name__'], selected_filename=guard.bound['_check'].__code__.co_filename,
        historical_fixture_basis_not_current_algorithm=True, current_rebound_v16_filename=BOOT,
        leaf_counts={k:dict(v) for k,v in guard.leaf_counts.items()},
        trace_stages=[r['stage'] for r in guard.trace], synthetic_state_not_registered_native_entry=True)


def context_fixture():
    fixture = MatrixFixture(); profile = copy.deepcopy(fixture.contract['runtime_profile'])
    protocol = dict(sources=copy.deepcopy(fixture.contract['sources']), runtime_profile=profile,
        runtime_snapshot=copy.deepcopy(fixture.contract['runtime_snapshot']))
    owner = dict(pid=100, create_time=1.0, executable=profile['base_executable'], parent_pid=99, native_create_time_100ns=10000)
    worker_identity = dict(pid=101, create_time=2.0, executable=profile['base_executable'], parent_pid=100, native_create_time_100ns=10100)
    descriptor = dict(schema='development_sampling_owned_qpc_clock_v1',backend='WINDOWS_QPC_RAW_V1',
        host_id='a'*64,boot_id='00000000-0000-0000-0000-000000000000',frequency_hz=10,
        owner_nonce='b'*32,owner_pid=100,owner_create_time=1.0,owner_start_tick=100,owner_deadline_tick=9100,wall_seconds=900)
    context = dict(schema=boot.CONTEXT_SCHEMA, descriptor=descriptor, owner=owner, worker=worker_identity,
        command=[profile['base_executable'],'-I','-S','-B',str(boot.ROOT/boot.WORKER),'--native-model-init-worker'],
        job_name='DUPLICATED_ORIGINAL_JOB_'+'b'*32, query_handle=7,
        source_bindings=[r['binding'] for r in protocol['sources']],source_snapshot=protocol['sources'],
        runtime_profile=profile,runtime_snapshot=protocol['runtime_snapshot'],caps=copy.deepcopy(boot.CAPS))
    return context, protocol


def current_parent_cleanup(**kwargs):
    original, process, job, closer, debug, clock, trace = parent_original_fixture(**kwargs)
    namespace = original.__globals__
    exec(compile(ast.Module(body=[source_node(PARENT,'_require'),source_node(PARENT,'_cleanup_original')],type_ignores=[]),PARENT,'exec'),namespace)
    return namespace['_cleanup_original'], process, job, closer, debug, clock, trace


WORKER_ORDER = ['backend_close', 'backend_receipt', 'monitor_receipt', 'retire',
    'query_phase_before', 'query_close', 'query_phase_after']


class Timer:
    def __init__(self, values=None):
        self.values = None if values is None else iter(values)
        self.calls = 0
    def __call__(self):
        self.calls += 1
        value = self.calls*10 if self.values is None else next(self.values)
        if isinstance(value, BaseException): raise value
        return value


def parent_original_fixture(*, clock_error=None, first_time_error=None):
    trace = []; times = iter((10.0, 10.5))
    def monotonic():
        trace.append('monotonic')
        if first_time_error is not None: raise first_time_error
        return next(times)
    def leaf(name, value=None): trace.append(name); return value
    job = types.SimpleNamespace(handle=7, hard_stop=lambda:leaf('hard_stop'), close=lambda:leaf('job_close', dict(closed=True)))
    process = types.SimpleNamespace(wait=lambda timeout:leaf(('wait', timeout)), poll=lambda:leaf('poll', 0))
    closer = types.SimpleNamespace(close_original_popen_handle=lambda original:leaf('popen_close', dict(synthetic_only=True)))
    debug = types.SimpleNamespace(job_stop=None, cleanup_drained=True,
        drain_cleanup=lambda:leaf('debug_drain', dict(synthetic_only=True)),
        observe_original_exit=lambda cleanup:leaf('debug_exit', dict(synthetic_only=True)),
        close_owned_queries_after_failed_drain=lambda:leaf('debug_abandoned'))
    def sample():
        trace.append('cleanup_clock')
        if clock_error is not None: raise clock_error
        raise AssertionError('Fixture explicitly requires a scripted cleanup clock error')
    clock = types.SimpleNamespace(sample=sample)
    native = types.SimpleNamespace(_job=lambda original:dict(api='SYNTHETIC'),
        _member_ids=lambda api,handle:leaf('members', []),
        cleanup_member_ids=lambda original:leaf('members', []))
    def imported(name, globals=None, locals=None, fromlist=(), level=0):
        mapping = dict(development_sampling_qpc_contract_v1=types.SimpleNamespace(), development_sampling_native_custody_v4=native)
        if name != 'assets' or level or len(fromlist) != 1 or fromlist[0] not in mapping:
            raise AssertionError('Closed fake cleanup inline import')
        return types.SimpleNamespace(**{fromlist[0]:mapping[fromlist[0]]})
    namespace = dict(__builtins__=dict(vars(builtins), __import__=imported), copy=copy,
        time=types.SimpleNamespace(monotonic=monotonic, sleep=lambda duration:leaf(('sleep', duration))))
    exec(compile(ast.Module(body=[source_node(PARENT, '_require'), source_node(PARENT, '_cleanup_original')], type_ignores=[]), PARENT, 'exec'), namespace)
    return namespace['_cleanup_original'], process, job, closer, debug, clock, trace


def guard_receipt(stage='worker_check_total'):
    collector = timing.GuardTiming(Timer())
    collector.observe(stage, None, lambda: {'scripted': True})
    return collector.receipt()


class WorkerFixture:
    def __init__(self, failures=None, *, ledger=None):
        self.failures = {} if failures is None else failures
        self.trace = []
        self.values = {name:dict(scripted=True, role=name) for name in WORKER_ORDER}
        self.state = worker._new_worker_failure_state()
        self.ledger = parent.ParentFailureLedger(lambda stage,error: None) if ledger is None else ledger
        self.backend = types.SimpleNamespace(close=lambda:self.leaf('backend_close'),
            receipt=lambda:self.leaf('backend_receipt'))
        self.monitor = types.SimpleNamespace(receipt=lambda:self.leaf('monitor_receipt'))
        self.capability = object()
        self.admission = types.SimpleNamespace(retire_model_init_entry=lambda token:self.leaf('retire'))
        self.boot = types.SimpleNamespace(phase_current_worker=lambda name,stage:self.leaf(
                'query_phase_before' if stage == 'BEFORE' else 'query_phase_after'),
            close_current_worker=lambda:self.leaf('query_close'),
            current_worker_receipt=lambda:self.leaf('native_receipt'))
    def leaf(self, name):
        self.trace.append(name)
        if name in self.failures: raise self.failures[name]
        return self.values.get(name, dict(scripted=True))
    def record(self, error):
        worker._record_worker_failure(self.state, self.ledger, 'scripted_execution', error, parent_api=parent)
    def cleanup(self, **kwargs):
        return worker._cleanup_worker_owned_resources(self.boot, self.admission, self.backend,
            self.monitor, self.capability, parent_api=parent, ledger=self.ledger, failure_state=self.state, **kwargs)
    def failure_receipt(self):
        return worker._worker_failure_receipt(self.state, self.ledger, parent_api=parent)


def sample(tick=100):
    return dict(backend='WINDOWS_QPC_RAW_V1', host_id='a' * 64,
        boot_id='00000000-0000-0000-0000-000000000000', frequency_hz=10, tick=tick)


class OuterFixture:
    def __init__(self, *, factory_error=None, samples=None, execute=None, cleanup=None, remember_error=None):
        self.trace = []; self.factory_error = factory_error; self.remember_error = remember_error
        self.samples = iter([sample(), sample(101)] if samples is None else samples)
        self.execute_callback = execute; self.cleanup_callback = cleanup
        self.execution_facts = dict(scripted=True, execution_returned=True)
        self.cleanup_facts = dict(scripted=True, cleanup_returned=True, physical_release_certified=False)
        self.clock = types.SimpleNamespace(sample=self.take_sample)
    def factory(self):
        self.trace.append('clock_factory')
        if self.factory_error is not None: raise self.factory_error
        return self.clock
    def take_sample(self):
        self.trace.append('sample'); value = next(self.samples)
        if isinstance(value, BaseException): raise value
        return value
    def execute(self, state):
        self.trace.append('execute')
        return self.execution_facts if self.execute_callback is None else self.execute_callback(state)
    def cleanup(self, state):
        self.trace.append('cleanup')
        return self.cleanup_facts if self.cleanup_callback is None else self.cleanup_callback(state)
    def remember(self, stage, error):
        self.trace.append('remember:' + stage)
        if self.remember_error is not None: raise self.remember_error
    def run(self):
        return outer._outer_resource_scope(self.factory, self.execute, self.cleanup, self.remember,
            validate_first=qpc.validate_sample)
    def terminal(self, state, floor=None):
        return outer._capture_outer_terminal_sample(state, self.remember, validate_sample=qpc.validate_sample, floor=floor)



# Bound provenance only; this repair is not the original fifty acceptance proof.
REPAIR_ORIGINAL_EVIDENCE = {'original_frozen_source_binding': {'path': 'tests/regression/development_sampling_native_executor_integration_v1_checks.py', 'bytes': 57491, 'sha256': '0b4e05e5c1636d0e06e610417c5f68bcef8929dc485891e1769357b8e72ae3af'}, 'original_failed_log_binding': {'path': 'logs/e228_native_executor_integration_cpu_20261012/controls_stderr_v1.txt', 'bytes': 37506, 'sha256': 'b1ac5552eebd07dd5023bd42a6ec93c07133eeb7c3ea53772101a400b536af59'}, 'failed_case_names': ['test_contract_mixed_old_canonical_versions_cannot_be_current', 'test_guard_current_STOP_veto_stays_at_original_barrier_and_after_sample_positions', 'test_guard_current_bootstrap_no_wait_original_leaf_order_and_counts', 'test_guard_current_bootstrap_two_waits_keep_original_sampling_and_stop_frequency', 'test_guard_current_diagnostic_skip_swallow_or_replace_preserves_original_once', 'test_guard_current_query_flags_RSS_and_export_failure_frontiers_are_failfast', 'test_guard_current_singleton_foreign_members_and_budget_failure_keep_prefix']}

class NativeExecutorFixtureRepairChecks(unittest.TestCase):
    def test_contract_mixed_old_canonical_versions_cannot_be_current(self):
        f=MatrixFixture()
        actual=f.contract['current_canonical_bindings']['bootstrap']['path']
        wrong=actual.replace('_v16.py','_v15.py')
        self.assertNotEqual(actual,wrong)
        self.assertFalse(Path(actual).is_absolute())
        f.contract['current_canonical_bindings']['bootstrap']['path']=wrong
        with self.assertRaises(ValueError):f.validate()
        f=MatrixFixture()
        actual_loader=f.contract['current_canonical_bindings']['loader']['path']
        wrong_loader=actual_loader.replace('_v17.py','_v16.py')
        self.assertNotEqual(actual_loader,wrong_loader)
        self.assertFalse(Path(actual_loader).is_absolute())
        f.contract['current_canonical_bindings']['loader']['path']=wrong_loader
        with self.assertRaises(ValueError):f.validate()
        save(self._testMethodName,current_v16_loader17_required=True,
            bootstrap_relative_path_mutated=True,loader_relative_path_mutated=True,
            changed_paths_asserted_before_negative_validation=True)

    def test_guard_current_bootstrap_no_wait_original_leaf_order_and_counts(self):
        guard=current_guard();remaining=guard.check('e224_current_no_wait')
        counts=guard.leaf_counts
        self.assertEqual((counts['clock.sample']['attempted'],counts['stop.lstat']['attempted'],counts['export_bytes']['attempted']),(3,2,2))
        stages=[row['stage'] for row in guard.trace]
        expected=['clock.sample','clock.receipt','identity.check_plan','observer.OWNER','observer.WORKER','native.in_job',
            'clock.sample','clock.receipt','stop.lstat','rss','export_bytes','native.members',
            'query.set_last_error','query.flags','export_bytes','clock.sample','clock.receipt','stop.lstat']
        self.assertEqual(stages,expected);self.assertGreater(remaining,0)
        self.assertIs(guard.bound['_check'].__globals__,guard.bound)
        save(self._testMethodName,remaining_seconds=remaining,**guard_facts(guard))

    def test_guard_current_bootstrap_two_waits_keep_original_sampling_and_stop_frequency(self):
        guard=current_guard(dict(members=[[100,101],[100,101],[101]]));guard.check('e224_current_wait')
        counts=guard.leaf_counts
        self.assertEqual((counts['clock.sample']['attempted'],counts['stop.lstat']['attempted'],counts['export_bytes']['attempted'],
            counts['native.members']['attempted'],counts['sleep']['attempted']),(7,6,6,3,2))
        self.assertTrue(guard.state['guard_timing_last_receipt']['diagnostic_healthy'])
        save(self._testMethodName,waits=2,no_QPC_added_by_diagnostics=True,**guard_facts(guard))

    def test_guard_current_STOP_veto_stays_at_original_barrier_and_after_sample_positions(self):
        guard=current_guard(dict(stop=True))
        with self.assertRaisesRegex(RuntimeError,'OWNED_STOP'):guard.check('e224_early_stop')
        self.assertNotIn('rss',guard.leaf_counts);self.assertNotIn('native.members',guard.leaf_counts)
        self.assertEqual(guard.leaf_counts['clock.sample']['attempted'],2)
        late=current_guard(dict(stop=['absent',True]))
        with self.assertRaisesRegex(RuntimeError,'OWNED_STOP'):late.check('e224_late_stop')
        self.assertEqual(late.leaf_counts['clock.sample']['attempted'],3)
        self.assertEqual(late.leaf_counts['export_bytes']['attempted'],2)
        self.assertEqual(late.trace[-2]['stage'],'stop.lstat');self.assertEqual(late.trace[-1]['stage'],'stop.capture')
        save(self._testMethodName,STOP_not_moved_before_original_checks=True,early=guard_facts(guard),late=guard_facts(late))

    def test_guard_current_singleton_foreign_members_and_budget_failure_keep_prefix(self):
        guard=current_guard(dict(members=[[102]]))
        with self.assertRaises(ValueError):guard.check('e224_foreign_singleton')
        self.assertNotIn('query.flags',guard.leaf_counts)
        budget=current_guard(dict(members=[[100,101],[101]],ticks=[101,102,2500]))
        with self.assertRaises(RuntimeError):budget.check('e224_wait_budget')
        self.assertNotIn('query.flags',budget.leaf_counts)
        save(self._testMethodName,foreign_members_not_registered=True,no_unbounded_wait=True,foreign=guard_facts(guard),budget=guard_facts(budget))

    def test_guard_current_query_flags_RSS_and_export_failure_frontiers_are_failfast(self):
        reports=[]
        for config,forbidden in [(dict(flags=1),'worker_qpc_after'),(dict(rss=(4<<30)+1),'native.members'),
                (dict(export_bytes=boot.CAPS['raw_export_bytes']),'native.members')]:
            guard=current_guard(config)
            with self.assertRaises(RuntimeError):guard.check('e224_resource_veto')
            if forbidden=='worker_qpc_after':self.assertEqual(guard.leaf_counts['clock.sample']['attempted'],2)
            else:self.assertNotIn(forbidden,guard.leaf_counts)
            self.assertIsNotNone(guard.state['failure']);reports.append(guard_facts(guard))
        save(self._testMethodName,original_resource_limits_not_reduced_or_reordered=True,controls=reports)

    def test_guard_current_diagnostic_skip_swallow_or_replace_preserves_original_once(self):
        reports=[]
        for mode in ('skip','swallow','replace'):
            guard=current_guard();calls=[];value=dict(original=True);primary=OSError('original operation')
            def operation():
                calls.append('operation')
                if mode=='swallow':raise primary
                return value
            class Foreign:
                def observe(self,stage,parent,callback):
                    if mode=='skip':return None
                    try:result=callback()
                    except BaseException:return None
                    return dict(replacement=True) if mode=='replace' else result
                def receipt(self):return guard_receipt()
            guard.state['guard_timing']=Foreign()
            if mode=='swallow':
                with self.assertRaises(OSError) as caught:guard.bound['_timed_guard_call'](guard.state,'worker_identity',None,operation)
                self.assertIs(caught.exception,primary)
            else:self.assertIs(guard.bound['_timed_guard_call'](guard.state,'worker_identity',None,operation),value)
            self.assertEqual(calls,['operation'])
            if mode!='swallow':self.assertIsNotNone(guard.state['guard_timing_failure'])
            reports.append(dict(mode=mode,original_once=True,source_binding=guard.current_source_binding))
        veto=current_guard(timer=Timer([OSError('diagnostic clock')]))
        with self.assertRaises(RuntimeError):veto.check('e224_returned_then_diagnostic_veto')
        self.assertGreater(veto.state['guard_timing_last_returned_remaining_seconds'],0)
        self.assertEqual(veto.leaf_counts['clock.sample']['attempted'],3)
        save(self._testMethodName,adapter_cases=reports,returned_original_gate_before_veto=True,**guard_facts(veto))


if __name__ == '__main__':
    unittest.main(verbosity=2)
