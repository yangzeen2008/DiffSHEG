"""Fifty-four fresh CPU source and entry-gate admission controls bound to the current actors.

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
import re
from pathlib import Path
import stat
import sys
import types
import unittest
from unittest import mock

from assets import development_sampling_current_native_protocol_v14 as library
from assets import development_sampling_native_model_init_bootstrap_v24 as boot
from assets import development_sampling_native_model_init_parent_v24 as parent
from assets import development_sampling_native_model_init_worker_v24 as worker
from assets import probe_development_sampling_native_model_init_v24 as outer
from assets import development_sampling_model_init_admission_v24 as admission
from assets import development_sampling_actual_model_monitor_v24 as monitors
from assets import development_sampling_native_gpu_target_v24 as target
from assets import development_sampling_source_bound_model_init_backend_v25 as backend
from assets.probe_development_sampling_source_cost_v7 import SourceCostError
from assets import development_sampling_inference_source_loader_v26 as loader
from assets import development_sampling_full_guard_protocol_v1 as leaves
from assets import development_sampling_guard_timing_v1 as timing
from assets import development_sampling_diagnostic_spans_v1 as spans
from assets import development_sampling_cleanup_ledger_shield_v1 as shield
from assets import development_sampling_qpc_contract_v1 as qpc
from assets import development_sampling_native_activation_gate_v7 as activation_gate

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e247_parent_receipt_cpu_20261013'
BOOT = 'assets/development_sampling_native_model_init_bootstrap_v24.py'
PARENT = 'assets/development_sampling_native_model_init_parent_v24.py'
SOURCE = 'tests/regression/development_sampling_native_executor_integration_v9_checks.py'
DRIVER = 'assets/probe_development_sampling_native_entry_wiring_v7.py'
MODULE = 'tests.regression.development_sampling_native_executor_integration_v9_checks'
CASE_FACTS = {}


def save(case, **facts):
    CASE_FACTS[case] = json.loads(json.dumps(dict(synthetic_only=True,
        admission_contract_CPU_only=True, actual_authority=False, can_launch=False,
        native_calls=0, model_calls=0, gpu_calls=0, live_capabilities_issued=0,
        physical_release_certified=False, **facts), allow_nan=False))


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
        self.stdout = dict(status='PASS', tests=54, failures=0, errors=0, skipped=0,
            native_jobs=0, model_calls=0, optimizer_updates=0, arrays_decoded=False, control_attempts=1)
        self.log = '\n'.join(name+' ... ok' for name in self.cases)+'\n\nRan 54 tests in 0.001s\n\nOK\n'
        self.peer = dict(status='PASS', blocking_findings=[], protocol_binding=self.protocol_binding,
            frozen_probe_sources=copy.deepcopy(self.cpu_protocol['frozen_probe_sources']))
        self.receipt = dict(schema=library.RECEIPT_SCHEMA, status='PASS', tests=54, fresh_tests=54,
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
    namespace['__name__'] = 'e247_selected_current_bootstrap_v19'
    namespace['PARENT'] = boot.PARENT
    sentinel=object();periodic_checks=[]
    scripted_gate=types.ModuleType('e247_scripted_periodic_gate_leaf_only')
    def verify_scripted_periodic_entry(token, *, role, root=None):
        if token is not sentinel or role!='worker' or root!=guard.root:
            raise RuntimeError('Only the isolated scripted periodic-entry fixture')
        periodic_checks.append(dict(role=role,fixture_only=True,actual_authority=False,can_launch=False))
        return dict(status='SCRIPTED_PERIODIC_ENTRY_FIXTURE_ONLY',fixture_only=True,
            actual_authority=False,can_launch=False,native_entry_authority=False)
    scripted_gate.verify_entry_token=verify_scripted_periodic_entry
    # These are isolated AST-fixture globals, never the process sys.modules or native gate registry.
    namespace['sys']=types.SimpleNamespace(path=list(namespace['sys'].path),
        modules={boot.GATE_MODULE:scripted_gate})
    namespace['types']=types
    namespace['GATE_MODULE']=boot.GATE_MODULE
    namespace['_BOOT']=dict(namespace['_BOOT'],activation_token=sentinel)
    guard.scripted_periodic_checks=periodic_checks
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
        historical_fixture_basis_not_current_algorithm=True, current_rebound_v19_filename=BOOT,
        periodic_entry_checks_scripted_only=True,periodic_entry_verifications=list(guard.scripted_periodic_checks),
        actual_native_token_or_registry_used=False,actual_sys_modules_modified=False,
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
        mapping = dict(development_sampling_qpc_contract_v1=types.SimpleNamespace(), development_sampling_native_custody_v4=native, development_sampling_native_reference_support_v5=types.SimpleNamespace(
            wait_original_process_signal=lambda original,deadline:dict(synthetic_only=True,deadline_renewed=False)))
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


class CurrentNativeProtocolChecks(unittest.TestCase):
    def test_contract_current_canonical_metadata_prepares_without_live_authority(self):
        f=MatrixFixture(); self.assertEqual(f.compile(),f.contract); f.validate()
        self.assertEqual(len(f.contract['current_canonical_bindings']),9)
        self.assertEqual(f.contract['export_observation_policy']['namespace'],boot.NAMESPACE)
        self.assertNotEqual(boot.NAMESPACE,OUT.relative_to(ROOT).as_posix())
        save(self._testMethodName,current_roles=9,source_derived_namespace=boot.NAMESPACE,metadata_only=True)

    def test_contract_dynamic_unique_source_count_refuses_legacy_count_declaration(self):
        f=MatrixFixture(); self.assertEqual(f.contract['source_count'],len(f.contract['sources']))
        self.assertEqual(f.contract['source_count'],len(f.contract['static_import_inventory']['sorted_paths']))
        self.assertEqual(len(f.bindings),len(f.blueprint['frozen_probe_sources']))
        f.contract['source_count']=63
        with self.assertRaises(ValueError): f.validate()
        f=MatrixFixture(); f.blueprint['frozen_probe_sources'].append(copy.deepcopy(f.blueprint['frozen_probe_sources'][0]))
        with self.assertRaises(ValueError): f.compile()
        save(self._testMethodName,unique_source_count_derived=True,legacy_declared_count_not_accepted=True)

    def test_contract_mixed_old_canonical_versions_cannot_be_current(self):
        observed_versions = {}
        for role in ('bootstrap', 'loader'):
            f = MatrixFixture()
            original = f.contract['current_canonical_bindings'][role]['path']
            match = re.fullmatch(r'(.*_v)([0-9]+)(\.py)', original)
            self.assertIsNotNone(match)
            self.assertFalse(Path(original).is_absolute())
            version = int(match.group(2))
            self.assertGreater(version, 1)
            downgraded = match.group(1) + str(version - 1) + match.group(3)
            self.assertNotEqual(downgraded, original)
            self.assertFalse(Path(downgraded).is_absolute())
            f.contract['current_canonical_bindings'][role]['path'] = downgraded
            with self.assertRaises(ValueError):
                f.validate()
            observed_versions[role] = dict(current=version, rejected=version - 1,
                relative_path_changed=True)
        save(self._testMethodName, actual_role_versions=observed_versions,
            old_version_mutations_are_nonempty=True)

    def test_contract_role_binding_path_and_raw_bytes_are_not_interchangeable(self):
        f=MatrixFixture(); f.payloads[BOOT]+=b'\n'
        with self.assertRaises(ValueError): f.compile()
        f=MatrixFixture(); f.contract['current_canonical_bindings']['worker']=copy.deepcopy(f.contract['current_canonical_bindings']['parent'])
        with self.assertRaises(ValueError): f.validate()
        save(self._testMethodName,raw_length_SHA_and_role_path_join_required=True)

    def test_contract_catalog_is_real_unique_test_class_and_fifty_four_AST_methods(self):
        f=MatrixFixture(); tree=ast.parse(f.payloads[SOURCE]); cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CurrentNativeProtocolChecks')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'));cls.body.remove(method)
        f.replace_source(SOURCE,ast.unparse(tree).encode())
        with self.assertRaises(ValueError): f.compile()
        f=MatrixFixture();tree=ast.parse(f.payloads[SOURCE]);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CurrentNativeProtocolChecks');cls.body.append(copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))))
        f.replace_source(SOURCE,ast.unparse(tree).encode())
        with self.assertRaises(ValueError): f.compile()
        save(self._testMethodName,source_AST_catalog_required=True,missing_and_duplicate_methods_rejected=True)

    def test_contract_catalog_changes_require_raw_and_named_case_rebinding(self):
        f=MatrixFixture(); f.contract['control_contract']['cases'][0]='test_fake (foreign.Fake)'
        with self.assertRaises(ValueError): f.validate()
        f=MatrixFixture(); f.blueprint['control_source_binding']['sha256']='0'*64
        with self.assertRaises(ValueError): f.compile()
        save(self._testMethodName,actual_method_names_and_source_SHA_bound=True)

    def test_contract_static_inventory_is_derived_and_never_complete_live_graph(self):
        f=MatrixFixture(); inventory=f.contract['static_import_inventory']
        self.assertEqual(inventory['source_count'],len(inventory['sorted_paths']))
        self.assertEqual(inventory['sorted_paths'],sorted(set(inventory['sorted_paths'])))
        f.contract['static_import_inventory']['source_count']=63
        with self.assertRaises(ValueError):f.validate()
        save(self._testMethodName,inventory_derived=True,complete_live_graph_proved=False)

    def test_contract_runtime_eight_profile_and_binding_rows_are_current_metadata_only(self):
        f=MatrixFixture();self.assertEqual(len(f.contract['runtime_snapshot']['files']),8)
        self.assertEqual(f.contract['runtime_profile'],f.cpu_protocol['runtime_snapshot']['profile'])
        f.contract['runtime_snapshot']['files'][0]['size']=True
        with self.assertRaises(ValueError):f.validate()
        save(self._testMethodName,runtime_files=8,raw_profile_preserved=True,DLL_ABI_proved=False)

    def test_contract_source_caps_and_export_namespace_cannot_be_relaxed_or_retargeted(self):
        for field,key,value in [('caps','wall_seconds',901),('diagnostic_caps','wall_seconds',241),
                ('outer_watchdog','wall_seconds',271),('outer_watchdog','cleanup_seconds',3),
                ('export_observation_policy','namespace',OUT.relative_to(ROOT).as_posix())]:
            f=MatrixFixture();f.contract[field][key]=value
            with self.assertRaises(ValueError):f.validate()
        save(self._testMethodName,owner900_init240_outer270_cleanup2_source_bound=True,export_actor_namespace_preserved=True)

    def test_contract_current_context_metadata_joins_do_not_register_native_owner(self):
        context,protocol=context_fixture();self.assertIs(boot.validate_context(context,protocol),context)
        for change in (lambda c:c['owner'].update(pid=True),lambda c:c['worker'].update(native_create_time_100ns=True),
                lambda c:c['descriptor'].update(owner_nonce='c'*31),lambda c:c['command'].append('--extra'),
                lambda c:c.update(source_snapshot=[]),lambda c:c.update(query_handle=True)):
            altered=copy.deepcopy(context);change(altered)
            with self.assertRaises(RuntimeError):boot.validate_context(altered,protocol)
        save(self._testMethodName,current_context_source_binding=source_inputs()[2][BOOT],metadata_positive_only=True,live_registration_evaluated=False)

    def test_raw_fifty_four_complete_current_named_proof_is_ready_only_for_adapter_review(self):
        result=MatrixFixture().verify()
        self.assertEqual(result['status'],'CURRENT_PROTOCOL_AND_FRESH_CPU_PROOF_VALID')
        self.assertIs(result['native_protocol_producer_ready'],True)
        self.assertIs(result['current_complete_CPU_controls_verified'],True)
        self.assertIs(result['can_launch'],False)
        save(self._testMethodName,current_complete_CPU_proof_verified=True,live_capability_issued=False)

    def test_raw_historical_E222_fifty_cannot_substitute_current_catalog(self):
        f=MatrixFixture();f.log=(ROOT/'logs/e222_native_admission_plan_20261012/controls_stderr_v1.txt').read_text(encoding='utf8');f.refresh_raw()
        with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,same_count_historical_names_rejected=True,old_suite_executed=False)

    def test_raw_previous_twenty_eight_relabelled_fifty_cannot_be_current_proof(self):
        f=MatrixFixture();f.log=(ROOT/'logs/e223_native_recovery_cpu_20261012/controls_stderr_v1.txt').read_text(encoding='utf8').replace('Ran 28 tests','Ran 54 tests');f.refresh_raw()
        with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,previous28_not_current54=True,old_suite_executed=False)

    def test_raw_truncated_or_cross_bound_stderr_and_stdout_are_rejected(self):
        for kind in ('stderr','stdout'):
            f=MatrixFixture()
            if kind=='stderr':f.rawstderr=f.rawstderr[:-1]
            else:f.raw_stdout+=b' '
            with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,raw_bytes_must_match_binding_before_parse=True)

    def test_raw_named_catalog_headers_and_single_Ran_OK_terminal_are_exact(self):
        for change in (lambda log:log.replace(' ... ok',' ... ok\n'+MatrixFixture().cases[0]+' ... ok',1),
                lambda log:log.replace('\n\nOK\n','\n\nOK\nOK\n'),lambda log:log.replace('Ran 54 tests','Ran 49 tests'),
                lambda log:log.replace(MODULE,'foreign.module',1)):
            f=MatrixFixture();f.log=change(f.log);f.refresh_raw()
            with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,exact_named_headers_and_one_terminal_required=True)

    def test_raw_failure_error_skip_or_unknown_result_never_upgrades_to_proof(self):
        for key in ('failures','errors','skipped'):
            f=MatrixFixture();f.receipt[key]=1
            with self.assertRaises(ValueError):f.verify()
        f=MatrixFixture();f.receipt['tests']=None
        with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,incomplete_or_failed_current_controls_not_ready=True)

    def test_raw_marker_typed_once_and_protocol_binding_rejects_retry_or_bool_zero(self):
        for key,value in [('attempt',True),('automatic_retries',False),('attempt',2)]:
            f=MatrixFixture();f.marker[key]=value;f.refresh_raw()
            with self.assertRaises(ValueError):f.verify()
        f=MatrixFixture();f.marker['protocol_binding']=dict(f.protocol_binding,sha256='0'*64);f.refresh_raw()
        with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,typed_current_one_attempt_required=True)

    def test_raw_source_peer_unknown_or_mismatched_frozen_catalog_blocks_proof(self):
        for change in (lambda peer:peer.update(status='UNKNOWN'),lambda peer:peer.update(blocking_findings=['not checked']),
                lambda peer:peer['frozen_probe_sources'][0]['binding'].update(bytes=False)):
            f=MatrixFixture();change(f.peer);f.refresh_raw()
            with self.assertRaises(ValueError):f.verify()
        save(self._testMethodName,current_source_peer_required_and_typed=True)

    def test_cap_native_worker_constructor_name_or_subclass_cannot_issue_entry(self):
        with self.assertRaises(RuntimeError):boot.NativeWorkerObservation()
        class SameName(boot.NativeWorkerObservation):pass
        with self.assertRaises(RuntimeError):SameName()
        self.assertIsNone(boot._ENTRY)
        save(self._testMethodName,constructor_private_key_and_exact_class_required=True)

    def test_cap_unregistered_current_worker_query_close_denies_before_native_API(self):
        forged=object.__new__(boot.NativeWorkerObservation)
        with self.assertRaises(RuntimeError):boot._record(forged)
        with mock.patch.object(boot,'_ENTRY',forged):
            with self.assertRaises(RuntimeError):boot.close_current_worker()
        with mock.patch.object(boot,'_ENTRY',None):
            with self.assertRaises(RuntimeError):boot.close_current_worker()
        save(self._testMethodName,original_private_registry_gate_denied=True,native_close_calls=0)

    def test_cap_admission_unregistered_token_cannot_consume_material_or_native_rights(self):
        with self.assertRaises(ValueError):admission.ModelInitCapability()
        forged=object.__new__(admission.ModelInitCapability)
        for token in (None,forged,dict(status='MODEL_INIT_ONLY')):
            with self.assertRaises(ValueError):admission.consume_model_init_entry(token)
            with self.assertRaises(ValueError):admission.require_model_init_capability(token)
        save(self._testMethodName,registry_required_before_consumption=True,material_payload_read=False)

    def test_cap_target_unregistered_observation_or_foreign_capability_is_not_NVML_proof(self):
        with self.assertRaises(ValueError):target.TargetObservation()
        forged=object.__new__(target.TargetObservation)
        with self.assertRaises(ValueError):target.require_target_observation(forged,object())
        with self.assertRaises(ValueError):target.require_target_observation(dict(chosen={}),object())
        save(self._testMethodName,target_registry_required=True,NVML_calls=0)

    def test_cap_monitor_exact_local_registry_cannot_be_replaced_by_receipt_dictionary(self):
        with self.assertRaises(ValueError):monitors.ActualModelMonitor(capability=None)
        forged=object.__new__(monitors.ActualModelMonitor)
        with self.assertRaises(ValueError):monitors._pure_record(forged)
        with self.assertRaises(ValueError):monitors._pure_record(types.SimpleNamespace(_capability=None))
        save(self._testMethodName,monitor_exact_type_and_registry_required=True)

    def test_cap_model_handle_unregistered_receipt_or_close_denies_before_model_access(self):
        with self.assertRaises(SourceCostError):backend.ModelInitHandle()
        forged=object.__new__(backend.ModelInitHandle)
        with self.assertRaises(SourceCostError):forged.receipt()
        with self.assertRaises(SourceCostError):forged.close()
        save(self._testMethodName,owned_model_handle_registry_required=True,model_cleanup_calls=0)

    def test_cap_loader_session_and_import_require_current_registered_permission_first(self):
        with self.assertRaises(ValueError):loader.Session()
        forged=object.__new__(loader.Session)
        with mock.patch.object(loader,'_import',side_effect=AssertionError('No actual model import')) as imported:
            with self.assertRaises(ValueError):forged.import_admitted(None, forward_guard=None)
            with self.assertRaises(ValueError):forged.receipt()
            self.assertEqual(imported.call_count,0)
        save(self._testMethodName,current_permission_precedes_session_and_model_import=True)

    def test_cap_public_model_pipeline_dictionary_and_historical_permission_do_not_issue(self):
        permission=dict(schema='development_sampling_model_init_admission_v2',stage='MODEL_INIT_ONLY',fixture_only=False)
        with self.assertRaises(ValueError):backend.build_model_init_backend(permission,[],None,root=ROOT)
        forged=object.__new__(loader.Session)
        with mock.patch.object(loader,'_import',side_effect=AssertionError('No inference leaf')) as imported:
            with self.assertRaises(ValueError):forged.import_admitted(permission, forward_guard=None)
            self.assertEqual(imported.call_count,0)
        save(self._testMethodName,saved_dictionary_not_local_issuer=True,real_backend_constructed=False)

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

    def test_guard_current_inclusive_deadline_and_earlier_owner_deadline_keep_returned_sample(self):
        reports=[]
        for config in (dict(ticks=[2500]),dict(ticks=[200],descriptor=dict(schema=qpc.SCHEMA,backend=qpc.BACKEND,
                host_id='a'*64,boot_id='00000000-0000-0000-0000-000000000000',frequency_hz=10,
                owner_nonce='b'*32,owner_pid=100,owner_create_time=1.0,owner_start_tick=100,owner_deadline_tick=200,wall_seconds=10))):
            guard=current_guard(config)
            with self.assertRaises(RuntimeError):guard.check('e224_deadline')
            self.assertNotIn('identity.check_plan',guard.leaf_counts)
            self.assertEqual(guard.state['last_sample']['tick'],config['ticks'][0])
            self.assertEqual(len(guard.state['trace']),1)
            reports.append(guard_facts(guard))
        save(self._testMethodName,returned_before_deadline_veto=True,shorter_descriptor_is_scripted_pure_QPC_case_only=True,controls=reports)

    def test_guard_current_clock_domain_or_regression_denies_before_record_update(self):
        reports=[]
        wrong=dict(backend=qpc.BACKEND,host_id='b'*64,boot_id='00000000-0000-0000-0000-000000000000',frequency_hz=10,tick=101)
        for ticks in ([99],[wrong]):
            guard=current_guard(dict(ticks=ticks))
            with self.assertRaises((RuntimeError,guard.bundle.qpc.QPCContractError)):guard.check('e224_bad_clock')
            self.assertEqual(guard.state['last_tick'],100);self.assertEqual(guard.state['trace'],[])
            self.assertNotIn('identity.check_plan',guard.leaf_counts);reports.append(guard_facts(guard))
        save(self._testMethodName,wrong_domain_or_regression_not_committed=True,controls=reports)

    def test_guard_current_typed_STOP_owner_identity_mismatch_cannot_commit_observation(self):
        reports=[]
        base=dict(schema=boot.STOP_SCHEMA,owner_nonce='b'*32,owner_pid=100,owner_native_create_time_100ns=10000,stop=True)
        for key,value in [('owner_pid',True),('owner_native_create_time_100ns',10001),('owner_nonce','c'*32)]:
            stop=dict(base);stop[key]=value;guard=current_guard(dict(stop=stop))
            with self.assertRaises(RuntimeError):guard.bound['_stop'](guard.state)
            self.assertIsNone(guard.state['stop_observation']);reports.append(guard_facts(guard))
        save(self._testMethodName,typed_owner_STOP_required=True,controls=reports)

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

    def test_guard_current_parent_and_outer_check_callbacks_preserve_values_and_original_errors(self):
        reports=[]
        for scope in ('parent','outer'):
            calls=[];value=dict(scripted=True,scope=scope)
            def callback():calls.append('callback');return value
            def observe(collector):
                if scope=='parent':return parent._observe_parent_guard_check(callback,collector)
                return outer._observe_outer_watchdog_check(callback,collector,parent_api=parent)
            self.assertIs(observe(timing.GuardTiming(Timer())),value);self.assertEqual(calls,['callback'])
            calls.clear()
            with self.assertRaises(ValueError) as caught:observe(timing.GuardTiming(Timer([OSError('diagnostic timer')])))
            self.assertEqual(calls,['callback']);self.assertEqual(caught.exception.parent_guard_partial['operation_facts'],value)
            primary=OSError('original owner check')
            def failed():raise primary
            with self.assertRaises(OSError) as caught:
                if scope=='parent':parent._observe_parent_guard_check(failed,timing.GuardTiming(Timer()))
                else:outer._observe_outer_watchdog_check(failed,timing.GuardTiming(Timer()),parent_api=parent)
            self.assertIs(caught.exception,primary);reports.append(dict(scope=scope,returned_before_veto=True,original_error_identity=True))
        save(self._testMethodName,owner_scopes=reports,source_bindings=[source_inputs()[2][PARENT],source_inputs()[2]['assets/probe_development_sampling_native_model_init_v24.py']])

    def test_cleanup_current_worker_fallible_ledger_cannot_interrupt_seven_owned_attempts(self):
        primary=OSError('body error');secondary=OSError('ledger error')
        def remember(stage,error):raise secondary
        f=WorkerFixture(ledger=parent.ParentFailureLedger(remember));f.record(primary);result=f.cleanup()
        self.assertIs(f.state['first_error'],primary);self.assertTrue(all(v==1 for v in result['attempts'].values()))
        self.assertTrue(result['returned']['query_close'])
        save(self._testMethodName,original_error_identity=True,cleanup_order=f.trace,attempts=result['attempts'],source_binding=source_inputs()[2]['assets/development_sampling_native_model_init_worker_v24.py'])

    def test_cleanup_current_worker_malformed_receipt_is_unknown_not_query_ownership_gate(self):
        f=WorkerFixture();f.record(OSError('body first'));result=f.cleanup()
        with mock.patch.object(f.ledger,'receipt',return_value=dict(has_operation_failure=True)):
            report=worker._worker_failure_receipt(f.state,f.ledger,parent_api=parent)
        self.assertFalse(report['recording_complete']);self.assertIsNone(report['original_ledger_receipt'])
        self.assertTrue(result['returned']['query_close']);self.assertNotIn('native_receipt',f.trace)
        save(self._testMethodName,receipt_unknown_preserves_returned_cleanup=True,query_close_attempts=1,ownership_not_decided_by_receipt=True)

    def test_cleanup_current_spent_close_and_retire_not_retried_and_query_partial_is_kept(self):
        primary=OSError('query close failed');primary.native_query_close_receipt=dict(scripted=True,closed=False)
        f=WorkerFixture(dict(query_close=primary));prior=dict(scripted=True,returned_before_veto=True)
        result=f.cleanup(close_attempted=True,retirement_attempted=True,cleanup=prior)
        self.assertEqual(result['attempts']['backend_close'],0);self.assertEqual(result['attempts']['retire'],0)
        self.assertIs(result['cleanup'],prior);self.assertIs(result['query_close'],primary.native_query_close_receipt)
        self.assertTrue(result['returned']['query_phase_after'])
        save(self._testMethodName,body_attempts_not_repeated=True,query_partial_retained=True,after_phase_attempts=1)

    def test_cleanup_current_original_parent_body_shared_two_second_horizon_and_ledger_shield(self):
        primary=RuntimeError('scripted cleanup clock');secondary=OSError('ledger failed')
        original,process,job,closer,debug,clock,trace=current_parent_cleanup(clock_error=primary)
        def remember(stage,error):raise secondary
        token=shield.CleanupAttempt()
        result=shield.cleanup_with_guarded_ledger(original,process,job,None,closer,remember,debug_pump=debug,
            clock=clock,descriptor={},attempt=token)
        self.assertTrue(token.consumed);self.assertEqual(result['cleanup_wait_deadline'],result['cleanup_wait_start']+2)
        self.assertLess(trace.index('debug_drain'),next(i for i,v in enumerate(trace) if isinstance(v,tuple) and v[0]=='wait'))
        self.assertEqual(trace.count('job_close'),1);self.assertEqual(trace.count('popen_close'),1)
        self.assertEqual(result['ledger_shield']['ledger_callback_attempts'],1)
        self.assertEqual(result['ledger_shield']['ledger_callback_returned'],0)
        save(self._testMethodName,original_source_binding=source_inputs()[2][PARENT],original_function_filename=original.__code__.co_filename,cleanup_horizon_seconds=2,once=True,ledger_secondary=True)

    def test_cleanup_current_nonledger_original_error_survives_swallowing_collector(self):
        primary=OSError('nonledger original cleanup');calls=[];token=shield.CleanupAttempt()
        def original(*args,**kwargs):calls.append('cleanup');raise primary
        class Foreign:
            def observe(self,stage,parent,operation,validate,critical=False):
                try:return operation()
                except BaseException:return None
            def receipt(self):return dict(synthetic_only=True)
        with self.assertRaises(OSError) as caught:
            parent._guarded_parent_cleanup(original,None,None,None,None,lambda stage,error:None,
                shield_module=shield,attempt=token,collector=Foreign())
        self.assertIs(caught.exception,primary);self.assertEqual(calls,['cleanup']);self.assertTrue(token.consumed)
        partial=primary.parent_cleanup_guard_partial;self.assertFalse(partial['cleanup_returned']);self.assertEqual(partial['original_invocations'],1)
        save(self._testMethodName,original_nonledger_identity=True,cleanup_returned=False,attempt_consumed=True,retries=0)

    def test_cleanup_current_parent_known_timing_receipt_requires_actual_caller_stage(self):
        for stage in ('worker_check_total','parent_check_total'):
            report=parent._validate_guard_timing_receipt(guard_receipt(stage),required_stage=stage)
            self.assertFalse(report['actual_authority'])
        with self.assertRaises(ValueError):parent._validate_guard_timing_receipt(guard_receipt(),required_stage='parent_check_total')
        unhealthy=guard_receipt();unhealthy['diagnostic_healthy']=False
        with self.assertRaises(ValueError):parent._validate_guard_timing_receipt(unhealthy)
        save(self._testMethodName,known_25key_19stage_metadata_only=True,unobserved_caller_scope_not_complete=True)

    def test_cleanup_current_rolling_timing_and_same_stage_elapsed_do_not_add_parent_child(self):
        collector=timing.GuardTiming(Timer([0,3,8,10]));collector.observe('worker_check_total',None,lambda:collector.observe('worker_identity','worker_check_total',lambda:None))
        report=collector.receipt();parent._validate_guard_timing_receipt(report)
        self.assertEqual([r['span_id'] for r in report['raw_timing']],[2,1]);self.assertFalse(report['parent_child_sums_are_additive'])
        altered=copy.deepcopy(report);altered['stage_stats']['worker_check_total']['complete_elapsed_sum_ns']=11
        with self.assertRaises(ValueError):parent._validate_guard_timing_receipt(altered)
        collector=timing.GuardTiming(Timer())
        for index in range(129):collector.observe('worker_check_total',None,lambda:None)
        report=collector.receipt();parent._validate_guard_timing_receipt(report)
        self.assertEqual((report['raw_rows_retained'],report['raw_rows_dropped']),(64,65))
        save(self._testMethodName,retained=64,dropped=65,inclusive_parent_child_not_added=True,scripted_timer_only=True)

    def test_cleanup_current_outer_initial_clock_failure_or_unreturned_job_has_one_cleanup(self):
        primary=OSError('initial clock failed');f=OuterFixture(factory_error=primary);state=f.run();f.terminal(state)
        self.assertIs(state['first_error'],primary);self.assertEqual((state['cleanup_attempts'],state['execution_attempts'],state['terminal_attempts']),(1,0,0))
        def execute(value):value['job_attempts']+=1;raise primary
        f=OuterFixture(execute=execute);state=f.run();report=outer._outer_resource_scope_receipt(state,parent_api=parent)
        self.assertIsNone(report['job_created_count']);self.assertEqual(state['cleanup_attempts'],1)
        save(self._testMethodName,initial_clock_in_resource_try=True,unreturned_job_created_unknown=True,cleanup_attempts=1,real_job_created=False)

    def test_entry_current_bootstrap_load_and_registration_stay_disabled_before_IO(self):
        with mock.patch.object(boot,'read_raw',side_effect=AssertionError('No bootstrap IO')) as read:
            with self.assertRaises(RuntimeError):boot.load()
            with self.assertRaises(RuntimeError):boot.register_current_worker()
            self.assertEqual(read.call_count,0)
        save(self._testMethodName,source_prepared_not_native_registration=True,IO_calls=0)

    def test_entry_current_parent_worker_and_outer_run_stay_disabled_before_resources(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(parent,'bootstrap',side_effect=AssertionError('No parent bootstrap')))
            stack.enter_context(mock.patch.object(worker,'bootstrap',side_effect=AssertionError('No worker bootstrap')))
            stack.enter_context(mock.patch.object(outer,'load',side_effect=AssertionError('No outer IO')))
            stack.enter_context(mock.patch.object(outer,'_outer_resource_scope',side_effect=AssertionError('No outer resources')))
            for function,error in ((parent.run,RuntimeError),(worker.run,RuntimeError),(outer.run,RuntimeError)):
                with self.assertRaises(error):function()
        save(self._testMethodName,current_actor_entries_disabled=True,process_launches=0)

    def test_entry_checked_current_CPU_proof_cannot_replace_private_capability_or_legacy_actor_gate(self):
        f=MatrixFixture();result=f.verify();self.assertFalse(result['can_launch'])
        with self.assertRaises(ValueError):admission.require_model_init_capability(result)
        with self.assertRaises(RuntimeError):boot._record(result)
        tree=ast.parse(f.payloads[BOOT]);load=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load')
        text=ast.unparse(load)
        self.assertIn("protocol['fresh_control_tests'] == 54",text);self.assertIn("protocol['retained_control_tests'] == 0",text)
        self.assertIn('_read_current_reader_metadata',text)
        prepare=source_node('assets/probe_development_sampling_native_model_init_v24.py','prepare')
        self.assertTrue(any(isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
            and call.func.attr=='stage_protocol' for call in ast.walk(prepare)))
        self.assertIs(result['native_protocol_producer_ready'],True)
        self.assertIs(result['current_complete_CPU_controls_verified'],True)
        save(self._testMethodName,current_producer_and_reader_source_wired=True,native_capability_issued=False)

    def test_entry_new_contract_describe_and_default_driver_have_no_automatic_stage(self):
        from assets import probe_development_sampling_native_entry_wiring_v7 as driver
        for args,expected in (([],0),(['--describe'],0),(['--unknown'],2)):
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(driver,'prepare',side_effect=AssertionError('No prepare')))
                stack.enter_context(mock.patch.object(driver,'run',side_effect=AssertionError('No run')))
                stack.enter_context(mock.patch.object(sys,'argv',['probe']+args))
                with redirect_stdout(io.StringIO()):self.assertEqual(driver.main(),expected)
        save(self._testMethodName,default_and_invalid_driver_pure=True,automatic_native_actions=0)

    def test_entry_bounded_source_envelope_rejects_unknown_oversize_and_expanded_caps(self):
        f=MatrixFixture();f.payloads['assets/not_frozen.py']=b'x';f.bindings['assets/not_frozen.py']=binding('assets/not_frozen.py',b'x')
        with self.assertRaises(ValueError):f.compile()
        f=MatrixFixture();f.replace_source(SOURCE,b'x'*(1<<20)+b'x')
        with self.assertRaises(ValueError):f.compile()
        f=MatrixFixture();f.contract['source_count_cap']=129
        with self.assertRaises(ValueError):f.validate()
        save(self._testMethodName,source_cap128_total16MiB_per_source1MiB=True,no_CPU_or_native_deadline_extension_claimed=True)

    def test_entry_current_driver_once_consumes_before_actual_fifty_four_then_saves_raw(self):
        node=source_node(DRIVER,'run');calls=[n for n in ast.walk(node) if isinstance(n,ast.Call)]
        consumed=[n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_consume'
            and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='controls_consumed_v1.json']
        suites=[n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='loadTestsFromName'
            and any(isinstance(name,ast.Name) and name.id=='TEST_MODULE' for name in ast.walk(n))]
        self.assertEqual(len(consumed),1);self.assertEqual(len(suites),1);self.assertLess(consumed[0],suites[0])
        raw_names={n.value for n in ast.walk(node) if isinstance(n,ast.Constant) and type(n.value) is str}
        self.assertIn('controls_stdout_v1.txt',raw_names);self.assertIn('controls_stderr_v1.txt',raw_names)
        f=MatrixFixture();self.assertEqual(set(f.cpu_protocol['control_cases']),set(f.cases))
        self.assertEqual(len(f.cases),54)
        save(self._testMethodName,current_driver_binding=f.bindings[DRIVER],fresh54_catalog_bound=True,one_attempt_before_case_execution=True,old_methods_executed=False)

    def test_activation_fixture_token_is_once_only_and_never_runtime_permission(self):
        f=MatrixFixture();bound=f.bindings[PARENT]
        with self.assertRaises(RuntimeError):activation_gate.NativeEntryToken()
        class SameName(activation_gate.NativeEntryToken):pass
        with self.assertRaises(RuntimeError):SameName()
        token=activation_gate.make_cpu_fixture_token('parent',source_binding=bound,
            protocol_binding=f.protocol_binding)
        value=activation_gate.consume_fixture(token,'parent')
        self.assertIs(value['consumed'],True)
        for field in ('can_launch','actual_authority','native_entry_authority','native_issuance_observed'):
            self.assertIs(value[field],False)
        with self.assertRaises(RuntimeError):activation_gate.consume_fixture(token,'parent')
        with self.assertRaises((ValueError,RuntimeError)):
            activation_gate.require_entry(token,role='parent',operation='run',actor_source=PARENT,
                consume=True,root=ROOT)
        for invalid in (None,token):
            with self.assertRaises(RuntimeError):activation_gate.verify_entry_token(invalid,role='parent',root=ROOT)
        save(self._testMethodName,actual_gate_body_called=True,fixture_positive_consumptions=1,
            fixture_replay_denied=True,fixture_cannot_be_runtime_token=True,
            actual_periodic_gate_rejects_none_and_CPU_fixture=True,
            gate_source_binding=f.bindings[activation_gate.SOURCE])

    def test_activation_missing_dictionary_forged_and_fixture_deny_real_entries_before_IO(self):
        f=MatrixFixture();forged=object.__new__(activation_gate.NativeEntryToken)
        fixture=activation_gate.make_cpu_fixture_token('worker',
            source_binding=f.contract['current_canonical_bindings']['worker'],protocol_binding=f.protocol_binding)
        denied=[]
        entries=((boot.load,'bootstrap_load'),(boot.register_current_worker,'worker_registration'),
            (parent.bootstrap,'parent_bootstrap'),(worker.bootstrap,'worker_bootstrap'),
            (parent.run,'parent_run'),(worker.run,'worker_run'),(outer.run,'outer_run'),(outer.archive,'outer_archive'))
        with ExitStack() as stack:
            spies=[stack.enter_context(mock.patch.object(module,name,
                side_effect=AssertionError('Entry reached downstream IO or resource')))
                for module,name in ((boot,'read_raw'),(parent,'bootstrap'),(worker,'bootstrap'),
                    (outer,'load'),(outer,'_outer_resource_scope'))]
            for token in (None,{},f.verify(),forged,fixture):
                for function,label in entries:
                    with self.assertRaises((ValueError,RuntimeError)):function(token)
                    denied.append(label)
            self.assertTrue(all(spy.call_count==0 for spy in spies))
        save(self._testMethodName,actual_registered_module_entries=True,
            missing_dictionary_CPU_proof_forged_and_fixture_denials=len(denied),
            downstream_IO_resource_calls=0,version_aliases_used=False)

    def test_activation_legacy_boolean_true_and_role_swap_cannot_issue_real_permission(self):
        f=MatrixFixture();fixture=activation_gate.make_cpu_fixture_token('parent',
            source_binding=f.bindings[PARENT],protocol_binding=f.protocol_binding)
        with self.assertRaises(RuntimeError):activation_gate.consume_fixture(fixture,'worker')
        with ExitStack() as stack:
            for module in (boot,parent,worker,outer):
                stack.enter_context(mock.patch.object(module,'NATIVE_ACTIVATION_ENABLED',True))
            spies=[stack.enter_context(mock.patch.object(module,name,side_effect=AssertionError('No IO')))
                for module,name in ((boot,'read_raw'),(parent,'bootstrap'),(worker,'bootstrap'),(outer,'load'))]
            for function in (boot.load,boot.register_current_worker,parent.run,worker.run,outer.run):
                with self.assertRaises((ValueError,RuntimeError)):function(fixture)
            self.assertTrue(all(spy.call_count==0 for spy in spies))
        save(self._testMethodName,legacy_boolean_cannot_authorize=True,
            wrong_fixture_role_denied=True,actual_entry_gate_negative=True,downstream_calls=0)

    def test_activation_current_core_graph_guards_and_entry_source_mutations_are_bound(self):
        f=MatrixFixture();delta=f.contract['integration_delta']
        self.assertTrue(delta['guarded_model_core_source_wiring']['canonical_import_edges_checked'])
        self.assertEqual(len(delta['executor_component_source_wiring']['guarded_actor_entries']),8)
        for path,old,new in ((f.contract['current_canonical_bindings']['backend']['path'],
                b'development_sampling_model_init_admission_v24',b'development_sampling_model_init_admission_v17'),
                (f.contract['current_canonical_bindings']['loader']['path'],
                b'development_sampling_preconstruction_forward_guard_v1',b'development_sampling_preconstruction_forward_guard_v0')):
            altered=MatrixFixture();raw=altered.payloads[path]
            self.assertIn(old,raw)
            altered.replace_source(path,raw.replace(old,new,1))
            with self.assertRaises(ValueError):altered.compile()
        altered=MatrixFixture();tree=ast.parse(altered.payloads[PARENT],filename=PARENT)
        run=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='run')
        call=run.body[0].value
        consume=next(value for value in call.keywords if value.arg=='consume')
        consume.value=ast.Constant(value=False)
        altered.replace_source(PARENT,ast.unparse(tree).encode('utf8'))
        with self.assertRaises(ValueError):altered.compile()
        self.assertEqual(backend.__name__,'assets.development_sampling_source_bound_model_init_backend_v25')
        self.assertEqual(loader.__name__,'assets.development_sampling_inference_source_loader_v26')
        completed=dict(guard_receipt_scopes={
            'platform_probe_guard':'TORCH_IMPORT_SYSCMD_VER_FALLBACK_ONLY',
            'preconstruction_forward_guard':'CONTROLLED_PYTHON_ENTRIES_SOURCE_IMPORT_THROUGH_OWNED_CLEANUP_FINALLY'},
            preconstruction_forward_guard=dict(schema='development_sampling_preconstruction_forward_guard_v1',
                status='CLOSED_RESTORED_ZERO_ATTEMPTS',phase='owned_cleanup',attempts=0,denial_events=[],denial_events_truncated=False,
                restoration_complete=True,restore_conflicts=[],restore_errors=[],unsupported_entries=[],
                entry_complete=True,ordinary_constructor_time_coverage=True,thread_start_patch_registered=True,
                trace_profile_modified=False,functions_patched=1,classes_instrumented=1),
            platform_probe_guard=dict(schema='development_sampling_platform_shell_probe_guard_v1',
                status='CLOSED_RESTORED_FALLBACK',phase='torch_import',original_body_calls=0,restoration_complete=True,
                restore_conflicts=[],restore_errors=[],persistent_probe_code_installed=True,calls=0,
                rejected_calls=0,trace_profile_modified=False,native_version_fallback_owned_by_original_win32_ver=True,
                subprocess_calls_by_guard=0,native_calls_by_guard=0,call_events=[]))
        historical_path='logs/e235_guarded_backend_wiring_cpu_20261012/guard_checks_result_v1.json'
        preserved=json.loads((OUT/'preservation_baseline_v1.json').read_bytes())['protected_snapshots']
        historical_row=next(row for row in preserved if row['binding']['path']==historical_path)
        historical_raw=(ROOT/historical_path).read_bytes()
        self.assertEqual(binding(historical_path,historical_raw),historical_row['binding'])
        historical=json.loads(historical_raw)
        known=historical['checks']['case_facts'][0]['environment_receipts'][0]['forward_guard']['unsupported_entries']
        self.assertEqual(len(known),2)
        completed['preconstruction_forward_guard']['unsupported_entries']=copy.deepcopy(known)
        checked=parent._validate_zero_forward_guard_completion(completed)
        self.assertTrue(checked['restoration_complete']);self.assertFalse(checked['actual_authority'])
        mutations=(lambda value:value['preconstruction_forward_guard'].update(attempts=1),
            lambda value:value['preconstruction_forward_guard'].update(restoration_complete=False),
            lambda value:value['preconstruction_forward_guard'].update(restore_conflicts=['changed']),
            lambda value:value['preconstruction_forward_guard'].update(restore_errors=[{'error':'scripted'}]),
            lambda value:value['preconstruction_forward_guard'].update(functions_patched=True),
            lambda value:value['preconstruction_forward_guard']['unsupported_entries'].append({'entry':'unknown'}),
            lambda value:value['preconstruction_forward_guard']['unsupported_entries'][0].update(saved_native_alias_covered=True),
            lambda value:value['platform_probe_guard'].update(original_body_calls=1),
            lambda value:value['platform_probe_guard'].update(calls=1),
            lambda value:value.update(platform_probe_guard=None),
            lambda value:value['guard_receipt_scopes'].update(preconstruction_forward_guard='unsupported_scope'))
        for mutation in mutations:
            changed=copy.deepcopy(completed);mutation(changed)
            with self.assertRaises(ValueError):parent._validate_zero_forward_guard_completion(changed)
        save(self._testMethodName,actual_current_modules_loaded=True,role_and_guard_source_mutations_rejected=3,
            actual_models_or_Torch_imported=False,version_aliases_used=False,
            terminal_guard_receipts_scripted_metadata_only=True,terminal_guard_metadata_positive=1,
            terminal_guard_metadata_negative_cases=len(mutations),actual_guard_bodies_executed=0)
