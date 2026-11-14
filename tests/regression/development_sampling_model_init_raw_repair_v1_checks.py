"""Four CPU controls for the E209 original raw-reader callback repair.

Only selected source definitions execute against explicit CPU module fixtures.
The real monitor, admission gate, clock Guard, bootstrap sample/RSS methods and
backend build function supply the call graph. Native entry checks and all model
operations are inert fixture boundaries. No framework, checkpoint, bank decode,
process, Job or native API is invoked. Callback counts are observed call counts,
not a throughput estimate or evidence of an initialized model.
"""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import types
import unittest
from unittest import mock
import weakref


ROOT = Path(__file__).resolve().parents[2]
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v{}.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v{}.py'
ADMISSION = 'assets/development_sampling_model_init_admission_v{}.py'
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v{}.py'
MIGRATIONS = {
    'development_sampling_actual_model_monitor_v5': 'development_sampling_actual_model_monitor_v6',
    'development_sampling_model_init_admission_v5': 'development_sampling_model_init_admission_v6',
    'development_sampling_native_gpu_target_v5': 'development_sampling_native_gpu_target_v6',
    'development_sampling_inference_source_loader_v6': 'development_sampling_inference_source_loader_v7',
}


def source_tree(relative):
    return ast.parse((ROOT / relative).read_text(encoding='utf8'), filename=relative)


def named_node(tree, name, *, kind=ast.FunctionDef):
    matches = [node for node in ast.walk(tree) if isinstance(node, kind) and node.name == name]
    if len(matches) != 1:
        raise AssertionError('Exactly one source definition required: ' + name)
    return matches[0]


def definitions(relative, names, namespace):
    tree = source_tree(relative)
    selected = [copy.deepcopy(node) for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if len(selected) != len(names) or {node.name for node in selected} != set(names):
        raise AssertionError('Closed selected source definitions required: ' + relative)
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, relative, 'exec'), namespace)
    return namespace


def guard_class():
    relative = 'assets/development_sampling_owned_clock_v1.py'
    tree = source_tree(relative)
    constants = ('BACKEND', 'SCHEMA', 'MAX_TICK', 'SAMPLE_KEYS', 'DESCRIPTOR_KEYS', 'UUID_PATTERN')
    namespace = dict(math=math, re=re)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in constants:
                # The original MAX_TICK is the one bounded arithmetic literal.
                if node.targets[0].id == 'MAX_TICK':
                    if ast.dump(node.value) != ast.dump(ast.parse('(1 << 63)-1', mode='eval').body):
                        raise AssertionError('Original bounded QPC tick constant changed')
                    namespace['MAX_TICK'] = (1 << 63) - 1
                else:
                    namespace[node.targets[0].id] = ast.literal_eval(node.value)
    if not set(constants) <= set(namespace):
        raise AssertionError('Original pure Guard constants required')
    definitions(relative, ('OwnedClockError', 'require', 'integer', '_keys',
        'validate_sample', 'validate_descriptor', 'require_domain', 'Guard'), namespace)
    return namespace['Guard']


def cpu_fixture(version, *, callbacks=4, failure=None, cleanup_failure=None):
    """Build source-derived definitions without importing any project module."""
    events = []
    cap_type = type('CpuModelInitCapability', (), {})
    capability = cap_type()
    permission = dict(material=dict(fixture_only=True, raw_fixture='NO_INPUT_BYTES'))
    record = dict(consumed=True, consumptions=1, stage='TARGET_QUERY_ONLY',
        permission=permission, permission_digest=None)
    descriptor = dict(schema='development_sampling_owned_qpc_clock_v1',
        backend='WINDOWS_QPC_RAW_V1', host_id='a' * 64,
        boot_id='00000000-0000-0000-0000-000000000001', frequency_hz=1000,
        owner_nonce='b' * 32, owner_pid=os.getpid(), owner_create_time=1.0,
        owner_start_tick=1000, owner_deadline_tick=901000, wall_seconds=900)

    class CpuEntry:
        def __init__(self):
            self.descriptor = dict(descriptor)
            self.context = dict(worker=dict(pid=os.getpid()))
            self.record = dict(last_sample={key: descriptor[key] for key in
                ('backend', 'host_id', 'boot_id', 'frequency_hz')}, peak_rss_bytes=17)
            self.record['last_sample']['tick'] = 1000

        def check(self, label):
            events.append(('native_check', label))
            self.record['last_sample']['tick'] += 1
            return 100.0

        def phase(self, name, *, stage):
            events.append(('phase', name, stage))
            return dict(name=name, stage=stage, fixture_only=True, actual_authority=False)

    entry = CpuEntry()

    def entry_record(candidate, **unused):
        if candidate is not entry:
            raise AssertionError('The exact original fixture entry is required')
        return entry.record

    bootstrap_tree = source_tree(BOOTSTRAP.format(version))
    native_class = named_node(bootstrap_tree, 'NativeWorkerObservation', kind=ast.ClassDef)
    native_methods = [copy.deepcopy(node) for node in native_class.body
                      if isinstance(node, ast.FunctionDef) and node.name in ('sample', 'host_rss')]
    if {node.name for node in native_methods} != {'sample', 'host_rss'}:
        raise AssertionError('Actual bootstrap sample and RSS paths required')
    native_namespace = dict(copy=copy, _record=entry_record)
    native_module = ast.Module(body=native_methods, type_ignores=[])
    ast.fix_missing_locations(native_module)
    exec(compile(native_module, BOOTSTRAP.format(version), 'exec'), native_namespace)
    CpuEntry.sample = native_namespace['sample']
    CpuEntry.host_rss = native_namespace['host_rss']
    record['native'] = entry
    # The empty closure is explicitly CPU metadata, never material custody.
    record['material'] = types.SimpleNamespace(receipt=lambda: dict(original_files=[]))

    def admission_record(candidate):
        if candidate is not capability:
            raise AssertionError('The same fixture capability is required')
        return record

    admission_namespace = dict(hashlib=hashlib, json=json, os=os, ROOT=ROOT,
        _record=admission_record)
    definitions(ADMISSION.format(version), ('require', '_digest', '_validate_permission',
        'require_model_init_capability', 'native_entry'), admission_namespace)
    record['permission_digest'] = admission_namespace['_digest'](permission)
    admission_module = types.ModuleType('assets.development_sampling_model_init_admission_v' + str(version))
    admission_module.ModelInitCapability = cap_type
    admission_module.require_model_init_capability = admission_namespace['require_model_init_capability']
    original_lookup = admission_namespace['native_entry']

    def native_lookup(candidate):
        events.append(('native_entry', candidate))
        return original_lookup(candidate)

    admission_module.native_entry = mock.Mock(side_effect=native_lookup)
    admission_module.recheck_model_material = mock.Mock(side_effect=lambda candidate:
        events.append(('terminal_material_recheck', candidate)))
    qpc_module = types.ModuleType('assets.development_sampling_qpc_contract_v1')
    qpc_module.clock_module = lambda: types.SimpleNamespace(Guard=guard_class())
    monitor_namespace = dict(copy=copy, weakref=weakref, _KEY=object(),
        _MONITORS=weakref.WeakKeyDictionary(), _ACTION_PHASES={})
    definitions(MONITOR.format(version), ('require', '_fact', '_pure_record', '_InitGuard',
        'ActualModelMonitor', 'require_model_init_monitor'), monitor_namespace)
    monitor_module = types.ModuleType('assets.development_sampling_actual_model_monitor_v' + str(version))
    monitor_module.ActualModelMonitor = monitor_namespace['ActualModelMonitor']
    monitor_module.require_model_init_monitor = monitor_namespace['require_model_init_monitor']
    package = types.ModuleType('assets')
    package.__path__ = []
    modules = {'assets': package, admission_module.__name__: admission_module,
        monitor_module.__name__: monitor_module, qpc_module.__name__: qpc_module}
    for module in (admission_module, monitor_module, qpc_module):
        setattr(package, module.__name__.rsplit('.', 1)[1], module)
    with mock.patch.dict(sys.modules, modules):
        monitor = monitor_module.ActualModelMonitor(monitor_namespace['_KEY'], capability=capability)
    events.clear()

    class CpuCore:
        def __init__(self, candidate):
            if candidate is not capability:
                raise AssertionError('Core fixture must retain the same capability')
            self.source_session = types.SimpleNamespace(receipt=lambda: dict(fixture_only=True))
            events.append(('core_fixture', candidate))

    class CpuBackend:
        def __init__(self, core, candidate_permission, bank, candidate_monitor, *, root):
            if candidate_permission is not permission or candidate_monitor is not monitor or root != ROOT:
                raise AssertionError('Original initialization objects must be retained')
            record['stage'] = 'MODEL_INIT_ONLY'
            events.append(('backend_fixture', core, bank))

    class CpuHandle:
        def __init__(self, key):
            events.append(('handle_fixture', key))

    bank = object()
    raw_callback_native_counts = []

    def verify_material(candidate_material, *, root, check):
        if candidate_material is not permission['material'] or root != ROOT or not callable(check):
            raise AssertionError('The original material and callback must be retained')
        events.append(('raw_verify', candidate_material))
        for index in range(callbacks):
            before = sum(row[0] == 'native_check' for row in events)
            events.append(('raw_callback_before', index))
            check()
            after = sum(row[0] == 'native_check' for row in events)
            raw_callback_native_counts.append(after - before)
            events.append(('raw_callback_after', index))
            if failure is not None and index == 1:
                raise failure
        return dict(fixture_only=True, actual_authority=False)

    verify_mock = mock.Mock(side_effect=verify_material)

    def cleanup(backend, core, candidate_monitor, candidate_bank, cause):
        if candidate_monitor is not monitor or candidate_bank is not bank:
            raise AssertionError('Original cleanup owners must be retained')
        events.append(('owned_cleanup', cause))
        candidate_monitor.failure_facts(cause)
        if cleanup_failure is not None:
            raise cleanup_failure

    owned = types.SimpleNamespace(_InitializationMonitor=type('CpuInitializationProxy', (), {}),
        _FullTorchBackend=CpuBackend, _cleanup_failed_initialization=mock.Mock(side_effect=cleanup))
    backend_namespace = dict(ROOT=ROOT, Path=Path, copy=copy, frozen=types.SimpleNamespace(
        verify_model_material=verify_mock), owned=owned, SourceBoundModelInitBackend=CpuCore,
        ModelInitHandle=CpuHandle, _FACTORY=object(), _HANDLES={},
        _initialization_facts=mock.Mock(return_value=dict(fixture_only=True)))
    definitions('assets/probe_development_sampling_source_cost_v7.py',
        ('SourceCostError', 'require'), backend_namespace)
    definitions(BACKEND.format(version), ('_fact', '_registered_monitor',
        'build_model_init_backend'), backend_namespace)
    # The inherited frozen require retains its original error type.
    return types.SimpleNamespace(version=version, events=events, modules=modules,
        capability=capability, permission=permission, entry=entry, monitor=monitor,
        bank=bank, owned=owned, verify=verify_mock, admission=admission_module,
        counts=raw_callback_native_counts, namespace=backend_namespace)


def run_fixture(fixture):
    with mock.patch.dict(sys.modules, fixture.modules):
        return fixture.namespace['build_model_init_backend'](fixture.capability,
            fixture.bank, fixture.monitor, root=ROOT)


class ModelInitRawRepairChecks(unittest.TestCase):
    def test_raw_reader_once_same_entry_and_monitor_boundary_order(self):
        fixture = cpu_fixture(6)
        handle = run_fixture(fixture)
        fixture.verify.assert_called_once()
        fixture.owned._cleanup_failed_initialization.assert_not_called()
        native_lookups = [call for call in fixture.admission.native_entry.call_args_list]
        self.assertEqual(native_lookups, [mock.call(fixture.capability), mock.call(fixture.capability)])
        self.assertEqual(fixture.counts, [1, 1, 1, 1])
        self.assertIs(fixture.namespace['_HANDLES'][handle]['monitor'], fixture.monitor)
        self.assertEqual(fixture.monitor.actions_started, 1)
        self.assertEqual(fixture.monitor.actions_returned, 1)
        self.assertEqual(fixture.monitor.last_action, 'verify_original_model_material_raw')
        phases = [row for row in fixture.events if row[0] == 'phase']
        self.assertEqual(phases, [('phase', 'model_material_read', 'BEFORE'),
            ('phase', 'model_material_read', 'AFTER'),
            ('phase', 'backend_initialized', 'BEFORE'), ('phase', 'backend_initialized', 'AFTER')])
        start = fixture.events.index(('phase', 'model_material_read', 'BEFORE'))
        raw = next(index for index, row in enumerate(fixture.events) if row[0] == 'raw_verify')
        returned = fixture.events.index(('phase', 'model_material_read', 'AFTER'))
        self.assertLess(start, raw)
        self.assertLess(raw, returned)
        before_labels = [row[1] for row in fixture.events[start:raw] if row[0] == 'native_check']
        after_labels = [row[1] for row in fixture.events[raw:returned] if row[0] == 'native_check']
        self.assertIn('verify_original_model_material_raw:before', before_labels)
        self.assertIn('verify_original_model_material_raw:after', after_labels)

    def test_actual_monitor_five_native_gates_and_single_raw_callback(self):
        for version, expected in ((5, 5), (6, 1)):
            with self.subTest(version=version):
                fixture = cpu_fixture(version, callbacks=3)
                with mock.patch.dict(sys.modules, fixture.modules):
                    fixture.monitor.check('observed_cpu_probe')
                labels = [row[1] for row in fixture.events if row[0] == 'native_check']
                self.assertEqual(labels, ['init_capability_live_original', 'observed_cpu_probe',
                    'fixed_qpc_reader', 'fixed_qpc_reader', 'fixed_job_rss_reader'])
                fixture.events.clear()
                run_fixture(fixture)
                self.assertEqual(fixture.counts, [expected, expected, expected])
                fixture.verify.assert_called_once()
                callbacks = [row for row in fixture.events if row[0] == 'raw_callback_after']
                self.assertEqual(callbacks, [('raw_callback_after', 0),
                    ('raw_callback_after', 1), ('raw_callback_after', 2)])

    def test_raw_failure_sticky_preserves_original_cleanup_and_primary(self):
        for secondary in (None, RuntimeError('CPU_CLEANUP_SECONDARY')):
            with self.subTest(secondary=secondary is not None):
                original = RuntimeError('CPU_ORIGINAL_RAW_FAILURE')
                fixture = cpu_fixture(6, failure=original, cleanup_failure=secondary)
                with self.assertRaises(RuntimeError) as failed:
                    run_fixture(fixture)
                self.assertIs(failed.exception, original)
                self.assertIs(fixture.monitor._primary_failure, original)
                fixture.verify.assert_called_once()
                fixture.owned._cleanup_failed_initialization.assert_called_once()
                self.assertIs(fixture.owned._cleanup_failed_initialization.call_args.args[-1], original)
                self.assertEqual(fixture.counts, [1, 1])
                self.assertEqual(fixture.monitor.actions_started, 1)
                self.assertEqual(fixture.monitor.actions_returned, 0)
                phases = [row for row in fixture.events if row[0] == 'phase']
                self.assertEqual(phases, [('phase', 'model_material_read', 'BEFORE'),
                    ('phase', 'backend_cleanup', 'BEFORE'), ('phase', 'backend_cleanup', 'AFTER')])
                later = mock.Mock()
                native_before = sum(row[0] == 'native_check' for row in fixture.events)
                with mock.patch.dict(sys.modules, fixture.modules):
                    with self.assertRaises(RuntimeError) as repeated:
                        fixture.monitor.action('blocked_after_raw_failure', later)
                self.assertIs(repeated.exception, original)
                later.assert_not_called()
                self.assertEqual(sum(row[0] == 'native_check' for row in fixture.events), native_before)
                if secondary is not None:
                    self.assertEqual(original.model_init_cleanup_secondary,
                        dict(type='RuntimeError', message='CPU_CLEANUP_SECONDARY'))
                    self.assertEqual(fixture.monitor._secondary_failures, [secondary])

    def test_ast_only_raw_wrapper_change_and_canonical_refs_closed(self):
        old = source_tree(BACKEND.format(5))
        new = source_tree(BACKEND.format(6))
        normalized_old = copy.deepcopy(old)
        for node in ast.walk(normalized_old):
            if isinstance(node, ast.ImportFrom) and node.module == 'assets':
                for alias in node.names:
                    alias.name = MIGRATIONS.get(alias.name, alias.name)
        old_build = named_node(normalized_old, 'build_model_init_backend')
        new_build = named_node(new, 'build_model_init_backend')
        old_try = next(node for node in old_build.body if isinstance(node, ast.Try))
        new_try = next(node for node in new_build.body if isinstance(node, ast.Try))
        expected = ast.parse("native = admission.native_entry(capability)\n"
            "monitor.action('verify_original_model_material_raw', lambda: frozen.verify_model_material(\n"
            "    permission['material'], root=ROOT,\n"
            "    check=lambda: native.check('model_init_material:before')))\n").body
        self.assertEqual([ast.dump(node) for node in new_try.body[1:3]],
                         [ast.dump(node) for node in expected])
        normalized_new = copy.deepcopy(new)
        normalized_new_build = named_node(normalized_new, 'build_model_init_backend')
        normalized_new_try = next(node for node in normalized_new_build.body if isinstance(node, ast.Try))
        normalized_new_try.body[1:3] = [copy.deepcopy(old_try.body[1])]
        self.assertEqual(ast.dump(normalized_old), ast.dump(normalized_new))
        canonical = [alias.name for node in ast.walk(new)
                     if isinstance(node, ast.ImportFrom) and node.module == 'assets'
                     for alias in node.names if alias.name.startswith('development_sampling_')
                     and alias.name not in ('development_sampling_full_backend_v2',)]
        self.assertEqual(set(canonical), set(MIGRATIONS.values()))
        self.assertEqual(len(canonical), 6)
        for name in canonical:
            self.assertTrue((ROOT / 'assets' / (name + '.py')).is_file(), name)
        self.assertFalse(any(name in MIGRATIONS for name in canonical))
        initialize = named_node(new, 'initialize')
        self.assertIn("mmap=True", ast.unparse(initialize))
        self.assertIn("weights_only=True", ast.unparse(initialize))


if __name__ == '__main__':
    unittest.main(verbosity=2)
