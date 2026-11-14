"""Six fresh CPU controls for E201 observation-only progress integration.

Only fixed source AST and unregistered Monitor refusals are examined. No
positive native entry/capability/Monitor fixture is registered, no model or
scientific array is decoded, and no older E200 control is executed here.
"""
import ast
import copy
import importlib.abc
import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v3.py'
ADMISSION = 'assets/development_sampling_model_init_admission_v3.py'
MONITOR = 'assets/development_sampling_actual_model_monitor_v3.py'
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v3.py'
RENAMES = {
    'development_sampling_model_init_admission_v2': 'development_sampling_model_init_admission_v3',
    'development_sampling_actual_model_monitor_v2': 'development_sampling_actual_model_monitor_v3',
    'development_sampling_native_gpu_target_v2': 'development_sampling_native_gpu_target_v3',
    'development_sampling_inference_source_loader_v3': 'development_sampling_inference_source_loader_v4',
    'development_sampling_source_bound_model_init_backend_v2': 'development_sampling_source_bound_model_init_backend_v3',
    'development_sampling_native_model_init_bootstrap_v2': 'development_sampling_native_model_init_bootstrap_v3',
    'development_sampling_native_model_init_parent_v2': 'development_sampling_native_model_init_parent_v3',
    'development_sampling_native_model_init_worker_v2': 'development_sampling_native_model_init_worker_v3',
    'probe_development_sampling_native_model_init_v2': 'probe_development_sampling_native_model_init_v3',
    'e200_native_model_init_v2_20261011': 'e201_native_model_init_20261011',
}
ACTION_PHASES = {
    'physical_target_query': ('nvml_target', True, True),
    'torch_import': ('torch_import', True, True),
    'verify_current_target': ('target_verify', True, True),
    'inference_source_import': ('inference_source_import', True, True),
    'encoder_construct': ('encoder_construct', True, True),
    'checkpoint_material_read': ('checkpoint_load', True, True),
    'checkpoint_encoder_hash': ('encoder_state_load', True, False),
    'model_load_state_dict': ('model_state_load', True, True),
    'model_cuda_transfer': ('encoder_state_load', False, True),
    'diffusion_construct': ('model_construct', True, True),
}
PHASE_NAMES = {
    'worker_ready', 'material_capture', 'material_recheck_before_init', 'material_recheck_after_init',
    'model_material_read', 'framework_enable', 'torch_import', 'bank_decode', 'nvml_target', 'target_verify',
    'inference_source_import', 'encoder_construct', 'checkpoint_load', 'model_checkpoint_load',
    'encoder_state_load', 'model_construct', 'model_state_load', 'backend_initialized',
    'backend_cleanup', 'entry_retire', 'query_close', 'terminal_raw_recheck',
}


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def mapped(path):
    source = (ROOT / path).read_text(encoding='utf8')
    schema = next(line for line in source.splitlines() if line.startswith('SCHEMA = '))
    for original, current in RENAMES.items():
        source = source.replace(original, current)
    changed_schema = next(line for line in source.splitlines() if line.startswith('SCHEMA = '))
    source = source.replace(changed_schema, schema)
    return ast.parse(source, filename=path)


def klass(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def body(source):
    return ast.parse(source).body


def at_statement(container, source):
    wanted = dump(body(source)[0])
    matches = [index for index, node in enumerate(container.body) if dump(node) == wanted]
    if len(matches) != 1:
        raise AssertionError('Exactly one declared adaptation anchor required: ' + source)
    return matches[0]


def insert_before(container, anchor, addition):
    index = at_statement(container, anchor)
    container.body[index:index] = body(addition)


def insert_after(container, anchor, addition):
    index = at_statement(container, anchor) + 1
    container.body[index:index] = body(addition)


def adapted_admission():
    expected = mapped('assets/development_sampling_model_init_admission_v2.py')
    opening = function(expected, 'open_model_init_entry')
    insert_before(opening, "native.check('init_material_capture_before')",
                  "native.phase('material_capture', stage='BEFORE')")
    insert_after(opening, """custody = material.capture_material_files(ROOT, material.trusted_profile(),
        fixture_only=False, check=lambda: native.check('init_material_capture'))""",
                 "native.phase('material_capture', stage='AFTER')")
    consuming = function(expected, 'consume_model_init_entry')
    insert_before(consuming, "row['native'].check('init_entry_consume_before')",
                  "row['native'].phase('material_recheck_before_init', stage='BEFORE')")
    insert_after(consuming, """material.recheck_material_files(row['material'], expected_profile=material.trusted_profile(),
        check=lambda: row['native'].check('init_entry_raw_material_recheck'))""",
                 "row['native'].phase('material_recheck_before_init', stage='AFTER')")
    terminal = function(expected, 'recheck_model_material')
    insert_after(terminal, "require_model_init_capability(token, stage='MODEL_INIT_ONLY')",
                 "row['native'].phase('material_recheck_after_init', stage='BEFORE')")
    original_return = """return material.recheck_material_files(row['material'], expected_profile=material.trusted_profile(),
        check=lambda: row['native'].check('init_terminal_original_material_recheck'))"""
    index = at_statement(terminal, original_return)
    terminal.body[index:index+1] = body("""
result = material.recheck_material_files(row['material'], expected_profile=material.trusted_profile(),
    check=lambda: row['native'].check('init_terminal_original_material_recheck'))
row['native'].phase('material_recheck_after_init', stage='AFTER')
return result
""")
    retiring = function(expected, 'retire_model_init_entry')
    insert_before(retiring, "row['stage'] = 'CLOSED'", "row['native'].phase('entry_retire', stage='BEFORE')")
    insert_after(retiring, "row['stage'] = 'CLOSED'", "row['native'].phase('entry_retire', stage='AFTER')")
    return expected


def adapted_monitor():
    expected = mapped('assets/development_sampling_actual_model_monitor_v2.py')
    index = at_statement(expected, '_MONITORS = weakref.WeakKeyDictionary()') + 1
    expected.body.insert(index, ast.Assign(targets=[ast.Name(id='_ACTION_PHASES', ctx=ast.Store())],
                                           value=ast.parse(repr(ACTION_PHASES)).body[0].value))
    monitor = klass(expected, 'ActualModelMonitor')
    index = monitor.body.index(function(monitor, 'action'))
    monitor.body[index:index] = body("""
def phase(self, name, *, stage):
    _pure_record(self)
    return self._native.phase(name, stage=stage)
""")
    action = function(monitor, 'action')
    action_try = next(node for node in action.body if isinstance(node, ast.Try))
    insert_before(action_try, 'result = operation()', """
phase = _ACTION_PHASES.get(label)
if phase is not None and phase[1]:
    self.phase(phase[0], stage='BEFORE')
""")
    insert_after(action_try, 'self.actions_returned += 1', """
if phase is not None and phase[2]:
    self.phase(phase[0], stage='AFTER')
""")
    return expected


def adapted_backend():
    expected = mapped('assets/development_sampling_source_bound_model_init_backend_v2.py')
    closing = function(klass(expected, 'ModelInitHandle'), 'close')
    insert_after(closing, "backend = record['backend']",
                 "record['monitor'].phase('backend_cleanup', stage='BEFORE')")
    close_try = next(node for node in closing.body if isinstance(node, ast.Try))
    close_try.finalbody[:0] = body("record['monitor'].phase('backend_cleanup', stage='AFTER')")
    factory = function(expected, 'build_model_init_backend')
    factory_try = next(node for node in factory.body if isinstance(node, ast.Try))
    material_read = """frozen.verify_model_material(permission['material'], root=ROOT,
    check=lambda: monitor.check('model_init_material:before'))"""
    insert_before(factory_try, material_read, "monitor.phase('model_material_read', stage='BEFORE')")
    insert_after(factory_try, material_read, """
monitor.phase('model_material_read', stage='AFTER')
monitor.phase('backend_initialized', stage='BEFORE')
""")
    insert_after(factory_try, "monitor.check('model_init_terminal_original_owner')",
                 "monitor.phase('backend_initialized', stage='AFTER')")
    failure = factory_try.handlers[0]
    failure.body[:0] = body("monitor.phase('backend_cleanup', stage='BEFORE')")
    cleanup_try = next(node for node in failure.body if isinstance(node, ast.Try))
    if cleanup_try.finalbody:
        raise AssertionError('Original failure cleanup has no replacement finally')
    cleanup_try.finalbody = body("monitor.phase('backend_cleanup', stage='AFTER')")
    return expected


class ModelInitProgressChecks(unittest.TestCase):
    def test_phase_contract_is_fixed_bounded_and_observation_only(self):
        from assets import development_sampling_native_model_init_bootstrap_v3 as bootstrap
        self.assertEqual(bootstrap.PHASE_NAMES, frozenset(PHASE_NAMES))
        self.assertEqual(bootstrap.PHASE_STAGES, ('BEFORE', 'AFTER'))
        self.assertEqual(bootstrap.PHASE_EVENT_CAP, 2*len(PHASE_NAMES))
        self.assertEqual(bootstrap.PHASE_LINE_CAP_BYTES, 2048)
        contract = bootstrap.phase_contract()
        self.assertEqual(contract['maximum_events'], 2*len(PHASE_NAMES))
        self.assertEqual(contract['output_fd'], 2)
        self.assertIs(contract['actual_authority'], False)
        self.assertIs(contract['observation_only'], True)
        self.assertIs(contract['fsync_claimed'], False)
        self.assertIs(contract['native_birth_freshly_requeried'], False)
        self.assertEqual(contract['duplicate_behavior'], 'RETURN_ORIGINAL_EVENT_WITHOUT_SAMPLING_OR_IO')
        self.assertEqual(contract['errors_behavior'], 'SAVE_FAILURE_WITHOUT_BLOCKING_CLEANUP')
        forged = object.__new__(bootstrap.NativeWorkerObservation)
        with mock.patch.object(os, 'write', side_effect=AssertionError('Pure request issued stderr IO')) as write:
            with mock.patch.object(bootstrap.NativeWorkerObservation, 'cleanup_sample',
                                   side_effect=AssertionError('Unregistered entry sampled original QPC')) as sample:
                self.assertEqual(bootstrap.validate_phase_request('backend_cleanup', 'AFTER'),
                                 ('backend_cleanup', 'AFTER'))
                for name, stage in ((True, 'BEFORE'), ({}, 'BEFORE'), ('encoder_construct', True),
                                    ('model_forward', 'BEFORE'), ('backend_cleanup', 'after')):
                    with self.subTest(name=name, stage=stage):
                        with self.assertRaises(RuntimeError):
                            bootstrap.validate_phase_request(name, stage)
                with self.assertRaises(RuntimeError):
                    forged.phase('backend_cleanup', stage='AFTER')
                write.assert_not_called()
                sample.assert_not_called()
        self.assertNotIn(forged, bootstrap._ENTRIES)
        tree = parsed(BOOTSTRAP)
        entry = klass(tree, 'NativeWorkerObservation')
        phase = function(entry, 'phase')
        self.assertEqual([arg.arg for arg in phase.args.args], ['self', 'name'])
        self.assertEqual([arg.arg for arg in phase.args.kwonlyargs], ['stage'])
        self.assertEqual(phase.args.kw_defaults, [None])
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {'check', 'host_rss', 'stop_requested'} for node in ast.walk(phase)))
        self.assertEqual([dump(node) for node in phase.body[:4]], [dump(node) for node in body("""
key = validate_phase_request(name,stage)
r = _record(self)
if key in r['phase_index']:
    return copy.deepcopy(r['phase_index'][key])
require(len(r['phase_events']) < PHASE_EVENT_CAP,'Bounded one event per exact phase pair')
""")])
        self.assertEqual(dump(phase.body[5]), dump(body("r['phase_index'][key] = fact")[0]))
        self.assertEqual(dump(phase.body[6]), dump(body("r['phase_events'].append(fact)")[0]))
        clocks = [node for node in ast.walk(phase) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == 'cleanup_sample']
        self.assertEqual(len(clocks), 1)
        writes = [node for node in ast.walk(phase) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and dump(node.func) == dump(body('os.write')[0].value)]
        self.assertEqual([dump(node) for node in writes], [dump(body('os.write(2,raw)')[0].value)])
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {'fsync', 'open', 'replace', 'publish', 'require_model_init_capability'}
            for node in ast.walk(phase)))
        event = next(node.value for node in phase.body if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == 'event' for target in node.targets))
        fields = {keyword.arg: keyword.value for keyword in event.keywords}
        for name, expected in (('actual_authority', False), ('scientific_completion', False),
                               ('observation_only', True), ('native_birth_freshly_requeried', False)):
            self.assertEqual(dump(fields[name]), dump(ast.Constant(value=expected)))
        self.assertEqual(dump(fields['protocol_binding']), dump(body("copy.deepcopy(_BOOT['protocol_binding'])")[0].value))
        self.assertEqual(dump(fields['original_worker_pid']), dump(body("ctx['worker']['pid']")[0].value))
        self.assertEqual(dump(fields['original_worker_native_create_time_100ns']),
                         dump(body("ctx['worker']['native_create_time_100ns']")[0].value))
        protected = [node for node in phase.body if isinstance(node, ast.Try)]
        self.assertEqual(len(protected), 2)
        for attempt in protected:
            self.assertEqual(len(attempt.handlers), 1)
            self.assertEqual(dump(attempt.handlers[0].type), dump(body('BaseException')[0].value))
            self.assertFalse(any(isinstance(node, ast.Raise) for node in ast.walk(attempt.handlers[0])))
        write_attempt = protected[1]
        self.assertEqual(dump(write_attempt.body[1]), dump(body(
            "require(len(raw) <= PHASE_LINE_CAP_BYTES,'Bounded one-line phase metadata')")[0]))
        self.assertEqual(dump(write_attempt.body[2]), dump(body("""
require(r['support'].export_bytes(OUT)+len(raw)+r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'],
    'Original namespace cap includes the next phase line')
""")[0]))

    def test_monitor_phase_rejects_forged_before_forwarding(self):
        from assets import development_sampling_actual_model_monitor_v3 as monitors
        class NativeCanary:
            def phase(self, *args, **kwargs):
                raise AssertionError('Unregistered Monitor reached native phase')
        class Subtype(monitors.ActualModelMonitor):
            pass
        forged = object.__new__(monitors.ActualModelMonitor)
        forged._native = NativeCanary()
        subtype = object.__new__(Subtype)
        subtype._native = NativeCanary()
        with mock.patch.object(os, 'write', side_effect=AssertionError('Unregistered phase wrote stderr')) as write:
            for candidate in (None, True, {}, object(), forged, subtype):
                with self.subTest(candidate=type(candidate).__name__):
                    with self.assertRaises(ValueError):
                        monitors.ActualModelMonitor.phase(candidate, 'backend_cleanup', stage='BEFORE')
            write.assert_not_called()
        self.assertNotIn(forged, monitors._MONITORS)
        self.assertNotIn(subtype, monitors._MONITORS)

    def test_monitor_action_records_return_before_postcheck_without_changing_gate(self):
        expected = adapted_monitor()
        actual = parsed(MONITOR)
        self.assertEqual(dump(function(klass(expected, 'ActualModelMonitor'), 'action')),
                         dump(function(klass(actual, 'ActualModelMonitor'), 'action')))
        mapping = next(node.value for node in actual.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == '_ACTION_PHASES' for target in node.targets))
        self.assertEqual(ast.literal_eval(mapping), ACTION_PHASES)
        phase = function(klass(actual, 'ActualModelMonitor'), 'phase')
        self.assertEqual(dump(phase), dump(function(klass(expected, 'ActualModelMonitor'), 'phase')))
        action_try = next(node for node in function(klass(actual, 'ActualModelMonitor'), 'action').body
                          if isinstance(node, ast.Try))
        returned = at_statement(action_try, 'self.actions_returned += 1')
        postcheck = at_statement(action_try, "self.check(label+':after')")
        self.assertEqual(postcheck, returned+2)
        self.assertIsInstance(action_try.body[returned+1], ast.If)
        self.assertEqual(dump(action_try.body[returned+1]), dump(body("""
if phase is not None and phase[2]:
    self.phase(phase[0], stage='AFTER')
""")[0]))

    def test_material_capture_and_rechecks_use_original_native_phase(self):
        self.assertEqual(dump(adapted_admission()), dump(parsed(ADMISSION)))
        # Complete old-v2 equivalence preserves every original 16-file read,
        # its check callback, once/consume flags and original dict identity.
        opening = function(parsed(ADMISSION), 'open_model_init_entry')
        before = at_statement(opening, "native.phase('material_capture', stage='BEFORE')")
        first_check = at_statement(opening, "native.check('init_material_capture_before')")
        self.assertEqual(first_check, before+1)
        consuming = function(parsed(ADMISSION), 'consume_model_init_entry')
        after = at_statement(consuming, "row['native'].phase('material_recheck_before_init', stage='AFTER')")
        self.assertEqual(at_statement(consuming, "row['native'].check('init_entry_consume_after')"), after+1)

    def test_backend_scientific_initializer_is_exact_after_explicit_phase_removal(self):
        old = mapped('assets/development_sampling_source_bound_model_init_backend_v2.py')
        current = parsed(BACKEND)
        self.assertEqual(dump(function(klass(old, 'SourceBoundModelInitBackend'), 'initialize')),
                         dump(function(klass(current, 'SourceBoundModelInitBackend'), 'initialize')))
        self.assertEqual(dump(function(old, '_initialization_facts')),
                         dump(function(current, '_initialization_facts')))
        # These two production files have no direct phase insertion: all
        # actual loader/NVML semantics are exact canonical-name migrations.
        self.assertEqual(dump(mapped('assets/development_sampling_inference_source_loader_v3.py')),
                         dump(parsed('assets/development_sampling_inference_source_loader_v4.py')))
        self.assertEqual(dump(mapped('assets/development_sampling_native_gpu_target_v2.py')),
                         dump(parsed('assets/development_sampling_native_gpu_target_v3.py')))

    def test_original_cleanup_and_chain_have_only_declared_phase_adaptations(self):
        self.assertEqual(dump(adapted_backend()), dump(parsed(BACKEND)))
        self.assertEqual(dump(adapted_monitor()), dump(parsed(MONITOR)))
        old = mapped('assets/development_sampling_source_bound_model_init_backend_v2.py')
        current = parsed(BACKEND)
        for name in ('prepare', 'seed', 'sample'):
            self.assertEqual(dump(function(klass(old, 'SourceBoundModelInitBackend'), name)),
                             dump(function(klass(current, 'SourceBoundModelInitBackend'), name)))
        for name in ('begin_cleanup', 'detach_removed_hook', 'finish_cleanup', 'before_forward'):
            self.assertEqual(dump(function(klass(mapped('assets/development_sampling_actual_model_monitor_v2.py'),
                                                'ActualModelMonitor'), name)),
                             dump(function(klass(parsed(MONITOR), 'ActualModelMonitor'), name)))


if __name__ == '__main__':
    unittest.main()
