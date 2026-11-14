"""Thirty-two current-reader controls using bound sources and CPU metadata.

Synthetic raw control evidence exercises the reader interfaces. It grants no
live registration, native capability, model, GPU, or physical input proof.
Historical test methods are never invoked.
"""
import ast
import builtins
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from assets import development_sampling_current_native_protocol_v4 as compiler
from assets import development_sampling_native_reader_adapter_v2 as adapter
from assets import development_sampling_native_model_init_bootstrap_v14 as boot
from assets import probe_development_sampling_native_model_init_v14 as outer
from assets import development_sampling_model_init_admission_v14 as admission
from assets import probe_development_sampling_native_reader_adapter_v2 as cpu_driver

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e225_native_reader_adapters_cpu_r2_20261012'
SOURCE = 'tests/regression/development_sampling_native_reader_adapter_v2_checks.py'
DRIVER = 'assets/probe_development_sampling_native_reader_adapter_v2.py'
MODULE = 'tests.regression.development_sampling_native_reader_adapter_v2_checks'
BOOT = 'assets/development_sampling_native_model_init_bootstrap_v14.py'
OUTER = 'assets/probe_development_sampling_native_model_init_v14.py'
CASE_FACTS = {}


def save(case, **facts):
    if case in CASE_FACTS:
        raise AssertionError('One saved observation per fresh case')
    CASE_FACTS[case] = json.loads(json.dumps(dict(synthetic_only=True,
        actual_authority=False, can_launch=False, native_calls=0, model_calls=0,
        gpu_calls=0, live_capabilities_issued=0, physical_inputs_observed=False,
        physical_release_certified=False, **facts), allow_nan=False))


def binding(path, raw):
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False) + '\n').encode('utf8')


def source_inputs():
    protocol = json.loads((OUT / 'protocol_v1.json').read_bytes())
    bindings = {row['binding']['path']: row['binding']
        for row in protocol['frozen_probe_sources']}
    payloads = {}
    for path, expected in bindings.items():
        raw = (ROOT / path).read_bytes()
        if binding(path, raw) != expected:
            raise AssertionError('Current frozen selected source: ' + path)
        payloads[path] = raw
    return protocol, payloads, bindings


def function_node(payloads, path, name):
    tree = ast.parse(payloads[path], filename=path)
    for part in name.split('.'):
        tree = next(node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == part)
    return copy.deepcopy(tree)


def calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def call_name(node):
    target = node.func
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ''


def native_declaration(name):
    """Typed declarations only; no path, DLL, GPU, or material is observed."""
    raw = b'synthetic declaration'
    identity = dict(device=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4)
    if name == 'closed_shell_environment':
        return {'COMSPEC': r'C:\Windows\System32\cmd.exe'}
    if name == 'debug_system_directory':
        return r'C:\Windows\System32'
    if name == 'stdlib_shell_source_snapshot':
        return dict(binding=binding('C:/synthetic/subprocess.py', raw), identity=identity)
    if name == 'gpu_target_snapshot':
        return dict(path='C:/Windows/System32/nvml.dll', identity=identity,
            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    if name == 'target_gpu':
        return dict(gpu_name='SYNTHETIC_DECLARATION_ONLY',
            gpu_uuid='GPU-00000000-0000-0000-0000-000000000000')
    if name == 'external_material_context':
        return dict(schema='e225_external_material_context_declaration_v1',
            binding=binding('logs/synthetic_material_context.json', raw), declaration_only=True)
    raise AssertionError('Closed declaration fixture')


class ReaderFixture:
    def __init__(self):
        self.cpu_protocol, self.payloads, self.bindings = source_inputs()
        self.contract = copy.deepcopy(json.loads((OUT / 'integration_plan_v1.json').read_bytes())['current_native_contract'])
        self.blueprint = copy.deepcopy(self.contract['blueprint'])
        self.prefix = OUT.relative_to(ROOT).as_posix() + '/'
        self.protocol_binding = binding(self.prefix + 'protocol_v1.json',
            (OUT / 'protocol_v1.json').read_bytes())
        self.cases = list(self.contract['control_contract']['cases'])
        self.marker = dict(attempt=1, automatic_retries=0,
            protocol_binding=self.protocol_binding)
        self.stdout = dict(status='PASS', tests=32, failures=0, errors=0,
            skipped=0, native_jobs=0, model_calls=0, optimizer_updates=0,
            arrays_decoded=False, control_attempts=1)
        self.stderr = '\n'.join(name + ' ... ok' for name in self.cases) + '\n\nRan 32 tests in 0.001s\n\nOK\n'
        self.peer = dict(status='PASS', blocking_findings=[],
            protocol_binding=self.protocol_binding,
            frozen_probe_sources=copy.deepcopy(self.cpu_protocol['frozen_probe_sources']))
        self.receipt = dict(schema=compiler.RECEIPT_SCHEMA, status='PASS',
            tests=32, fresh_tests=32, retained_tests=0, failures=0, errors=0,
            skipped=0, control_attempts=1, protocol_binding=self.protocol_binding,
            contract_sha256=compiler.canonical_contract_sha256(self.contract),
            sources=copy.deepcopy(self.contract['sources']), log_binding=None,
            stdout_binding=None, marker_binding=None, source_review_binding=None,
            observations=copy.deepcopy(compiler.OBSERVATIONS))
        self.envelope = adapter.operational_envelope(self.contract)
        self.refresh()

    def refresh(self):
        self.marker_raw = encoded(self.marker)
        self.stdout_raw = encoded(self.stdout)
        self.stderr_raw = self.stderr.encode('utf8')
        self.source_review_raw = encoded(self.peer)
        self.marker_binding = binding(self.prefix + 'controls_consumed_v1.json', self.marker_raw)
        self.stdout_binding = binding(self.prefix + 'controls_stdout_v1.txt', self.stdout_raw)
        self.stderr_binding = binding(self.prefix + 'controls_stderr_v1.txt', self.stderr_raw)
        self.source_review_binding = binding(self.prefix + 'source_peer_review_v1.json', self.source_review_raw)
        self.receipt.update(log_binding=self.stderr_binding,
            stdout_binding=self.stdout_binding, marker_binding=self.marker_binding,
            source_review_binding=self.source_review_binding)

    def bundle(self, role):
        path = BOOT if role in ('bootstrap_load', 'worker_registration') else OUTER
        return dict(current_contract=copy.deepcopy(self.contract),
            control_receipt=copy.deepcopy(self.receipt), marker_raw=self.marker_raw,
            stderr_raw=self.stderr_raw, stdout_raw=self.stdout_raw,
            protocol_binding=copy.deepcopy(self.protocol_binding),
            stderr_binding=copy.deepcopy(self.stderr_binding),
            stdout_binding=copy.deepcopy(self.stdout_binding),
            marker_binding=copy.deepcopy(self.marker_binding),
            source_review_raw=self.source_review_raw,
            source_review_binding=copy.deepcopy(self.source_review_binding),
            operational_envelope=copy.deepcopy(self.envelope),
            reader_source_binding=copy.deepcopy(self.bindings[path]))

    def verify(self, role, bundle=None):
        return adapter.validate_reader_metadata(self.bundle(role) if bundle is None else bundle,
            reader_role=role, payloads=self.payloads, bindings=self.bindings)

    def actor(self, role, bundle=None):
        module = boot if role in ('bootstrap_load', 'worker_registration') else outer
        return module._verify_current_reader_metadata(self.bundle(role) if bundle is None else bundle,
            reader_role=role, payloads=self.payloads, bindings=self.bindings)

    def definition(self):
        return compiler.compile_protocol(self.blueprint, payloads=self.payloads,
            bindings=self.bindings)

    def facts(self, role, result):
        return dict(reader_role=role, source_binding=self.bundle(role)['reader_source_binding'],
            status=result['status'], missing_native_input_fields=result['missing_native_input_fields'],
            current_fresh_cases=result['current_fresh_cases'], proof_fixture_only=True)

    def declaration_only(self, role, name):
        value = self.bundle(role)
        value['operational_envelope'][name] = native_declaration(name)
        return self.actor(role, value)

    def malformed_declaration(self, role, name, value):
        broken = self.bundle(role)
        broken['operational_envelope'][name] = value
        return self.actor(role, broken)

    def capture(self, role, *, fail_raw=None, fail_source=None, control_patch=None, control_delete=None):
        """Run actual reader AST with closed raw/source callbacks, not live IO."""
        module = boot if role in ('bootstrap_load', 'worker_registration') else outer
        path = BOOT if module is boot else OUTER
        rows = {row['binding']['path']: row for row in self.blueprint['frozen_probe_sources']}
        actual_control = dict(status='PASS', tests=32, fresh_tests=32, retained_tests=0,
            failures=0, errors=0, skipped=0, control_attempts=1,
            current_contract_sha256=compiler.canonical_contract_sha256(self.contract),
            sources=copy.deepcopy(self.contract['sources']), protocol_binding=copy.deepcopy(self.protocol_binding),
            raw_log_binding=copy.deepcopy(self.stderr_binding), raw_stdout_binding=copy.deepcopy(self.stdout_binding),
            control_marker_binding=copy.deepcopy(self.marker_binding),
            source_review_binding=copy.deepcopy(self.source_review_binding), exact_named_headers=True,
            case_facts_match_named_methods=True,
            case_facts={name.split(' ', 1)[0]:dict(synthetic_only=True, actual_authority=False)
                for name in self.cases}, **cpu_driver.policy())
        if control_patch is not None:
            actual_control.update(copy.deepcopy(control_patch))
        if control_delete is not None:
            for name in control_delete: actual_control.pop(name, None)
        actual_raw = encoded(actual_control)
        raw_files = {
            self.protocol_binding['path']: (OUT / 'protocol_v1.json').read_bytes(),
            self.prefix + 'control_receipt_v1.json': actual_raw,
            self.marker_binding['path']: self.marker_raw,
            self.stderr_binding['path']: self.stderr_raw,
            self.stdout_binding['path']: self.stdout_raw,
            self.source_review_binding['path']: self.source_review_raw}
        evidence = dict(protocol_binding=copy.deepcopy(self.protocol_binding),
            control_receipt_binding=binding(self.prefix + 'control_receipt_v1.json', actual_raw),
            marker_binding=copy.deepcopy(self.marker_binding),
            stderr_binding=copy.deepcopy(self.stderr_binding),
            stdout_binding=copy.deepcopy(self.stdout_binding),
            source_review_binding=copy.deepcopy(self.source_review_binding))
        thin = dict(current_reader_contract=copy.deepcopy(self.contract),
            reader_evidence=evidence, operational_envelope=copy.deepcopy(self.envelope))
        trace = []
        def read_raw(filename, maximum, *, allow_empty=False):
            name = Path(filename).relative_to(ROOT).as_posix()
            trace.append(dict(stage='raw', path=name, maximum=maximum))
            if fail_raw is not None and name == fail_raw[0]:
                raise fail_raw[1]
            raw = self.payloads[name] if name in self.payloads else raw_files[name]
            if len(raw) > maximum or (not raw and not allow_empty):
                raise AssertionError('Fixture bounded raw read')
            identity = copy.deepcopy(rows[name]['identity']) if name in rows else dict(
                device=1, inode=2, size=len(raw), mtime_ns=3, ctime_ns=4)
            return raw, identity
        boot_namespace = dict(boot.__dict__)
        boot_namespace.update(__name__='e225_closed_raw_bootstrap', __package__='', read_raw=read_raw)
        names = ('require', 'strict_json', 'read_source')
        exec(compile(ast.Module(body=[function_node(self.payloads, BOOT, name) for name in names],
            type_ignores=[]), BOOT, 'exec'), boot_namespace)
        original_source = boot_namespace['read_source']
        def read_source(row):
            name = row['binding']['path']; trace.append(dict(stage='source', path=name))
            if fail_source is not None and name == fail_source[0]:
                raise fail_source[1]
            return original_source(row)
        fake_boot = types.SimpleNamespace(**{name: boot_namespace[name] for name in (
            'ROOT', 'require', 'strict_json', 'validate_source_rows')})
        fake_boot.read_raw = read_raw; fake_boot.read_source = read_source
        allowed = {'development_sampling_native_model_init_bootstrap_v14': fake_boot,
            'development_sampling_native_reader_adapter_v2': adapter,
            'development_sampling_current_native_protocol_v4': compiler}
        native_import = builtins.__import__
        def imported(name, globals=None, locals=None, fromlist=(), level=0):
            if not level and name == 'assets':
                trace.append(dict(stage='import', names=list(fromlist)))
                if any(item not in allowed for item in fromlist):
                    raise AssertionError('Undeclared project import during CPU capture')
                return types.SimpleNamespace(**{item: allowed[item] for item in fromlist})
            if not level and name.startswith('assets.'):
                item = name.split('.', 1)[1]
                if item not in allowed:
                    raise AssertionError('Undeclared project import during CPU capture')
                trace.append(dict(stage='import', names=[item]))
                return allowed[item]
            return native_import(name, globals, locals, fromlist, level)
        namespace = dict(module.__dict__)
        namespace.update(__name__='e225_closed_selected_reader_' + role,
            __package__='', read_raw=read_raw, read_source=read_source)
        namespace['__builtins__'] = dict(vars(builtins), __import__=imported)
        nodes = [function_node(self.payloads, path, name) for name in (
            'require', '_capture_current_reader_evidence', '_verify_current_reader_metadata',
            '_read_current_reader_metadata')]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), namespace)
        try:
            result = namespace['_read_current_reader_metadata'](thin, reader_role=role)
        except BaseException as error:
            error.reader_capture_trace = trace
            raise
        return result, trace


def assert_staged(case, result, role):
    case.assertEqual(result['status'], 'CURRENT_READER_METADATA_VALID_STAGED')
    case.assertEqual(result['reader_role'], role)
    for key in ('current_reader_proof_valid', 'source_catalog_verified', 'current_controls_verified'):
        case.assertIs(result[key], True)
    case.assertEqual(result['current_fresh_cases'], 32)
    for key in ('can_launch', 'native_authority_issued', 'capability_issued',
                'resource_ready', 'physical_inputs_observed', 'native_configuration_fresh_verified'):
        case.assertIs(result[key], False)


class NativeReaderAdapterChecks(unittest.TestCase):
    def test_bootstrap_reader_current_proof_uses_current_bound_helper(self):
        f = ReaderFixture(); result = f.actor('bootstrap_load')
        assert_staged(self, result, 'bootstrap_load')
        self.assertEqual(result['reader_source_binding'], f.bindings[BOOT])
        captured, trace = f.capture('bootstrap_load'); assert_staged(self, captured, 'bootstrap_load')
        self.assertEqual([row['path'] for row in trace if row['stage'] == 'source'], sorted(f.payloads))
        save(self._testMethodName, **f.facts('bootstrap_load', result),
            actual_reader_source_callbacks=len(f.payloads), capture_trace=trace)

    def test_bootstrap_reader_legacy_aggregate_cannot_replace_current_proof(self):
        f = ReaderFixture(); value = f.bundle('bootstrap_load')
        for patch in (dict(fresh_tests=8, retained_tests=42, tests=50),
                      dict(schema='e215_native_model_init_v10'), dict(sources=[])):
            broken = copy.deepcopy(value); broken['control_receipt'].update(patch)
            with self.assertRaises(ValueError): f.actor('bootstrap_load', broken)
        save(self._testMethodName, reader_role='bootstrap_load', legacy_rejected=True)

    def test_bootstrap_reader_raw_marker_failure_is_not_a_cached_pass(self):
        f = ReaderFixture(); value = f.bundle('bootstrap_load')
        value['marker_raw'] += b' '
        with self.assertRaises(ValueError): f.actor('bootstrap_load', value)
        self.assertIs(f.actor('bootstrap_load')['current_reader_proof_valid'], True)
        first = OSError('synthetic original marker read failure')
        with self.assertRaises(OSError) as caught:
            f.capture('bootstrap_load', fail_raw=(f.marker_binding['path'], first))
        self.assertIs(caught.exception, first)
        self.assertEqual(first.reader_capture_trace[-1]['path'], f.marker_binding['path'])
        save(self._testMethodName, reader_role='bootstrap_load', raw_mismatch_rejected=True,
            first_read_error_preserved=True, capture_failure_prefix=first.reader_capture_trace)

    def test_bootstrap_reader_rejects_outer_role_before_shared_dispatch(self):
        f = ReaderFixture()
        with mock.patch.object(adapter, 'validate_reader_metadata', side_effect=AssertionError('Wrong role dispatched')):
            with self.assertRaises(ValueError):
                boot._verify_current_reader_metadata(f.bundle('outer_run'), reader_role='outer_run',
                    payloads=f.payloads, bindings=f.bindings)
        save(self._testMethodName, reader_role='bootstrap_load', wrong_role_dispatches=0)

    def test_outer_sources_reader_current_proof_uses_current_bound_helper(self):
        f = ReaderFixture(); result = f.actor('outer_sources')
        assert_staged(self, result, 'outer_sources')
        self.assertEqual(result['reader_source_binding'], f.bindings[OUTER])
        captured, trace = f.capture('outer_sources'); assert_staged(self, captured, 'outer_sources')
        self.assertEqual([row['path'] for row in trace if row['stage'] == 'source'], sorted(f.payloads))
        save(self._testMethodName, **f.facts('outer_sources', result),
            actual_reader_source_callbacks=len(f.payloads), capture_trace=trace)

    def test_outer_sources_reader_legacy_count_63_is_not_current_inventory(self):
        f = ReaderFixture(); value = f.bundle('outer_sources')
        value['current_contract']['source_count'] = 63
        with self.assertRaises(ValueError): f.actor('outer_sources', value)
        save(self._testMethodName, reader_role='outer_sources', legacy_count_rejected=True)

    def test_outer_sources_reader_current_raw_source_change_denies(self):
        f = ReaderFixture(); f.payloads[OUTER] += b'\n'
        with self.assertRaises(ValueError): f.actor('outer_sources')
        f = ReaderFixture(); first = OSError('synthetic original source read failure')
        with self.assertRaises(OSError) as caught:
            f.capture('outer_sources', fail_source=(OUTER, first))
        self.assertIs(caught.exception, first)
        self.assertEqual(first.reader_capture_trace[-1], dict(stage='source', path=OUTER))
        save(self._testMethodName, reader_role='outer_sources', changed_current_raw_rejected=True,
            first_source_error_preserved=True, capture_failure_prefix=first.reader_capture_trace)

    def test_outer_sources_reader_rejects_bootstrap_role_before_dispatch(self):
        f = ReaderFixture()
        with mock.patch.object(adapter, 'validate_reader_metadata', side_effect=AssertionError('Wrong role dispatched')):
            with self.assertRaises(ValueError):
                outer._verify_current_reader_metadata(f.bundle('bootstrap_load'), reader_role='bootstrap_load',
                    payloads=f.payloads, bindings=f.bindings)
        save(self._testMethodName, reader_role='outer_sources', wrong_role_dispatches=0)

    def test_outer_run_reader_current_proof_retains_all_native_unknowns(self):
        f = ReaderFixture(); result = f.actor('outer_run')
        assert_staged(self, result, 'outer_run')
        self.assertEqual(set(result['missing_native_input_fields']), set(adapter.NATIVE_INPUT_FIELDS))
        self.assertEqual(len(result['remaining_fresh_checks']), 8)
        captured, trace = f.capture('outer_run'); assert_staged(self, captured, 'outer_run')
        self.assertEqual([row['path'] for row in trace if row['stage'] == 'source'], sorted(f.payloads))
        save(self._testMethodName, **f.facts('outer_run', result),
            actual_reader_source_callbacks=len(f.payloads), capture_trace=trace)

    def test_outer_run_reader_old_v12_fifty_raw_evidence_is_historical(self):
        f = ReaderFixture(); value = f.bundle('outer_run')
        prior = ROOT / 'logs/e224_native_admission_contract_cpu_r2_20261012'
        raw = (prior / 'controls_stderr_v1.txt').read_bytes()
        value['stderr_raw'] = raw
        value['stderr_binding'] = binding(prior.relative_to(ROOT).as_posix() + '/controls_stderr_v1.txt', raw)
        value['control_receipt']['log_binding'] = copy.deepcopy(value['stderr_binding'])
        with self.assertRaises(ValueError): f.actor('outer_run', value)
        save(self._testMethodName, reader_role='outer_run', old_fifty_raw_not_current=True)

    def test_outer_run_reader_failed_or_dropped_header_cannot_be_positive(self):
        for kind in ('failed', 'dropped', 'duplicated'):
            f = ReaderFixture(); lines = f.stderr.splitlines()
            if kind == 'failed': lines[0] = lines[0].replace(' ... ok', ' ... FAIL')
            elif kind == 'dropped': del lines[0]
            else: lines[1] = lines[0]
            f.stderr = '\n'.join(lines) + '\n'; f.refresh()
            with self.assertRaises(ValueError): f.actor('outer_run')
        save(self._testMethodName, reader_role='outer_run', failed_missing_duplicate_header_rejected=True)

    def test_outer_run_reader_raw_error_cause_is_not_converted_to_ready(self):
        f = ReaderFixture(); f.stdout['errors'] = 1; f.stdout['status'] = 'FAIL'
        f.receipt['errors'] = 1; f.receipt['status'] = 'FAIL'; f.refresh()
        with self.assertRaises(ValueError): f.actor('outer_run')
        save(self._testMethodName, reader_role='outer_run', error_proof_rejected=True)

    def test_current_catalog_is_actual_unique_ast_class_and_method_set(self):
        f = ReaderFixture(); node = function_node(f.payloads, SOURCE, 'NativeReaderAdapterChecks')
        names = [n.name for n in node.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')]
        self.assertEqual(len(names), 32); self.assertEqual(len(set(names)), 32)
        actual = {name + ' (' + MODULE + '.NativeReaderAdapterChecks)' for name in names}
        self.assertEqual(set(f.cases), actual)
        self.assertEqual(f.definition(), f.contract)
        f.contract['control_contract']['cases'][0] = f.contract['control_contract']['cases'][1]
        with self.assertRaises(ValueError): f.actor('bootstrap_load')
        save(self._testMethodName, catalog_methods=32, catalog_source_binding=f.bindings[SOURCE])

    def test_current_catalog_raw_source_hash_cannot_be_declared_unchanged(self):
        f = ReaderFixture(); f.payloads[SOURCE] += b'\n'
        with self.assertRaises(ValueError): f.actor('outer_sources')
        save(self._testMethodName, changed_catalog_raw_rejected=True)

    def test_current_nine_role_map_refuses_old_version_or_swapped_role(self):
        for kind in ('old_version', 'swapped_role'):
            f = ReaderFixture()
            if kind == 'old_version':
                f.contract['current_canonical_bindings']['bootstrap']['path'] = BOOT.replace('_v14.py', '_v12.py')
            else:
                f.contract['current_canonical_bindings']['worker'] = copy.deepcopy(f.contract['current_canonical_bindings']['parent'])
            with self.assertRaises(ValueError): f.actor('bootstrap_load')
        save(self._testMethodName, current_roles=9, version_and_role_identity_required=True)

    def test_current_inventory_is_derived_and_distinct_from_source_envelope(self):
        f = ReaderFixture(); self.assertEqual(f.contract['source_count'], len(f.contract['sources']))
        self.assertEqual(f.contract['source_count'], len(f.contract['static_import_inventory']['sorted_paths']))
        self.assertEqual(len(f.bindings), len(f.blueprint['frozen_probe_sources']))
        self.assertLessEqual(len(f.bindings), 128)
        self.assertIs(f.contract['static_import_inventory']['complete_live_call_graph'], False)
        f.contract['source_count'] += 1
        with self.assertRaises(ValueError): f.actor('outer_sources')
        save(self._testMethodName, inventory_count_derived=True, selected_input_count=len(f.bindings), full_live_graph=False)

    def test_current_source_caps_cannot_be_raised_for_historical_envelope(self):
        f = ReaderFixture(); self.assertEqual(f.contract['source_count_cap'], 128)
        self.assertEqual(f.contract['source_input_byte_cap'], 16 << 20)
        f.contract['source_count_cap'] = 129
        with self.assertRaises(ValueError): f.actor('outer_sources')
        f = ReaderFixture(); f.contract['source_input_byte_cap'] += 1
        with self.assertRaises(ValueError): f.actor('outer_sources')
        save(self._testMethodName, current_source_cap=128, historical_sources_not_current_input=True)

    def test_current_typed_zero_and_once_marker_reject_bool_and_retry(self):
        for kind in ('bool_zero', 'bool_attempt', 'retry'):
            f = ReaderFixture()
            if kind == 'bool_zero': f.stdout['native_jobs'] = False
            elif kind == 'bool_attempt': f.marker['attempt'] = True
            else: f.marker['attempt'] = 2
            f.refresh()
            with self.assertRaises(ValueError): f.actor('outer_run')
        save(self._testMethodName, typed_zero_and_one_attempt_required=True)

    def test_current_actor_namespace_cannot_be_replaced_by_cpu_artifact_namespace(self):
        f = ReaderFixture(); result = f.actor('bootstrap_load')
        self.assertNotEqual(f.contract['export_observation_policy']['namespace'], OUT.relative_to(ROOT).as_posix())
        value = f.bundle('bootstrap_load')
        value['operational_envelope']['namespace'] = OUT.relative_to(ROOT).as_posix()
        with self.assertRaises(ValueError): f.actor('bootstrap_load', value)
        save(self._testMethodName, cpu_and_native_namespace_distinct=True,
            native_namespace=f.contract['export_observation_policy']['namespace'])

    def test_current_metadata_proof_does_not_enter_private_capability_registry(self):
        f = ReaderFixture(); result = f.actor('worker_registration')
        forged = object.__new__(boot.NativeWorkerObservation)
        for value in (None, result, forged, types.SimpleNamespace(__name__='NativeWorkerObservation')):
            with self.assertRaises(RuntimeError): boot._record(value)
        token = object.__new__(admission.ModelInitCapability)
        for value in (None, result, token):
            with self.assertRaises(ValueError): admission._record(value)
        save(self._testMethodName, current_private_denials=7, live_registration_not_exercised=True)

    def test_missing_closed_shell_environment_is_unknown_not_native_ready(self):
        f = ReaderFixture(); result = f.actor('bootstrap_load')
        self.assertIn('closed_shell_environment', result['missing_native_input_fields'])
        assert_staged(self, result, 'bootstrap_load')
        declared = f.declaration_only('bootstrap_load', 'closed_shell_environment')
        assert_staged(self, declared, 'bootstrap_load')
        self.assertNotIn('closed_shell_environment', declared['missing_native_input_fields'])
        bad = native_declaration('closed_shell_environment'); bad['fresh'] = True
        with self.assertRaises(ValueError): f.malformed_declaration('bootstrap_load', 'closed_shell_environment', bad)
        save(self._testMethodName, missing_field='closed_shell_environment', readiness=False)

    def test_missing_debug_system_directory_is_unknown_not_native_ready(self):
        f = ReaderFixture(); result = f.actor('outer_sources')
        self.assertIn('debug_system_directory', result['missing_native_input_fields'])
        assert_staged(self, result, 'outer_sources')
        declared = f.declaration_only('outer_sources', 'debug_system_directory')
        assert_staged(self, declared, 'outer_sources')
        self.assertNotIn('debug_system_directory', declared['missing_native_input_fields'])
        with self.assertRaises(ValueError): f.malformed_declaration('outer_sources', 'debug_system_directory', True)
        save(self._testMethodName, missing_field='debug_system_directory', readiness=False)

    def test_missing_stdlib_shell_snapshot_is_unknown_not_fresh_raw_evidence(self):
        f = ReaderFixture(); result = f.actor('outer_sources')
        self.assertIn('stdlib_shell_source_snapshot', result['missing_native_input_fields'])
        assert_staged(self, result, 'outer_sources')
        declared = f.declaration_only('outer_sources', 'stdlib_shell_source_snapshot')
        assert_staged(self, declared, 'outer_sources')
        self.assertNotIn('stdlib_shell_source_snapshot', declared['missing_native_input_fields'])
        bad = native_declaration('stdlib_shell_source_snapshot'); bad['identity']['size'] = True
        with self.assertRaises(ValueError): f.malformed_declaration('outer_sources', 'stdlib_shell_source_snapshot', bad)
        save(self._testMethodName, missing_field='stdlib_shell_source_snapshot', freshness=False)

    def test_missing_gpu_target_snapshot_is_unknown_without_query_api(self):
        f = ReaderFixture(); result = f.actor('outer_run')
        self.assertIn('gpu_target_snapshot', result['missing_native_input_fields'])
        assert_staged(self, result, 'outer_run')
        declared = f.declaration_only('outer_run', 'gpu_target_snapshot')
        assert_staged(self, declared, 'outer_run')
        self.assertNotIn('gpu_target_snapshot', declared['missing_native_input_fields'])
        bad = native_declaration('gpu_target_snapshot'); bad['bytes'] = True
        with self.assertRaises(ValueError): f.malformed_declaration('outer_run', 'gpu_target_snapshot', bad)
        save(self._testMethodName, missing_field='gpu_target_snapshot', target_query_calls=0)

    def test_missing_target_gpu_is_unknown_without_device_selection(self):
        f = ReaderFixture(); result = f.actor('outer_run')
        self.assertIn('target_gpu', result['missing_native_input_fields'])
        assert_staged(self, result, 'outer_run')
        declared = f.declaration_only('outer_run', 'target_gpu')
        assert_staged(self, declared, 'outer_run')
        self.assertNotIn('target_gpu', declared['missing_native_input_fields'])
        bad = native_declaration('target_gpu'); bad['gpu_uuid'] = 'GPU-not-a-GUID'
        with self.assertRaises(ValueError): f.malformed_declaration('outer_run', 'target_gpu', bad)
        save(self._testMethodName, missing_field='target_gpu', device_selection_calls=0)

    def test_missing_material_and_runtime_declarations_never_prove_fresh_abi(self):
        f = ReaderFixture(); result = f.actor('worker_registration')
        self.assertIn('external_material_context', result['missing_native_input_fields'])
        self.assertEqual(len(result['remaining_fresh_checks']), 8)
        self.assertIs(result['native_configuration_fresh_verified'], False)
        declared = f.declaration_only('worker_registration', 'external_material_context')
        assert_staged(self, declared, 'worker_registration')
        self.assertNotIn('external_material_context', declared['missing_native_input_fields'])
        bad = native_declaration('external_material_context'); bad['declaration_only'] = False
        with self.assertRaises(ValueError): f.malformed_declaration('worker_registration', 'external_material_context', bad)
        all_declared = f.bundle('worker_registration')
        all_declared['operational_envelope'].update({name:native_declaration(name) for name in adapter.NATIVE_INPUT_FIELDS})
        present = f.actor('worker_registration', all_declared)
        assert_staged(self, present, 'worker_registration')
        self.assertEqual(present['missing_native_input_fields'], [])
        self.assertEqual(set(present['present_native_input_declarations']), set(adapter.NATIVE_INPUT_FIELDS))
        value = f.bundle('worker_registration')
        value['operational_envelope']['physical_inputs_observed'] = True
        with self.assertRaises(ValueError): f.actor('worker_registration', value)
        save(self._testMethodName, material_unknown=True, runtime_abi_observed=False, fresh_claim_rejected=True)

    def test_registration_repeats_current_source_custody_without_cached_pass(self):
        f = ReaderFixture(); first = f.actor('worker_registration')
        assert_staged(self, first, 'worker_registration')
        captured, trace = f.capture('worker_registration'); assert_staged(self, captured, 'worker_registration')
        again, second_trace = f.capture('worker_registration'); assert_staged(self, again, 'worker_registration')
        self.assertEqual([row['path'] for row in trace if row['stage'] == 'source'], sorted(f.payloads))
        self.assertEqual([row['path'] for row in second_trace if row['stage'] == 'source'], sorted(f.payloads))
        f.payloads[BOOT] += b'\n'
        with self.assertRaises(ValueError): f.actor('worker_registration')
        with self.assertRaises((RuntimeError, ValueError)): f.capture('worker_registration')
        for patch in (dict(retained_tests=24), dict(fresh_tests=True), dict(control_attempts=2),
                      dict(current_contract_sha256='0' * 64), dict(sources=[])):
            f = ReaderFixture()
            with self.assertRaises((RuntimeError, ValueError)):
                f.capture('worker_registration', control_patch=patch)
        save(self._testMethodName, registration_source_capture_passes=2,
            source_callbacks_per_pass=len([r for r in second_trace if r['stage'] == 'source']),
            changed_source_second_pass_rejected=True, actual_control_declarations_not_washed=True)

    def test_registration_repeats_raw_control_proof_without_cached_pass(self):
        f = ReaderFixture(); first = f.actor('worker_registration')
        assert_staged(self, first, 'worker_registration')
        captured, trace = f.capture('worker_registration'); assert_staged(self, captured, 'worker_registration')
        f.stderr = f.stderr.replace(' ... ok', ' ... ERROR', 1); f.refresh()
        with self.assertRaises(ValueError): f.actor('worker_registration')
        with self.assertRaises(ValueError): f.capture('worker_registration')
        f = ReaderFixture()
        with self.assertRaises((RuntimeError, ValueError)):
            f.capture('worker_registration', control_delete=('fresh_tests',))
        f = ReaderFixture(); missing = {name.split(' ', 1)[0]:dict(synthetic_only=True)
            for name in f.cases[1:]}
        with self.assertRaises((RuntimeError, ValueError)):
            f.capture('worker_registration', control_patch=dict(case_facts=missing))
        save(self._testMethodName, registration_metadata_attempts=2,
            changed_raw_second_pass_rejected=True, missing_actual_control_field_or_case_rejected=True,
            first_capture_trace=trace)

    def test_raw_bootstrap_installs_finder_before_shared_adapter_import(self):
        f = ReaderFixture(); node = function_node(f.payloads, BOOT, 'load')
        installer = [n for n in calls(node) if call_name(n) == 'install_sources']
        reader = [n for n in calls(node) if call_name(n) == '_read_current_reader_metadata']
        self.assertEqual(len(installer), 1); self.assertEqual(len(reader), 1)
        self.assertLess(installer[0].lineno, reader[0].lineno)
        wrapper = function_node(f.payloads, BOOT, '_verify_current_reader_metadata')
        self.assertTrue(any(isinstance(n, ast.ImportFrom) and any(a.name == 'development_sampling_native_reader_adapter_v2' for a in n.names)
            for n in ast.walk(wrapper)))
        captured, trace = f.capture('bootstrap_load'); assert_staged(self, captured, 'bootstrap_load')
        self.assertTrue(any(row['stage'] == 'import' and
            'development_sampling_native_reader_adapter_v2' in row['names'] for row in trace))
        save(self._testMethodName, raw_finder_before_shared_import=True, source_binding=f.bindings[BOOT],
            closed_import_selected_actual_reader=True, full_raw_bootstrap_not_executed=True,
            selected_reader_trace=trace)

    def test_all_real_reader_call_sites_precede_native_resource_calls(self):
        f = ReaderFixture(); anchors = []
        for path, name, role, resource in ((BOOT, 'load', 'bootstrap_load', None),
            (BOOT, 'register_current_worker', 'worker_registration', 'NativeQPC'),
            (OUTER, 'check_sources', 'outer_sources', None), (OUTER, 'run', 'outer_run', 'Popen')):
            node = function_node(f.payloads, path, name)
            readers = [n for n in calls(node) if call_name(n) == '_read_current_reader_metadata']
            self.assertEqual(len(readers), 1)
            self.assertTrue(any(k.arg == 'reader_role' and isinstance(k.value, ast.Constant) and k.value.value == role for k in readers[0].keywords))
            if resource is not None:
                resources = [n for n in calls(node) if call_name(n) == resource]
                self.assertTrue(resources); self.assertLess(readers[0].lineno, min(n.lineno for n in resources))
            anchors.append(dict(path=path, caller=name, reader_role=role))
        save(self._testMethodName, source_bound_sites=anchors, only_static_resource_order=True)

    def test_disabled_and_default_entries_do_not_touch_resources_or_io(self):
        f = ReaderFixture()
        selected_bootstraps = []
        for path in ('assets/development_sampling_native_model_init_parent_v14.py',
                     'assets/development_sampling_native_model_init_worker_v14.py'):
            node = function_node(f.payloads, path, 'bootstrap')
            self.assertIsInstance(node.body[0], ast.Raise)
            namespace = dict(__name__='e225_bound_disabled_direct_actor', __builtins__=builtins)
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
            selected_bootstraps.append(namespace['bootstrap'])
        forbidden = mock.Mock(side_effect=AssertionError('Disabled entry touched IO'))
        with ExitStack() as stack:
            for name in ('open',): stack.enter_context(mock.patch.object(builtins, name, forbidden))
            for name in ('stat', 'lstat'): stack.enter_context(mock.patch.object(os, name, forbidden))
            stack.enter_context(mock.patch.object(Path, 'read_bytes', forbidden))
            stack.enter_context(mock.patch.object(Path, 'mkdir', forbidden))
            stack.enter_context(mock.patch.object(outer.subprocess, 'Popen', forbidden))
            with self.assertRaises(RuntimeError): boot.load()
            with self.assertRaises(RuntimeError): boot.register_current_worker()
            with self.assertRaises(ValueError): outer.run()
            for selected in selected_bootstraps:
                with self.assertRaises(RuntimeError): selected()
            for name in ('prepare', 'controls', 'reconcile', 'archive'):
                stack.enter_context(mock.patch.object(cpu_driver, name, forbidden))
            for args, expected in (([], 0), (['--describe'], 0), (['--unknown'], 2)):
                with mock.patch.object(sys, 'argv', ['cpu_reader_driver'] + args), redirect_stdout(io.StringIO()):
                    self.assertEqual(cpu_driver.main(), expected)
        self.assertEqual(forbidden.call_count, 0)
        save(self._testMethodName, disabled_entries_io_calls=0,
            selected_actual_direct_actor_bootstraps_denied=2, cpu_default_and_invalid_stages=0)

    def test_current_migration_caps_and_unknown_closure_never_issue_native_authority(self):
        f = ReaderFixture(); result = f.actor('outer_run'); assert_staged(self, result, 'outer_run')
        self.assertEqual(len(f.contract['current_canonical_bindings']), 9)
        self.assertEqual(f.contract['caps']['wall_seconds'], 900)
        self.assertEqual(f.contract['model_init']['expires_from_original_owner_start_seconds'], 240)
        self.assertEqual(f.contract['outer_watchdog']['wall_seconds'], 270)
        self.assertEqual(f.contract['outer_watchdog']['cleanup_seconds'], 2)
        self.assertIs(result['native_protocol_producer_ready'], False)
        self.assertIs(result['current_adapter_controls_cover_complete_native_50'], False)
        self.assertIs(f.contract['static_import_inventory']['complete_live_call_graph'], False)
        save(self._testMethodName, native_fifty_not_completed=True, original_caps_preserved=True,
            current_reader_proof_metadata_only=True)
