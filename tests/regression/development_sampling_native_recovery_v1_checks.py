"""Fresh CPU recovery controls for current source-bound actor helpers.

Only scripted leaves and metadata are exercised. The old E222 fifty-case raw
witness is read, never rerun or counted as current candidate controls. No live
registry is issued, model is constructed, native API is called, or resource
release is certified by these fixtures.
"""
import ast
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_native_model_init_bootstrap_v12 as boot
from assets import development_sampling_native_model_init_worker_v12 as worker
from assets import development_sampling_native_model_init_parent_v12 as parent
from assets import probe_development_sampling_native_model_init_v12 as outer
from assets import development_sampling_native_prelaunch_witness_v1 as witness
from assets import development_sampling_native_admission_plan_v1 as preparation
from assets import development_sampling_guard_timing_v1 as timing
from assets import development_sampling_qpc_contract_v1 as qpc
from tests.regression.development_sampling_full_guard_wiring_v2_checks import Timer

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e223_native_recovery_cpu_20261012'
PRIOR = ROOT / 'logs/e222_native_admission_plan_20261012'
CASE_FACTS = {}
WORKER_ORDER = ['backend_close', 'backend_receipt', 'monitor_receipt', 'retire',
    'query_phase_before', 'query_close', 'query_phase_after']


def save(case, **facts):
    CASE_FACTS[case] = json.loads(json.dumps(dict(synthetic_only=True, recovery_control_only=True,
        actual_authority=False, can_launch=False, native_calls=0, model_calls=0, gpu_calls=0,
        physical_release_certified=False, **facts), allow_nan=False))


def raw_binding(name, raw):
    return dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def candidate_witness():
    old = json.loads((PRIOR / 'protocol_v1.json').read_bytes())
    c = json.loads((PRIOR / 'control_receipt_v1.json').read_bytes())
    plan = json.loads((PRIOR / 'integration_plan_v1.json').read_bytes())['preparation_contract']
    current = json.loads((OUT / 'protocol_v1.json').read_bytes())
    rows = {row['binding']['path']:row['binding'] for row in current['frozen_probe_sources']}
    def previous(name):
        raw = (PRIOR / name).read_bytes()
        return raw, raw_binding(PRIOR.relative_to(ROOT).as_posix() + '/' + name, raw)
    protocol_raw, protocol_binding = previous('protocol_v1.json')
    marker, marker_binding = previous('controls_consumed_v1.json')
    log, log_binding = previous('controls_stderr_v1.txt')
    stdout, stdout_binding = previous('controls_stdout_v1.txt')
    peer, peer_binding = previous('source_peer_review_v1.json')
    receipt = dict(schema=preparation.RECEIPT_SCHEMA, status=c['status'], tests=c['tests'],
        fresh_tests=50, retained_tests=0, failures=c['failures'], errors=c['errors'],
        skipped=c['skipped'], control_attempts=1, protocol_binding=c['protocol_binding'],
        sources=old['frozen_probe_sources'], log_binding=c['raw_log_binding'],
        stdout_binding=c['raw_stdout_binding'], marker_binding=c['control_marker_binding'],
        source_review_binding=c['source_review_binding'], observations=copy.deepcopy(preparation.OBSERVATIONS))
    return dict(witness_kind=witness.WITNESS_KIND,
        current_candidate_bindings={role:copy.deepcopy(rows[path]) for role,path in witness.CURRENT_CANONICAL_PATHS.items()},
        legacy_retained_controls_counted_as_fresh=0, native_protocol_issued=False,
        preparation_plan=plan, preparation_receipt=receipt, preparation_marker=marker,
        preparation_raw_log=log, preparation_raw_stdout=stdout, protocol_binding=protocol_binding,
        log_binding=log_binding, stdout_binding=stdout_binding, marker_binding=marker_binding,
        source_review=peer, source_review_binding=peer_binding)


def guard_receipt(stage='worker_check_total'):
    collector = timing.GuardTiming(Timer())
    collector.observe(stage, None, lambda: {'scripted': True})
    return collector.receipt()


class HostileQueryError(RuntimeError):
    def __str__(self):
        raise OSError('scripted error text failure')
    def __getattribute__(self, name):
        if name == 'native_query_close_receipt':
            raise OSError('scripted partial attribute failure')
        return super().__getattribute__(name)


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


class NativeRecoveryChecks(unittest.TestCase):
    def test_worker_ledger_callback_failure_keeps_original_error_and_all_cleanup(self):
        primary = RuntimeError('original scripted execution failure'); secondary = OSError('ledger callback failure')
        def fail(stage,error): raise secondary
        fixture = WorkerFixture(ledger=parent.ParentFailureLedger(fail)); fixture.record(primary)
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], primary)
        self.assertTrue(all(result['attempts'][name] == 1 for name in WORKER_ORDER))
        self.assertTrue(fixture.failure_receipt()['has_operation_failure'])
        save(self._testMethodName, original_error_identity=True, cleanup_order=fixture.trace, attempts=result['attempts'])

    def test_worker_hostile_error_text_or_partial_attribute_still_drains_cleanup(self):
        primary = HostileQueryError(); fixture = WorkerFixture(dict(query_close=primary))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], primary)
        self.assertEqual(result['attempts']['query_close'], 1)
        self.assertIsNone(result['query_close']); self.assertFalse(result['returned']['query_close'])
        self.assertIn('unavailable', fixture.state['first_operation_failure']['message'])
        self.assertGreaterEqual(len(fixture.state['operation_failure_facts']), 2)
        save(self._testMethodName, original_error_identity=True, partial_capture_unknown=True,
            cleanup_order=fixture.trace, query_close_attempts=1)

    def test_worker_backend_close_failure_spent_once_then_retire_and_query_close(self):
        primary = OSError('backend close failure'); fixture = WorkerFixture(dict(backend_close=primary))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], primary); self.assertTrue(result['close_attempted'])
        self.assertFalse(result['returned']['backend_close']); self.assertTrue(result['returned']['retire'])
        self.assertTrue(result['returned']['query_close'])
        save(self._testMethodName, close_spent_once=True, cleanup_order=fixture.trace, attempts=result['attempts'])

    def test_worker_backend_and_monitor_receipt_failures_do_not_gate_retirement_or_query(self):
        first = OSError('backend receipt failed'); fixture = WorkerFixture(dict(backend_receipt=first,
            monitor_receipt=RuntimeError('monitor receipt failed')))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], first)
        self.assertIs(result['cleanup'], fixture.values['backend_close'])
        self.assertIs(result['query_close'], fixture.values['query_close'])
        self.assertFalse(result['returned']['backend_receipt']); self.assertFalse(result['returned']['monitor_receipt'])
        save(self._testMethodName, first_receipt_error_preserved=True, cleanup_order=fixture.trace,
            returned_cleanup_before_receipt_failure=True)

    def test_worker_retirement_failure_spent_once_then_original_query_cleanup(self):
        primary = RuntimeError('retirement failed'); fixture = WorkerFixture(dict(retire=primary))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], primary); self.assertTrue(result['retirement_attempted'])
        self.assertFalse(result['retired']); self.assertEqual(result['attempts']['retire'], 1)
        self.assertTrue(result['returned']['query_close'])
        save(self._testMethodName, retirement_spent_once=True, retirement_returned=False, query_close_attempts=1)

    def test_worker_query_phase_before_and_after_failures_do_not_skip_close(self):
        first = OSError('before phase failed'); fixture = WorkerFixture(dict(query_phase_before=first,
            query_phase_after=RuntimeError('after phase failed')))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertIs(fixture.state['first_error'], first); self.assertTrue(result['returned']['query_close'])
        self.assertFalse(result['returned']['query_phase_before']); self.assertFalse(result['returned']['query_phase_after'])
        save(self._testMethodName, phase_failures_do_not_skip_close=True, cleanup_order=fixture.trace)

    def test_worker_query_close_failure_keeps_returned_partial_and_attempts_after_phase(self):
        primary = OSError('query close returned partial failure'); partial = dict(scripted=True, close_attempted=True, closed=False)
        primary.native_query_close_receipt = partial
        fixture = WorkerFixture(dict(query_close=primary)); result = fixture.cleanup()
        self.assertEqual(fixture.trace, WORKER_ORDER); self.assertIs(fixture.state['first_error'], primary)
        self.assertIs(result['query_close'], partial); self.assertTrue(result['returned']['query_phase_after'])
        save(self._testMethodName, original_error_identity=True, partial_retained=True,
            query_close_returned=False, after_phase_attempts=1)

    def test_worker_native_receipt_failure_is_diagnostic_not_query_ownership_gate(self):
        fixture = WorkerFixture(dict(native_receipt=RuntimeError('unreadable native receipt')))
        result = fixture.cleanup(); self.assertEqual(fixture.trace, WORKER_ORDER)
        self.assertNotIn('native_receipt', fixture.trace); self.assertTrue(result['returned']['query_close'])
        tree = ast.parse((ROOT / 'assets/development_sampling_native_model_init_worker_v12.py').read_bytes())
        cleanup = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_cleanup_worker_owned_resources')
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'current_worker_receipt' for node in ast.walk(cleanup)))
        save(self._testMethodName, diagnostic_receipt_calls_before_query=0, cleanup_order=fixture.trace,
            receipt_is_not_ownership_predicate=True)

    def test_worker_registration_failed_before_ownership_original_private_gate_blocks_native_close(self):
        primary = RuntimeError('registration failed before local ownership'); fixture = WorkerFixture()
        fixture.record(primary); fixture.backend = fixture.monitor = fixture.capability = None
        fixture.boot = boot
        with mock.patch.object(boot, '_ENTRY', None):
            result = fixture.cleanup()
        self.assertIs(fixture.state['first_error'], primary)
        self.assertEqual(result['attempts']['query_close'], 1); self.assertFalse(result['returned']['query_close'])
        self.assertIsNone(result['query_close']); self.assertEqual(result['attempts']['backend_close'], 0)
        save(self._testMethodName, original_private_registry_refused=True,
            query_wrapper_attempts=1, native_close_calls=0, physical_query_release_known=False)

    def test_worker_registration_failed_after_ownership_unreturned_entry_still_closes_original_query(self):
        primary = RuntimeError('registered ownership retained but entry did not return'); fixture = WorkerFixture(
            dict(native_receipt=OSError('receipt cannot reconstruct ownership')))
        fixture.record(primary); fixture.backend = fixture.monitor = fixture.capability = None
        result = fixture.cleanup()
        self.assertEqual(fixture.trace, WORKER_ORDER[-3:]); self.assertTrue(result['returned']['query_close'])
        self.assertIs(fixture.state['first_error'], primary)
        save(self._testMethodName, scripted_preexisting_query_ownership=True, local_entry_returned=False,
            original_error_identity=True, query_close_attempts=1, diagnostic_receipt_calls=0)

    def test_worker_body_close_or_retire_already_attempted_no_finally_retry(self):
        fixture = WorkerFixture(); cleanup = dict(scripted=True, returned_before_veto=True)
        result = fixture.cleanup(close_attempted=True, retirement_attempted=True, cleanup=cleanup,
            cap_receipt=dict(scripted=True), retired=False)
        self.assertEqual(fixture.trace, [name for name in WORKER_ORDER if name not in ('backend_close', 'retire')])
        self.assertIs(result['cleanup'], cleanup)
        self.assertEqual(result['attempts']['backend_close'], 0); self.assertEqual(result['attempts']['retire'], 0)
        self.assertFalse(result['retired'])
        save(self._testMethodName, body_attempted_close_not_repeated=True, retirement_not_repeated=True,
            returned_cleanup_retained=True, cleanup_order=fixture.trace)

    def test_worker_ledger_receipt_or_terminal_publication_failure_keeps_failure_and_cleanup_facts(self):
        reports = []
        for mode in ('raise', 'none', 'missing', 'bool', 'inconsistent_first', 'empty_failure_facts'):
            fixture = WorkerFixture(); primary = OSError('execution first'); fixture.record(primary)
            result = fixture.cleanup()
            if mode == 'raise': side_effect = RuntimeError('ledger receipt failed'); returned = None
            else:
                side_effect = None
                returned = None if mode == 'none' else dict(ledger_secondary_failure_facts=[])
                if mode in ('bool', 'inconsistent_first', 'empty_failure_facts'):
                    returned = fixture.ledger.receipt()
                    if mode == 'bool': returned['has_operation_failure'] = 1
                    elif mode == 'inconsistent_first':
                        returned.update(has_operation_failure=False, first_operation_failure=None, operation_failure_facts=[])
                    else: returned['operation_failure_facts'] = []
            with mock.patch.object(fixture.ledger, 'receipt', side_effect=side_effect, return_value=returned):
                value = worker._refresh_worker_failure_fields({}, fixture.state, fixture.ledger, result, parent_api=parent)
            self.assertIs(fixture.state['first_error'], primary)
            self.assertFalse(value['worker_failure_ledger']['recording_complete'])
            self.assertIsNone(value['worker_failure_ledger']['original_ledger_receipt'])
            self.assertEqual(value['worker_cleanup']['cleanup'], fixture.values['backend_close'])
            fixture.record(OSError('later terminal publication failed'))
            self.assertIs(fixture.state['first_error'], primary); self.assertEqual(fixture.trace, WORKER_ORDER)
            reports.append(dict(mode=mode, first_error_preserved=True, cleanup_retained=True, recording_complete=False))
        save(self._testMethodName, failed_receipt_modes=reports, publication_is_scripted_failure_only=True)

    def test_parent_guard_timing_missing_none_and_wrong_type_denied(self):
        for value in (None, {}, [], True):
            with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(value)
        valid = guard_receipt(); valid.pop('stage_stats')
        with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(valid)
        save(self._testMethodName, incomplete_or_wrong_type_timing_rejected=5)

    def test_parent_guard_timing_unhealthy_or_diagnostic_failure_denied(self):
        for field, value in (('diagnostic_healthy', False), ('first_diagnostic_failure', {'type':'Error'}),
                ('diagnostic_failure_count', 1), ('diagnostic_recording_failure_count', 1)):
            receipt = guard_receipt(); receipt[field] = value
            with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(receipt)
        save(self._testMethodName, unhealthy_diagnostic_metadata_rejected=4)

    def test_parent_guard_timing_closed_schema_stage_ids_and_bool_counts_denied(self):
        for field, value in (('schema', 'foreign'), ('stage_ids', []), ('extra', False), ('observation_attempts', True)):
            receipt = guard_receipt(); receipt[field] = value
            with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(receipt)
        receipt = guard_receipt(); receipt['stage_stats']['worker_check_total']['unknown'] = False
        with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(receipt)
        save(self._testMethodName, schema_stage_and_nonboolean_counter_contracts=True)

    def test_parent_guard_timing_unknown_incomplete_or_zero_required_stage_denied(self):
        for change in (lambda r:r['stage_stats']['worker_check_total'].update(unknown=1),
                lambda r:r['raw_timing'][0].update(elapsed_ns=None, elapsed_ns_known=False, complete=False),
                lambda r:r['stage_stats']['worker_check_total'].update(completed=0)):
            receipt = guard_receipt(); change(receipt)
            with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(receipt)
        with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(guard_receipt(), required_stage='parent_check_total')
        save(self._testMethodName, unknown_interval_and_unobserved_caller_stage_rejected=True)

    def test_parent_guard_timing_valid_scripted_metadata_and_required_scope_kept(self):
        reports = []
        for stage in ('worker_check_total', 'parent_check_total'):
            result = parent._validate_guard_timing_receipt(guard_receipt(stage), required_stage=stage)
            self.assertEqual(result['status'], 'KNOWN_GUARD_TIMING_METADATA_ONLY')
            self.assertEqual(result['required_stage'], stage); self.assertIs(result['actual_authority'], False)
            reports.append(dict(stage=stage, metadata_consistent=True))
        tree = ast.parse((ROOT / 'assets/development_sampling_native_model_init_parent_v12.py').read_bytes())
        for name in ('_validate_worker_model_init_completion', 'validate_model_init_completion'):
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == '_validate_guard_timing_receipt' for n in ast.walk(node)))
        save(self._testMethodName, validated_scripted_scopes=reports, actual_terminal_callers_include_gate=True,
            actual_native_model_completion_observed=False)

    def test_parent_guard_timing_rolling_window_unique_ids_and_inclusive_nonadditivity(self):
        collector = timing.GuardTiming(Timer([0, 3, 8, 10]))
        collector.observe('worker_check_total', None,
            lambda:collector.observe('worker_identity', 'worker_check_total', lambda:None))
        receipt = collector.receipt(); parent._validate_guard_timing_receipt(receipt)
        self.assertEqual([r['span_id'] for r in receipt['raw_timing']], [2, 1])
        self.assertFalse(receipt['parent_child_sums_are_additive'])
        duplicate = copy.deepcopy(receipt); duplicate['raw_timing'][0]['span_id'] = 1
        with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(duplicate)
        for amount in (0, 11):
            altered = copy.deepcopy(receipt)
            altered['stage_stats']['worker_check_total']['complete_elapsed_sum_ns'] = amount
            with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(altered)
        collector = timing.GuardTiming(Timer())
        for index in range(129): collector.observe('worker_check_total', None, lambda:None)
        receipt = collector.receipt(); parent._validate_guard_timing_receipt(receipt)
        self.assertEqual((receipt['raw_rows_retained'], receipt['raw_rows_dropped']), (64, 65))
        below_retained = copy.deepcopy(receipt)
        below_retained['stage_stats']['worker_check_total']['complete_elapsed_sum_ns'] = 639
        with self.assertRaises(ValueError): parent._validate_guard_timing_receipt(below_retained)
        save(self._testMethodName, retained_rows=64, dropped_rows=65, completion_order_not_sorted_by_ID=True,
            inclusive_intervals_not_added=True, same_stage_retained_sum_checked=True, scripted_interval_only=True)

    def test_outer_clock_constructor_failure_has_fail_receipt_cleanup_once_no_resources(self):
        primary = OSError('initial clock constructor failed'); fixture = OuterFixture(factory_error=primary)
        state = fixture.run(); self.assertIs(state['first_error'], primary)
        self.assertEqual((state['clock_attempts'],state['sample_attempts'],state['execution_attempts'],state['cleanup_attempts']), (1,0,0,1))
        self.assertIsNone(state['clock']); self.assertIsNone(state['first']); self.assertIs(state['cleanup_facts'], fixture.cleanup_facts)
        self.assertIsNone(fixture.terminal(state)); self.assertEqual(state['terminal_attempts'], 0)
        receipt = outer._outer_resource_scope_receipt(state, parent_api=parent)
        self.assertEqual((receipt['job_created_count'], receipt['original_popen_created_count']), (0,0))
        save(self._testMethodName, original_error_identity=True, constructor_attempts=1, sample_attempts=0,
            execution_attempts=0, cleanup_attempts=1, terminal_attempts=0)

    def test_outer_first_sample_failure_keeps_exact_cause_and_no_terminal_resample(self):
        primary = RuntimeError('first QPC sample failed'); fixture = OuterFixture(samples=[primary])
        state = fixture.run(); self.assertIs(state['first_error'], primary)
        self.assertEqual((state['sample_attempts'],state['execution_attempts'],state['cleanup_attempts']), (1,0,1))
        self.assertFalse(state['first_returned']); self.assertFalse(state['first_validated'])
        fixture.terminal(state); self.assertEqual(state['terminal_attempts'],0)
        self.assertEqual(fixture.trace.count('sample'),1)
        save(self._testMethodName, original_error_identity=True, no_terminal_resample=True, cleanup_attempts=1)

    def test_outer_initial_sample_malformed_domain_or_frequency_no_budget_or_resource_upgrade(self):
        reports = []
        for value in (None, dict(sample(), frequency_hz=True), dict(sample(), backend='foreign')):
            fixture = OuterFixture(samples=[value]); state = fixture.run()
            self.assertTrue(state['first_returned']); self.assertFalse(state['first_validated'])
            self.assertIs(state['first'], value); self.assertEqual(state['execution_attempts'],0)
            self.assertEqual(state['cleanup_attempts'],1); fixture.terminal(state)
            self.assertEqual(state['terminal_attempts'],0)
            reports.append(dict(returned_first_preserved=True, execution_attempts=0, cleanup_attempts=1))
        save(self._testMethodName, invalid_first_samples=reports, diagnostic_sample_not_authority=True)

    def test_outer_created_job_returned_before_gate_veto_still_cleanup_once(self):
        primary = OSError('post-job original gate refused')
        def execute(state):
            state['job_attempts'] += 1; state['job_returned'] = True
            raise primary
        fixture = OuterFixture(execute=execute); state = fixture.run()
        self.assertIs(state['first_error'], primary); self.assertEqual(state['cleanup_attempts'],1)
        self.assertIs(state['cleanup_facts'], fixture.cleanup_facts)
        receipt = outer._outer_resource_scope_receipt(state, parent_api=parent)
        self.assertEqual(receipt['job_created_count'],1); self.assertEqual(receipt['original_popen_created_count'],0)
        self.assertFalse(receipt['physical_release_certified'])
        save(self._testMethodName, scripted_returned_job_fact_retained=True, returned_cleanup_retained=True,
            cleanup_attempts=1, real_job_created=False)

    def test_outer_unreturned_resource_constructor_failure_stays_unknown_no_recreate(self):
        primary = RuntimeError('resource constructor did not return')
        def execute(state): state['job_attempts'] += 1; raise primary
        fixture = OuterFixture(execute=execute); state = fixture.run()
        self.assertIs(state['first_error'], primary); self.assertFalse(state['execution_returned'])
        receipt = outer._outer_resource_scope_receipt(state, parent_api=parent)
        self.assertIsNone(receipt['job_created_count']); self.assertEqual(receipt['job_attempts'],1)
        self.assertEqual(state['execution_attempts'],1); self.assertEqual(state['cleanup_attempts'],1)
        save(self._testMethodName, resource_creation_unknown=True, original_error_identity=True,
            constructor_retries=0, execution_attempts=1, cleanup_attempts=1)

    def test_outer_terminal_receipt_or_ledger_failure_preserves_first_cause_returned_cleanup(self):
        primary = OSError('body failure first'); secondary = RuntimeError('terminal clock later')
        def execute(state): raise primary
        fixture = OuterFixture(execute=execute, samples=[sample(), secondary],
            remember_error=OSError('ledger callback failure'))
        state = fixture.run(); fixture.terminal(state)
        self.assertIs(state['first_error'], primary); self.assertIs(state['cleanup_facts'],fixture.cleanup_facts)
        self.assertEqual((state['cleanup_attempts'],state['terminal_attempts']), (1,1))
        self.assertGreaterEqual(len(state['recording_secondary_failure_facts']),2)
        receipt = outer._outer_resource_scope_receipt(state,parent_api=parent)
        self.assertEqual(receipt['cleanup_facts'],fixture.cleanup_facts); self.assertFalse(receipt['terminal_validated'])
        reports = []
        for terminal, floor in ((sample(99), None), (dict(sample(101), host_id='b'*64), None),
                (sample(101), True), (sample(101), 99), (sample(101), 102)):
            scripted = OuterFixture(samples=[sample(), terminal]); value = scripted.run()
            self.assertIs(scripted.terminal(value, floor=floor), terminal)
            self.assertFalse(value['terminal_validated']); self.assertIs(value['cleanup_facts'], scripted.cleanup_facts)
            self.assertEqual((value['cleanup_attempts'], value['terminal_attempts']), (1, 1))
            self.assertEqual(scripted.trace.count('sample'), 2)
            reports.append(dict(returned_terminal_preserved=True, terminal_validated=False, cleanup_attempts=1))
        save(self._testMethodName, original_body_error_preserved=True, cleanup_returned_before_terminal_failure=True,
            cleanup_attempts=1, terminal_attempts=1, ledger_is_secondary=True, terminal_vetoes=reports,
            tested_scope='RESOURCE_SCOPE_AND_TERMINAL_CALLBACKS_ONLY', full_run_late_publication_evaluated=False)

    def test_prelaunch_old_witness_raw_rejection_precedes_every_resource_callback(self):
        bundle = candidate_witness(); bundle['preparation_raw_stdout'] += b' '
        calls = []
        with self.assertRaises(ValueError):
            result = witness.verify_prelaunch_witness(bundle)
            outer._require_candidate_prelaunch_authority(result,prelaunch_module=witness)
            outer._outer_resource_scope(lambda:calls.append('clock'),lambda state:calls.append('execute'),
                lambda state:calls.append('cleanup'),lambda stage,error:None,validate_first=qpc.validate_sample)
        self.assertEqual(calls, [])
        save(self._testMethodName, original_raw_binding_rejection=True, resource_callbacks=0,
            old_suite_rerun=False)

    def test_prelaunch_valid_old_fifty_witness_still_cannot_issue_candidate_native_authority(self):
        result = witness.verify_prelaunch_witness(candidate_witness())
        self.assertTrue(result['old_witness_checked']); self.assertIs(result['can_launch'],False)
        self.assertIs(result['current_candidate_fresh_tests'],None)
        self.assertFalse(result['current_candidate_controls_verified']); self.assertFalse(result['candidate_raw_execution_verified'])
        with self.assertRaises(witness.NativePrelaunchWitnessError):
            outer._require_candidate_prelaunch_authority(result,prelaunch_module=witness)
        save(self._testMethodName, preserved_old_preparation_checked=True, old_witness_cases=50,
            current_candidate_proof_known=False, native_authority_refused=True)

    def test_prelaunch_candidate_bindings_or_retained_count_cannot_substitute_fresh_candidate_proof(self):
        for field, value in (('legacy_retained_controls_counted_as_fresh',42),
                ('legacy_retained_controls_counted_as_fresh',False),('native_protocol_issued',True)):
            bundle = candidate_witness(); bundle[field] = value
            with self.assertRaises(ValueError): witness.verify_prelaunch_witness(bundle)
        bundle = candidate_witness(); bundle['current_candidate_bindings']['bootstrap']['path'] = boot.SOURCE.replace('_v12.py','_v11.py')
        with self.assertRaises(ValueError): witness.verify_prelaunch_witness(bundle)
        save(self._testMethodName, old_retained_counts_not_current=True, wrong_candidate_version_rejected=True)

    def test_prelaunch_real_source_call_order_and_disabled_entry_no_automatic_resource_calls(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(boot,'read_raw',side_effect=AssertionError('No bootstrap read')))
            stack.enter_context(mock.patch.object(outer,'load',side_effect=AssertionError('No outer read')))
            stack.enter_context(mock.patch.object(outer,'_outer_resource_scope',side_effect=AssertionError('No resource scope')))
            for function, error_type in ((boot.load,RuntimeError),(parent.run,RuntimeError),
                    (worker.run,RuntimeError),(outer.run,ValueError)):
                with self.assertRaises(error_type): function()
        tree = ast.parse((ROOT / 'assets/probe_development_sampling_native_model_init_v12.py').read_bytes())
        run = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        calls = [n for n in ast.walk(run) if isinstance(n,ast.Call)]
        authority = [n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_require_candidate_prelaunch_authority']
        resource = [n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_outer_resource_scope']
        self.assertEqual(len(authority),1); self.assertEqual(len(resource),1); self.assertLess(authority[0],resource[0])
        boot_tree = ast.parse((ROOT / 'assets/development_sampling_native_model_init_bootstrap_v12.py').read_bytes())
        load = next(n for n in boot_tree.body if isinstance(n,ast.FunctionDef) and n.name=='load')
        load_calls = [n for n in ast.walk(load) if isinstance(n,ast.Call)]
        finder = [n.lineno for n in load_calls if isinstance(n.func,ast.Name) and n.func.id=='install_sources']
        prelaunch = [n.lineno for n in load_calls if isinstance(n.func,ast.Name) and n.func.id=='_require_prelaunch_preparation']
        self.assertEqual(len(finder),1); self.assertEqual(len(prelaunch),1); self.assertLess(finder[0],prelaunch[0])
        save(self._testMethodName, native_entries_disabled_before_io=True, source_authority_gate_precedes_resource_scope=True,
            source_finder_installed_before_shared_witness_import=True, new_native_protocol_issued=False)
