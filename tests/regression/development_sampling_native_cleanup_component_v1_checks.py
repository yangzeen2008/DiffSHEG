"""Eight new CPU controls for bound cleanup and diagnostic intervals.

Source bytes are read for custody and AST assertions only. All native/QPC/Job
leaves are synthetic; these controls create no OS handles, threads, processes,
models, GPU work, or checkpoint reads, and invoke no historical test suite.
"""
import ast
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_diagnostic_spans_v1 as spans_module
from assets import development_sampling_native_cleanup_component_v1 as component
from assets import development_sampling_qpc_contract_v1 as raw_qpc
from assets import development_sampling_owned_clock_v1 as raw_clock
from assets import probe_development_sampling_native_cleanup_component_v1 as driver

ROOT = Path(__file__).absolute().parents[2]
PARENT = 'assets/development_sampling_native_model_init_parent_v10.py'
PARENT_BYTES = 39029
PARENT_SHA256 = '662b3b78924df99c37a9c620b495ee2dcb0954dcff70227df4aefc7ff32e0abd'


def parent_raw():
    value = (ROOT/PARENT).read_bytes()
    if len(value) != PARENT_BYTES or hashlib.sha256(value).hexdigest() != PARENT_SHA256:
        raise AssertionError('Exact immutable parent source fixture')
    return value


def source_tree(module):
    return ast.parse(Path(module.__file__).read_bytes(), filename=module.__file__)


def function_node(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


class ScriptTimer:
    def __init__(self, values=None):
        self.values = iter(values) if values is not None else None
        self.calls = 0

    def __call__(self):
        self.calls += 1
        value = next(self.values) if self.values is not None else self.calls*10
        if isinstance(value, BaseException):
            raise value
        return value


class FakeTime:
    def __init__(self, trace, values=None):
        self.trace = trace
        self.values = iter(values) if values is not None else None

    def monotonic(self):
        self.trace.append('time.monotonic')
        value = next(self.values) if self.values is not None else 1.0
        if isinstance(value, BaseException):
            raise value
        return value

    def sleep(self, seconds):
        self.trace.append(('time.sleep', seconds))


class FakeNative:
    def __init__(self, *, failures=None, samples=None, members=None, close_facts=None, time_values=None):
        self.trace = []
        self.failures = dict(failures or {})
        self.samples = iter(samples) if samples is not None else None
        self.member_values = iter(members) if members is not None else None
        self.sample_count = 0
        self.descriptors = []
        self.close_facts = close_facts
        self.api = (object(), object(), types.SimpleNamespace(GetCurrentProcess=lambda:self.leaf('native.current_process', 77)))
        self.job = types.SimpleNamespace(handle=55, name='SYNTHETIC_EMPTY_JOB',
            hard_stop=lambda:self.leaf('job.hard_stop', None), close=self.close_job)
        self.clock = types.SimpleNamespace(sample=self.sample, last_receipt={})
        holder = types.SimpleNamespace(NativeQPC=lambda:self.clock, make_descriptor=raw_clock.make_descriptor)
        self.qpc = types.SimpleNamespace(clock_module=lambda:self.leaf('qpc.clock_module', holder),
            validate_sample=raw_qpc.validate_sample, validate_descriptor=raw_qpc.validate_descriptor,
            require_domain=raw_qpc.require_domain)
        self.time = FakeTime(self.trace, time_values)

    def leaf(self, stage, value):
        self.trace.append(stage)
        error = self.failures.get(stage)
        if type(error) is list:
            error = error.pop(0) if error else None
        if error is not None:
            raise error
        return value

    def sample(self):
        self.sample_count += 1
        value = next(self.samples) if self.samples is not None else dict(backend=raw_qpc.BACKEND,
            host_id='a'*64, boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10,
            tick=100+self.sample_count)
        if isinstance(value, BaseException):
            self.trace.append('clock.sample')
            raise value
        return self.leaf('clock.sample', value)

    def _windows(self):
        return self.leaf('native.windows', self.api)

    def _native_birth(self, api, handle, pid):
        if api is not self.api or handle != 77 or pid != os.getpid():
            raise AssertionError('Same synthetic current-process query')
        return self.leaf('native.birth', 116444736010000000)

    def _clock_receipt(self, clock, sample):
        if clock is not self.clock:
            raise AssertionError('Same synthetic clock object')
        return self.leaf('native.clock_receipt', dict(synthetic_only=True, tick=sample['tick'], total_API_calls=None))

    def create_native_job(self, descriptor):
        self.descriptors.append(descriptor)
        return self.leaf('native.create_job', self.job)

    def _job(self, job):
        if job is not self.job:
            raise AssertionError('Same original synthetic Job')
        return self.leaf('native.job_record', dict(api=self.api, process=None, attached=False,
            duplicate=None, name=self.job.name))

    def _member_ids(self, api, handle):
        if api is not self.api or handle != 55:
            raise AssertionError('Same synthetic Job/member handle')
        value = next(self.member_values) if self.member_values is not None else []
        return self.leaf('native.members', value)

    def close_job(self):
        value = self.close_facts if self.close_facts is not None else dict(
            schema='development_sampling_native_job_close_v3', original_handle=55,
            close_handle_checked=True, closed=True)
        value = self.leaf('job.close', value)
        self.job.handle = None
        return value


def invoke(fake, collector=None, **kwargs):
    spans = spans_module if collector is None else types.SimpleNamespace(SpanCollector=lambda timer:collector)
    timer = kwargs.pop('diagnostic_timer', ScriptTimer())
    return component.run_component(native=fake, qpc=fake.qpc, spans=spans,
        parent_raw=parent_raw(), mode='SYNTHETIC_CPU', owner_nonce='c'*32,
        diagnostic_timer=timer, time_api=fake.time, **kwargs)


class NativeCleanupComponentChecks(unittest.TestCase):
    def test_span_constructor_normal_veto_critical_once_and_bounded_capacity(self):
        timer = ScriptTimer()
        collector = spans_module.SpanCollector(timer)
        self.assertEqual(timer.calls, 0)
        trace = []
        value = object()
        operation = lambda:(trace.append('operation'), value)[1]
        validate = lambda result:trace.append(('validate', result is value))
        start_error = OSError('scripted diagnostic start failure')
        normal = spans_module.SpanCollector(ScriptTimer([start_error]))
        with self.assertRaises(OSError) as caught:
            normal.observe('normal', None, operation, validate)
        self.assertIs(caught.exception, start_error)
        self.assertEqual(trace, [])
        self.assertFalse(normal.receipt()['rows'][0]['elapsed_ns_known'])
        critical = spans_module.SpanCollector(ScriptTimer([start_error, 20]))
        self.assertIs(critical.observe('cleanup', None, operation, validate, critical=True), value)
        self.assertEqual(trace, ['operation', ('validate', True)])
        report = critical.receipt()
        self.assertEqual(report['operation_attempts'], 1)
        self.assertEqual(report['validator_attempts'], 1)
        self.assertFalse(report['diagnostic_complete'])
        self.assertIsNone(report['rows'][0]['elapsed_ns'])
        trace.clear()
        for index in range(spans_module.ROW_CAP):
            collector.observe(str(index), None, lambda:None, lambda result:None)
        timer_calls = timer.calls
        with self.assertRaises(spans_module.SpanCapacityError):
            collector.observe('overflow', None, operation, validate)
        self.assertEqual(trace, [])
        self.assertEqual(timer.calls, timer_calls)
        for index in range(spans_module.DIAGNOSTIC_FAILURE_CAP+5):
            self.assertIs(collector.observe('critical-overflow', None, operation, validate, critical=True), value)
        report = collector.receipt()
        self.assertEqual(report['recorded_rows'], spans_module.ROW_CAP)
        self.assertEqual(report['capacity_rejections'], 1)
        self.assertEqual(report['dropped_critical_rows'], spans_module.DIAGNOSTIC_FAILURE_CAP+5)
        self.assertLessEqual(len(report['diagnostic_failures']), spans_module.DIAGNOSTIC_FAILURE_CAP)
        self.assertEqual(report['diagnostic_failures_dropped'], 6)
        reserve_error = OSError('record reserve failed')
        broken = spans_module.SpanCollector(ScriptTimer())
        with mock.patch.object(broken, '_reserve', side_effect=reserve_error):
            for index in range(spans_module.ROW_CAP+5):
                self.assertIs(broken.observe('critical-record', None, operation, validate, critical=True), value)
        self.assertLessEqual(len(broken._failed_row_ids), spans_module.ROW_CAP)
        self.assertEqual(broken.receipt()['recorded_rows'], 0)

    def test_span_original_cause_returned_facts_nested_inclusive_and_unknown_endpoint(self):
        value = object()
        operation_error = RuntimeError('original cleanup escape')
        endpoint_error = OSError('diagnostic endpoint also failed')
        collector = spans_module.SpanCollector(ScriptTimer([1, endpoint_error]))
        def fail():
            raise operation_error
        with self.assertRaises(RuntimeError) as caught:
            collector.observe('failed-operation', None, fail, lambda result:self.fail('validator after failed op'), critical=True)
        self.assertIs(caught.exception, operation_error)
        self.assertFalse(operation_error.diagnostic_span_partial['operation_returned'])
        self.assertIsNone(collector.receipt()['rows'][0]['elapsed_ns'])
        validation_error = ValueError('original validator refusal')
        collector = spans_module.SpanCollector(ScriptTimer([1, endpoint_error]))
        def reject(result):
            self.assertIs(result, value)
            raise validation_error
        with self.assertRaises(ValueError) as caught:
            collector.observe('returned-before-veto', None, lambda:value, reject, critical=True)
        self.assertIs(caught.exception, validation_error)
        self.assertIs(validation_error.diagnostic_span_partial['operation_facts'], value)
        self.assertTrue(validation_error.diagnostic_span_partial['operation_returned'])
        collector = spans_module.SpanCollector(ScriptTimer([0, 3, 8, 10]))
        self.assertIs(collector.observe('parent', None,
            lambda:collector.observe('child', 'parent', lambda:value, lambda result:None), lambda result:None), value)
        report = collector.receipt()
        self.assertEqual([row['elapsed_ns'] for row in report['rows']], [10, 5])
        self.assertEqual([row['parent_span_id'] for row in report['rows']], [None, 'parent'])
        self.assertTrue(report['inclusive_parent_child_intervals'])
        self.assertFalse(report['intervals_are_additive'])
        self.assertNotIn('operation_facts', report)
        self.assertTrue(all('operation_facts' not in row for row in report['rows']))
        json.dumps(report, allow_nan=False)
        self.assertFalse(report['raw_operation_facts_retained'])
        collector = spans_module.SpanCollector(ScriptTimer([1, True]))
        self.assertIs(collector.observe('critical-bool-end', None, lambda:value, lambda result:None, critical=True), value)
        self.assertFalse(collector.receipt()['rows'][0]['elapsed_ns_known'])

    def test_expected_fault_diagnostic_exact_bound_cleanup_empty_job_and_scope(self):
        fake = FakeNative()
        facts = invoke(fake)
        result = component.require_complete_diagnostic(facts, expected_mode='SYNTHETIC_CPU')
        self.assertEqual(result['status'], 'EXPECTED_FAULT_DIAGNOSTIC_FACTS_CONSISTENT')
        self.assertEqual(facts['status'], 'EXPECTED_FAULT_DIAGNOSTIC')
        self.assertTrue(facts['fixture_only'])
        self.assertFalse(facts['dependency_modules_concrete'])
        self.assertFalse(facts['actual_authority'])
        self.assertFalse(facts['physical_resource_release_certified'])
        self.assertFalse(facts['full_chain_cleanup_certified'])
        self.assertIsNone(facts['popen_release']); self.assertIsNone(facts['worker_release'])
        self.assertIsNone(facts['native_API_call_total'])
        self.assertEqual(facts['job_creation_attempts'], 1)
        self.assertEqual(facts['job_created_count'], 1)
        self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
        self.assertEqual(facts['original_cleanup_invocations'], 1)
        self.assertTrue(facts['cleanup_attempt_consumed'])
        self.assertEqual(facts['injected_cleanup_clock_calls'], 1)
        self.assertEqual(facts['synthetic_debug_calls'], ['drain_cleanup', 'observe_original_exit'])
        for stage in ('native.create_job', 'job.hard_stop', 'job.close'):
            self.assertEqual(fake.trace.count(stage), 1)
        self.assertEqual(fake.trace.count('native.members'), 2)
        self.assertEqual(fake.sample_count, 2)
        self.assertEqual(fake.descriptors[0]['wall_seconds'], 900)
        self.assertEqual(fake.descriptors[0]['owner_deadline_tick'], 9101)
        self.assertEqual(facts['component_deadline_monotonic'], facts['component_start_monotonic']+15)
        cleanup = facts['cleanup']; ledger = cleanup['ledger_shield']
        self.assertEqual(cleanup['cleanup_wait_deadline'], cleanup['cleanup_wait_start']+2)
        self.assertIsNone(cleanup['cleanup_descriptor'])
        self.assertFalse(cleanup['wait_attempted'])
        self.assertEqual(cleanup['failure_facts'], [dict(stage='original_cleanup_clock', type='RuntimeError', message=component.CLOCK_FAULT)])
        self.assertEqual(facts['first_operation_failure'], cleanup['failure_facts'][0])
        self.assertEqual(ledger['ledger_callback_attempts'], 1)
        self.assertEqual(ledger['ledger_callback_returned'], 0)
        self.assertEqual(facts['ledger_secondary_failure_facts'], [dict(
            stage='cleanup_failure_ledger:original_cleanup_clock', type='OSError', message=component.LEDGER_FAULT)])
        tree = ast.parse(parent_raw())
        expected = [dict(name=node.name, line_start=node.lineno, line_end=node.end_lineno,
            ast_sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest())
            for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('_require', '_cleanup_original')]
        self.assertEqual(facts['selected_original_anchors'], expected)
        with self.assertRaises(ValueError):
            component.require_complete_diagnostic(facts)

    def test_body_primary_and_job_creation_unknown_preserve_once_cleanup_prefix(self):
        primary = OSError('complete prequery failed')
        fake = FakeNative(failures={'native.members':[primary, None]})
        with self.assertRaises(OSError) as caught:
            invoke(fake)
        self.assertIs(caught.exception, primary)
        facts = primary.native_cleanup_component_partial
        self.assertEqual(facts['first_operation_failure']['stage'], 'component_complete_empty_prequery')
        self.assertEqual(facts['unexpected_failure_facts'][0]['message'], str(primary))
        self.assertEqual(facts['status'], 'FAIL_COMPONENT_DIAGNOSTIC')
        self.assertIsNone(facts['pre_job_member_ids'])
        self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
        self.assertEqual(facts['original_cleanup_invocations'], 1)
        self.assertTrue(facts['cleanup']['job_empty'])
        self.assertTrue(facts['cleanup']['job_close']['closed'])
        self.assertFalse(facts['checked_empty_job_closed'])
        self.assertEqual(fake.trace.count('job.close'), 1)
        self.assertEqual(fake.trace.count('native.create_job'), 1)
        creation = RuntimeError('create returned no Job object')
        fake = FakeNative(failures={'native.create_job':creation})
        with self.assertRaises(RuntimeError) as caught:
            invoke(fake)
        self.assertIs(caught.exception, creation)
        facts = creation.native_cleanup_component_partial
        self.assertEqual(facts['job_creation_attempts'], 1)
        self.assertEqual(facts['job_returned_count'], 0)
        self.assertIsNone(facts['job_created_count'])
        self.assertTrue(facts['job_creation_partial_unknown'])
        self.assertIsNone(facts['original_job_handle'])
        self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
        self.assertEqual(facts['original_cleanup_invocations'], 1)
        self.assertEqual(fake.trace.count('job.close'), 0)
        self.assertFalse(facts['physical_resource_release_certified'])

    def test_nonledger_original_errors_returned_cleanup_and_escape_unknown_not_retried(self):
        for stage in ('job.hard_stop', 'job.close'):
            with self.subTest(stage=stage):
                primary = OSError('original '+stage+' refusal')
                fake = FakeNative(failures={stage:primary})
                with self.assertRaises(OSError) as caught:
                    invoke(fake)
                self.assertIs(caught.exception, primary)
                facts = primary.native_cleanup_component_partial
                self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
                self.assertEqual(facts['original_cleanup_invocations'], 1)
                self.assertEqual(facts['first_operation_failure']['message'], component.CLOCK_FAULT)
                self.assertEqual(facts['cleanup']['failure_facts'][0]['message'], component.CLOCK_FAULT)
                self.assertEqual(facts['cleanup']['failure_facts'][1]['message'], str(primary))
                self.assertEqual(facts['unexpected_failure_facts'][0]['message'], str(primary))
                self.assertEqual(facts['cleanup']['ledger_shield']['ledger_callback_attempts'], 2)
                self.assertEqual(fake.trace.count('job.hard_stop'), 1)
                self.assertEqual(fake.trace.count('job.close'), 1)
                self.assertEqual(fake.sample_count, 2)
        escaped = RuntimeError('original cleanup monotonic unavailable')
        fake = FakeNative(time_values=[1.0]*7+[escaped, 1.0])
        with self.assertRaises(RuntimeError) as caught:
            invoke(fake)
        self.assertIs(caught.exception, escaped)
        facts = escaped.native_cleanup_component_partial
        self.assertIsNone(facts['cleanup'])
        self.assertFalse(facts['cleanup_partial']['original_cleanup_returned'])
        self.assertIsNone(facts['cleanup_partial']['original_cleanup_facts'])
        self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
        self.assertEqual(facts['original_cleanup_invocations'], 1)
        self.assertTrue(facts['cleanup_attempt_consumed'])
        self.assertEqual(fake.trace.count('job.hard_stop'), 0)
        self.assertEqual(fake.trace.count('job.close'), 0)
        self.assertFalse(facts['checked_empty_job_closed'])
        fake = FakeNative(close_facts=dict(schema='development_sampling_native_job_close_v3',
            original_handle=55, close_handle_checked=False, closed=True))
        with self.assertRaises(ValueError) as caught:
            invoke(fake)
        facts = caught.exception.native_cleanup_component_partial
        self.assertFalse(facts['checked_empty_job_closed'])
        self.assertEqual(facts['unexpected_failure_facts'][0]['stage'], 'component_returned_fact_validation')
        with self.assertRaises(ValueError):
            component.require_complete_diagnostic(facts, expected_mode='SYNTHETIC_CPU')

    def test_final_domain_inclusive_deadline_and_capture_veto_keep_returned_cleanup(self):
        first = dict(backend=raw_qpc.BACKEND, host_id='a'*64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10, tick=101)
        for post in (dict(first, host_id='b'*64, tick=102), dict(first, tick=251), dict(first, tick=100)):
            with self.subTest(post=post):
                fake = FakeNative(samples=[first, post])
                with self.assertRaises(ValueError) as caught:
                    invoke(fake)
                facts = caught.exception.native_cleanup_component_partial
                self.assertEqual(facts['unexpected_failure_facts'][0]['stage'], 'component_post_cleanup_clock')
                self.assertEqual(facts['post_qpc_sample'], post)
                self.assertTrue(facts['cleanup']['job_empty'])
                self.assertTrue(facts['cleanup']['job_close']['closed'])
                self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
                self.assertEqual(fake.trace.count('job.close'), 1)
                self.assertFalse(facts['physical_resource_release_certified'])
                with self.assertRaises(ValueError):
                    component.require_complete_diagnostic(facts, expected_mode='SYNTHETIC_CPU')
        fake = FakeNative(time_values=[1.0]*8+[16.0])
        with self.assertRaises(ValueError) as caught:
            invoke(fake)
        facts = caught.exception.native_cleanup_component_partial
        self.assertEqual(facts['component_finish_monotonic'], facts['component_deadline_monotonic'])
        self.assertTrue(facts['cleanup']['job_close']['closed'])
        self.assertEqual(facts['unexpected_failure_facts'][0]['stage'], 'component_post_cleanup_budget')
        capture_error = OSError('timing receipt unavailable after cleanup returned')
        collector = spans_module.SpanCollector(ScriptTimer())
        fake = FakeNative()
        with mock.patch.object(collector, 'receipt', side_effect=capture_error):
            with self.assertRaises(OSError) as caught:
                invoke(fake, collector)
        self.assertIs(caught.exception, capture_error)
        facts = capture_error.native_cleanup_component_partial
        self.assertTrue(facts['cleanup']['job_close']['closed'])
        self.assertIsNone(facts['diagnostic_spans'])
        self.assertEqual(facts['unexpected_failure_facts'][0]['stage'], 'component_timing_capture')
        self.assertEqual(facts['original_cleanup_invocations'], 1)

    def test_critical_timing_record_and_adapter_failure_never_repeat_or_green_cleanup(self):
        for values in ([OSError('before cleanup diagnostic endpoint failed'), 20],
                [10, OSError('after cleanup diagnostic endpoint failed')]):
            with self.subTest(values=values):
                fake = FakeNative()
                facts = invoke(fake, diagnostic_timer=ScriptTimer(values))
                self.assertTrue(facts['checked_empty_job_closed'])
                self.assertEqual(facts['original_cleanup_invocations'], 1)
                self.assertEqual(fake.trace.count('job.hard_stop'), 1)
                self.assertEqual(fake.trace.count('job.close'), 1)
                self.assertEqual(fake.sample_count, 2)
                self.assertFalse(facts['diagnostic_spans']['diagnostic_complete'])
                self.assertIsNone(facts['diagnostic_spans']['rows'][0]['elapsed_ns'])
                with self.assertRaises(ValueError):
                    component.require_complete_diagnostic(facts, expected_mode='SYNTHETIC_CPU')
        collector = spans_module.SpanCollector(ScriptTimer())
        fake = FakeNative()
        with mock.patch.object(collector, '_update', side_effect=OSError('record update failed')):
            facts = invoke(fake, collector)
        self.assertTrue(facts['checked_empty_job_closed'])
        self.assertFalse(facts['diagnostic_spans']['metadata_recording_healthy'])
        self.assertIsNone(facts['diagnostic_spans']['rows'][0]['operation_returned'])
        self.assertEqual(fake.trace.count('job.close'), 1)
        with self.assertRaises(ValueError):
            component.require_complete_diagnostic(facts, expected_mode='SYNTHETIC_CPU')
        for already_entered in (False, True):
            with self.subTest(adapter_entered=already_entered):
                primary = OSError('external diagnostic adapter failed')
                collector = spans_module.SpanCollector(ScriptTimer())
                def broken_adapter(stage, parent, operation, validate, *, critical):
                    self.assertTrue(critical)
                    if already_entered:
                        validate(operation())
                    raise primary
                fake = FakeNative()
                with mock.patch.object(collector, 'observe', side_effect=broken_adapter):
                    with self.assertRaises(OSError) as caught:
                        invoke(fake, collector)
                self.assertIs(caught.exception, primary)
                facts = primary.native_cleanup_component_partial
                self.assertEqual(facts['cleanup_wrapper_invocations'], 1)
                self.assertEqual(facts['original_cleanup_invocations'], 1)
                self.assertTrue(facts['cleanup_attempt_consumed'])
                self.assertTrue(facts['cleanup']['job_close']['closed'])
                self.assertEqual(fake.trace.count('job.close'), 1)
                self.assertFalse(facts['physical_resource_release_certified'])

    def test_closed_parameters_bound_source_and_default_dispatch_have_no_native_or_io(self):
        raw = parent_raw()
        for replacement in (raw[:-1]+bytes([raw[-1]^1]), b'', 'not bytes'):
            fake = FakeNative()
            with self.assertRaises(ValueError):
                component.run_component(native=fake, qpc=fake.qpc, spans=spans_module,
                    parent_raw=replacement, mode='SYNTHETIC_CPU', time_api=fake.time)
            self.assertEqual(fake.trace, [])
        for changes in (dict(mode='NATIVE'), dict(mode=True), dict(component_seconds=16),
                dict(component_seconds=True), dict(owner_nonce='invalid'), dict(diagnostic_timer=None), dict(unknown=True)):
            fake = FakeNative()
            args = dict(native=fake, qpc=fake.qpc, spans=spans_module, parent_raw=raw,
                mode='SYNTHETIC_CPU', time_api=fake.time)
            args.update(changes)
            with self.assertRaises((ValueError, TypeError)):
                component.run_component(**args)
            self.assertEqual(fake.trace, [])
        fake = FakeNative()
        with self.assertRaises(ValueError) as caught:
            component.run_component(native=fake, qpc=fake.qpc, spans=spans_module,
                parent_raw=raw, mode='NATIVE_EMPTY_JOB', owner_nonce='c'*32,
                diagnostic_timer=ScriptTimer(), time_api=fake.time)
        self.assertFalse(caught.exception.native_cleanup_component_partial['dependency_modules_concrete'])
        self.assertEqual(fake.trace.count('native.create_job'), 0)
        self.assertEqual(fake.trace.count('native.windows'), 0)
        tree = source_tree(component)
        bound = function_node(tree, '_bound_cleanup')
        self.assertEqual(sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'exec' for node in ast.walk(bound)), 1)
        run = function_node(tree, 'run_component')
        invokes = [node for node in ast.walk(run) if isinstance(node, ast.Call)]
        self.assertEqual(sum(ast.unparse(node.func) == 'native.create_native_job' for node in invokes), 1)
        self.assertFalse(any('Popen' in ast.unparse(node.func) or 'attach_and_resume' in ast.unparse(node.func)
            for node in invokes))
        stages = ('prepare', 'controls', 'native_resource', 'archive', 'previous', 'reader', 'load', 'publish')
        with ExitStack() as stack:
            for stage in stages:
                stack.enter_context(mock.patch.object(driver, stage, side_effect=AssertionError('explicit stage called '+stage)))
            for owner, method in ((Path, 'open'), (Path, 'read_bytes'), (Path, 'lstat'), (Path, 'stat'),
                    (os, 'lstat'), (os, 'stat'), (driver.time, 'perf_counter_ns'), (driver.time, 'monotonic')):
                stack.enter_context(mock.patch.object(owner, method, side_effect=AssertionError('pure dispatch touched resource')))
            stack.enter_context(mock.patch.object(component, 'run_component', side_effect=AssertionError('automatic component')))
            stack.enter_context(mock.patch.object(spans_module, 'SpanCollector', side_effect=AssertionError('automatic timer collector')))
            for args, expected in (([], 0), (['--describe'], 0), (['--run-model'], 2), (['--native-resource', '--native-resource'], 2)):
                with mock.patch.object(driver.sys, 'argv', ['driver']+args), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(driver.main(), expected)
                if expected == 0:
                    facts = json.loads(output.getvalue())
                    self.assertEqual(facts['status'], 'DESCRIBE_ONLY_NO_IO_NO_NATIVE')
                    self.assertFalse(facts['actual_authority'])
                    self.assertEqual(facts['native_worker_launches'], 0)
                    self.assertEqual(facts['gpu_queries'], 0)
        self.assertEqual(component.describe()['native_calls'], 0)
        self.assertFalse(component.describe()['physical_resource_release_certified'])
        self.assertFalse(spans_module.describe()['execution_deadline_authority'])
