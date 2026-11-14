"""E193 lightweight coordinator controls; no complete scheduling/native run."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_job_coordinator_v1 as coordinator
from assets import development_sampling_runtime_v1 as runtime
from assets.development_sampling_cpu_hook_backend_v1 import CpuHookBackend
from assets.development_sampling_live_monitor_v2 import Monitor


class ScalarModel:
    def __init__(self):
        self.body_calls = 0


class ControlledMonitor(Monitor):
    """Canonical subclass isolates the coordinator from clock/native work."""
    def __init__(self):
        self.fixture_only = True
        self.field_calls = 0
        self.backend_lifecycle = 'ACTIVE'
        self.cleanup_attempts = 0
        self.primary_failure = None
        self.hook_model = self.hook_handle = None
        self.check_count = 0
        self.check_error = None
        self.failures = []
        self.descriptor_snapshot = dict(owner_start_tick=123, owner_deadline_tick=900123)

    def failure_facts(self, error):
        if self.primary_failure is None:
            self.primary_failure = error
        elif error is not self.primary_failure and all(error is not item for item in self.failures):
            self.failures.append(error)
        self.primary_failure.job_monitor_secondary_failures = tuple(self.failures)

    def check(self, *unused):
        self.check_count += 1
        if self.primary_failure is not None:
            raise self.primary_failure
        if self.check_error is not None:
            self.failure_facts(self.check_error)
            raise self.check_error


class ControlledBackend(CpuHookBackend):
    def __init__(self, monitor):
        self.fixture_only = True
        self.monitor = monitor
        self.model = ScalarModel()
        self.hook = object()
        monitor.hook_model, monitor.hook_handle = self.model, self.hook
        self.close_count = 0
        self.close_error = None
        self.prepare_error = None
        self.prepare_calls = 0

    @property
    def cpu_body_calls(self):
        return self.model.body_calls

    def prepare(self, *unused):
        self.prepare_calls += 1
        if self.prepare_error is not None:
            raise self.prepare_error

    def close(self):
        self.close_count += 1
        self.monitor.cleanup_attempts += 1
        self.monitor.backend_lifecycle = 'CLOSING'
        if self.close_error is not None:
            self.monitor.backend_lifecycle = 'CLEANUP_FAILED'
            self.monitor.failure_facts(self.close_error)
            raise self.monitor.primary_failure
        self.monitor.backend_lifecycle = 'CLOSED'
        if self.monitor.primary_failure is not None:
            raise self.monitor.primary_failure


class MemoryJournal:
    fixture_only = True
    def __init__(self):
        self.window_count = self.chain_count = 0
        self.error = None
        self.json_calls = 0

    def json(self, *unused):
        self.json_calls += 1
        if self.error is not None:
            raise self.error

    def begin_window(self, *unused):
        return self.window_count + 1

    def complete_window(self, *unused):
        self.window_count += 1

    def complete_chain(self, *unused):
        self.chain_count += 1


class CoordinatorChecks(unittest.TestCase):
    def setup_job(self):
        monitor = ControlledMonitor()
        return ControlledBackend(monitor), monitor, MemoryJournal()

    def valid_stub(self, mode='reference', *, body_delta=0, lifecycle=None):
        def stub(backend, monitor, journal, *, clock, **unused):
            counts = coordinator.MODE_COUNTS[mode]
            backend.model.body_calls = counts['field_calls'] + body_delta
            monitor.field_calls = counts['field_calls']
            journal.window_count, journal.chain_count = counts['windows'], counts['chains']
            backend.close()
            monitor.check('backend_cleanup_complete')
            if lifecycle is not None:
                monitor.backend_lifecycle = lifecycle
            return dict(fixture_only=True, optimizer_updates=0, scientific_completion=False,
                        backend_cleanup_finished=True, normalized_outputs={})
        return stub

    def run_job(self, components, operation, mode='reference', **kwargs):
        backend, monitor, journal = components
        name = 'run_reference' if mode == 'reference' else 'run_timing'
        with mock.patch.object(runtime, name, side_effect=operation):
            return coordinator.run_cpu_job(mode, backend, monitor, journal,
                                           clock=lambda: 0.0, **kwargs)

    def rejected(self, components, operation, *, expected=None, mode='reference', **kwargs):
        try:
            self.run_job(components, operation, mode, **kwargs)
        except BaseException as error:
            if expected is not None:
                self.assertIs(error, expected)
            self.assertEqual(error.cpu_job_partial_receipt['status'], 'CPU_JOB_REJECTED_PARTIAL_RETAINED')
            return error
        self.fail('CPU job unexpectedly completed')

    def test_default_cli_no_files_native_callbacks_or_heavy_import(self):
        original = builtins.__import__
        def guard(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'torch', 'psutil', 'ctypes', 'subprocess', 'models', 'datasets'):
                raise AssertionError('Forbidden default import ' + name)
            return original(name, *args, **kwargs)
        for argv in ([], ['--describe'], ['--execute'], ['--execute', '--describe']):
            output = io.StringIO()
            with mock.patch.object(builtins, '__import__', side_effect=guard), \
                    mock.patch.object(Path, 'open', side_effect=AssertionError('No default file read')), \
                    contextlib.redirect_stdout(output):
                code = coordinator.main(argv)
            value = json.loads(output.getvalue())
            self.assertFalse(value['execution_ready'])
            self.assertEqual(value['model_calls'], 0)
            self.assertEqual(code, 0 if argv in ([], ['--describe']) else 2)

    def test_reference_success_exact_cpu_body_hook_join_and_closed(self):
        parts = self.setup_job()
        result = self.run_job(parts, self.valid_stub())
        self.assertEqual((result['cpu_body_calls'], result['hook_field_calls']), (6600, 6600))
        self.assertEqual(result['backend_lifecycle'], 'CLOSED')
        self.assertTrue(result['independent_cpu_body_hook_join'])
        self.assertFalse(result['scientific_completion'])
        self.assertFalse(result['gpu_capability_issued'])
        self.assertEqual((parts[0].close_count, parts[1].cleanup_attempts), (1, 1))

    def test_timing_forwards_exact_arguments_to_frozen_runtime(self):
        parts = self.setup_job()
        reference = object()
        seen = {}
        base = self.valid_stub('timing')
        def operation(actual, backend, monitor, journal, **kwargs):
            seen.update(kwargs)
            self.assertIs(actual, reference)
            return base(backend, monitor, journal, **kwargs)
        result = self.run_job(parts, operation, 'timing', reference=reference,
                              seed=144123, repetition=2, measured_order=[25, 50])
        self.assertEqual(result['cpu_body_calls'], 8500)
        self.assertEqual((seen['seed'], seen['repetition'], seen['measured_order']), (144123, 2, [25, 50]))

    def test_external_backend_first_error_survives_close_secondary(self):
        parts = self.setup_job()
        primary, secondary = ValueError('prepare first'), RuntimeError('close second')
        parts[0].prepare_error, parts[0].close_error = primary, secondary
        def operation(backend, monitor, journal, **unused):
            try:
                backend.prepare(0, None)
            finally:
                backend.close()
        error = self.rejected(parts, operation, expected=primary)
        self.assertIs(parts[1].primary_failure, primary)
        self.assertEqual(parts[0].close_count, 1)
        self.assertTrue(any(row['message'] == 'close second' for row in error.cpu_job_secondary_failures))

    def test_scheduler_own_validation_first_survives_finally_close(self):
        parts = self.setup_job()
        primary, secondary = ValueError('scheduler validation first'), RuntimeError('cleanup second')
        parts[0].close_error = secondary
        def operation(backend, monitor, journal, **unused):
            try:
                raise primary
            finally:
                backend.close()
        error = self.rejected(parts, operation, expected=primary)
        self.assertEqual(error.cpu_job_partial_receipt['primary_failure']['stage'],
                         'frozen_scheduler:primary_before_cleanup')
        self.assertEqual(error.cpu_job_partial_receipt['backend_lifecycle'], 'CLEANUP_FAILED')

    def test_journal_error_is_original_and_cleanup_once(self):
        parts = self.setup_job()
        primary = OSError('journal durable failure')
        parts[2].error = primary
        def operation(backend, monitor, journal, **unused):
            try:
                journal.json('identity', {})
            finally:
                backend.close()
        self.rejected(parts, operation, expected=primary)
        self.assertEqual((parts[2].json_calls, parts[0].close_count), (1, 1))

    def test_monitor_sticky_first_is_same_object(self):
        parts = self.setup_job()
        primary = RuntimeError('resource stop original')
        parts[1].check_error = primary
        def operation(backend, monitor, journal, **unused):
            try:
                monitor.check('entry')
            finally:
                backend.close()
        self.rejected(parts, operation, expected=primary)
        self.assertIs(parts[1].primary_failure, primary)

    def test_clock_failure_preserved_without_postfailure_clock(self):
        parts = self.setup_job()
        primary = RuntimeError('sampling clock failure')
        counter = []
        def clock():
            counter.append(1)
            raise primary
        def operation(backend, monitor, journal, *, clock):
            try:
                clock()
            finally:
                backend.close()
        with mock.patch.object(runtime, 'run_reference', side_effect=operation):
            with self.assertRaises(RuntimeError) as caught:
                coordinator.run_cpu_job('reference', *parts, clock=clock)
        self.assertIs(caught.exception, primary)
        self.assertEqual(len(counter), 1)
        self.assertEqual(primary.cpu_job_partial_receipt['coordinator_postfailure_clock_reads'], 0)

    def test_cleanup_only_failure_becomes_original_primary(self):
        parts = self.setup_job()
        primary = RuntimeError('cleanup only primary')
        parts[0].close_error = primary
        def operation(backend, monitor, journal, **unused):
            backend.close()
        self.rejected(parts, operation, expected=primary)
        self.assertEqual(parts[0].close_count, 1)

    def test_cleanup_reentry_never_calls_backend_twice(self):
        parts = self.setup_job()
        def operation(backend, monitor, journal, **unused):
            backend.close()
            backend.close()
        self.rejected(parts, operation)
        self.assertEqual(parts[0].close_count, 1)
        self.assertEqual(parts[1].cleanup_attempts, 1)

    def test_spent_cpu_attempt_cannot_retry(self):
        parts = self.setup_job()
        self.run_job(parts, self.valid_stub())
        operation = mock.Mock(side_effect=AssertionError('No retry scheduler'))
        with self.assertRaises(coordinator.CoordinatorError):
            self.run_job(parts, operation)
        operation.assert_not_called()
        self.assertEqual(parts[0].close_count, 1)

    def test_body_and_hook_count_mismatch_rejected(self):
        error = self.rejected(self.setup_job(), self.valid_stub(body_delta=-1))
        receipt = error.cpu_job_partial_receipt
        self.assertEqual((receipt['observed_cpu_body_calls'], receipt['observed_hook_field_calls']), (6599, 6600))

    def test_nonclosed_terminal_lifecycle_rejected(self):
        self.rejected(self.setup_job(), self.valid_stub(lifecycle='CLEANUP_FAILED'))

    def test_full_journal_support_mismatch_rejected(self):
        base = self.valid_stub()
        def operation(backend, monitor, journal, **kwargs):
            value = base(backend, monitor, journal, **kwargs)
            journal.window_count -= 1
            return value
        self.rejected(self.setup_job(), operation)

    def test_scientific_result_cannot_escape_cpu_scope(self):
        base = self.valid_stub()
        def operation(backend, monitor, journal, **kwargs):
            value = base(backend, monitor, journal, **kwargs)
            value['scientific_completion'] = True
            return value
        self.rejected(self.setup_job(), operation)

    def test_scope_labels_without_canonical_types_refused_before_callbacks(self):
        class Labels:
            fixture_only = True
        callback = mock.Mock(side_effect=AssertionError('No caller-labelled execution'))
        with mock.patch.object(runtime, 'run_reference', callback), self.assertRaises(coordinator.CoordinatorError):
            coordinator.run_cpu_job('reference', Labels(), Labels(), Labels(), clock=callback)
        callback.assert_not_called()

    def test_wrong_original_model_hook_join_refused(self):
        parts = self.setup_job()
        parts[1].hook_handle = object()
        operation = mock.Mock(side_effect=AssertionError('No wrong registered hook execution'))
        with self.assertRaises(coordinator.CoordinatorError):
            self.run_job(parts, operation)
        operation.assert_not_called()

    def test_nonfresh_body_counter_refused(self):
        parts = self.setup_job()
        parts[0].model.body_calls = 1
        operation = mock.Mock(side_effect=AssertionError('No nonfresh body execution'))
        with self.assertRaises(coordinator.CoordinatorError):
            self.run_job(parts, operation)
        operation.assert_not_called()

    def test_real_entry_refuses_all_candidate_values_before_callbacks(self):
        callback = mock.Mock(side_effect=AssertionError('No real entry callback'))
        for candidate in (None, True, {}, callback):
            with self.subTest(candidate=type(candidate).__name__), self.assertRaises(ValueError):
                coordinator.run_real_job(candidate, backend=callback, clock=callback)
        callback.assert_not_called()

    def test_real_entry_stays_disconnected_even_if_metadata_gate_returns(self):
        from assets import development_sampling_job_admission_v3 as admission
        callback = mock.Mock(side_effect=AssertionError('No dispatch after metadata result'))
        with mock.patch.object(admission, 'require_job_capability', return_value={}), \
                self.assertRaises(coordinator.CoordinatorError):
            coordinator.run_real_job({}, callback=callback)
        callback.assert_not_called()

    def test_failure_facts_bounded_and_original_descriptor_unmodified(self):
        parts = self.setup_job()
        before = dict(parts[1].descriptor_snapshot)
        primary = RuntimeError('x' * 4096)
        def operation(backend, monitor, journal, **unused):
            try:
                raise primary
            finally:
                backend.close()
        self.rejected(parts, operation, expected=primary)
        self.assertEqual(len(primary.cpu_job_partial_receipt['primary_failure']['message']), 1024)
        self.assertEqual(parts[1].descriptor_snapshot, before)
        self.assertFalse(primary.cpu_job_partial_receipt['original_owner_extended'])


if __name__ == '__main__':
    unittest.main()
