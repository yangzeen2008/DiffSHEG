"""Pure closure metadata/negative gates only; never native process/close execution."""
import contextlib
import copy
import inspect
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_popen_close_v1 as close


def fixture_observation():
    """Fabricated scalar metadata; explicitly not a live physical-close proof."""
    process = dict(pid=111, returncode=0, popen_object_id=222, handle_object_id=333,
        handle_value=444, native_create_time_100ns=555)
    returns = [1, 111, 1, 0, 1, None, True, 0]
    calls = []
    for stage, returned in zip(close.STAGES, returns):
        values = dict(flags=0) if stage.startswith('GetHandleInformation.') else (
            dict(create_time_100ns=555, exit_time_100ns=777) if stage == 'GetProcessTimes.before' else (
            dict(exit_code=0) if stage == 'GetExitCodeProcess.before' else {}))
        last_error = None if stage in ('CPython.Handle.Close', 'Handle.closed.after') else (
            6 if stage == 'GetHandleInformation.after' else 0)
        calls.append(dict(stage=stage, status='RETURNED', return_value=returned, last_error=last_error,
            values=values, exception=None))
    return dict(schema=close.SCHEMA, status=close.SUCCESS, original_process=process, calls=calls,
        python_handle_closed_before=False, python_handle_closed_after=True, close_attempted=True,
        physical_handle_closed=True, primary_failure=None, secondary_failures=[], actual_authority=False,
        native_entry_authority=False, gpu_capability_issued=False, model_authority=False,
        reference_authority=False, model_calls=0, arrays_decoded=False, automatic_retries=0)


def fixture_failed_observation():
    value = fixture_observation(); value['status'] = close.FAILURE
    value['primary_failure'] = dict(stage='CPython.Handle.Close', type='OSError', message='private close failure')
    call = next(item for item in value['calls'] if item['stage'] == 'CPython.Handle.Close')
    call.update(status='RAISED', exception=copy.deepcopy(value['primary_failure']))
    return value


class PureTypedObservationChecks(unittest.TestCase):
    def setUp(self): self.value = fixture_observation()

    def test_complete_metadata_is_validation_only_and_never_authority(self):
        result = close.validate_close_observation(self.value)
        self.assertTrue(result['validation_only']); self.assertFalse(result['native_authenticity_verified'])
        for field in ('actual_authority', 'native_entry_authority', 'gpu_capability_issued', 'model_authority', 'reference_authority'):
            self.assertIs(result[field], False)
        self.assertEqual(result['staged_call_count'], 8)

    def test_metadata_inspection_performs_no_native_or_file_observation(self):
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('file')):
            self.assertTrue(close.validate_close_observation(self.value)['validation_only'])

    def test_durable_metadata_keeps_same_typed_pure_scope(self):
        value = json.loads(json.dumps(self.value))
        self.assertEqual(close.validate_close_observation(value), close.validate_close_observation(self.value))
        self.assertFalse(close.validate_close_observation(value)['actual_authority'])

    def test_returned_binding_is_independent_copy(self):
        result = close.validate_close_observation(self.value); result['original_process']['pid'] = 999
        self.assertEqual(self.value['original_process']['pid'], 111)

    def test_missing_extra_and_legacy_closed_fields_are_rejected(self):
        for kind in ('missing', 'extra', 'legacy'):
            changed = copy.deepcopy(self.value)
            if kind == 'missing': del changed['python_handle_closed_after']
            if kind == 'extra': changed['native_verified'] = True
            if kind == 'legacy': changed['_closed'] = True
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_schema_and_status_are_exact(self):
        for field, value in (('schema', 'old'), ('status', 'PASS'), ('status', True)):
            changed = copy.deepcopy(self.value); changed[field] = value
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_all_scope_flags_refuse_escalation(self):
        for field in ('actual_authority', 'native_entry_authority', 'gpu_capability_issued', 'model_authority', 'reference_authority', 'arrays_decoded'):
            changed = copy.deepcopy(self.value); changed[field] = True
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_model_call_and_retry_zero_are_exact_ints(self):
        for field in ('model_calls', 'automatic_retries'):
            for number in (False, 0.0, 1):
                changed = copy.deepcopy(self.value); changed[field] = number
                with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_original_process_binding_is_closed(self):
        changed = copy.deepcopy(self.value); changed['original_process']['closed'] = True
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        changed = copy.deepcopy(self.value); del changed['original_process']['handle_object_id']
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_original_positive_identifiers_reject_bool_zero_or_float(self):
        for field in ('pid', 'popen_object_id', 'handle_object_id', 'handle_value'):
            for number in (True, 0, 1.0):
                changed = copy.deepcopy(self.value); changed['original_process'][field] = number
                with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_pid_and_exit_code_respect_windows_unsigned_bounds(self):
        for field, number in (('pid', 1 << 32), ('returncode', -1), ('returncode', 1 << 32), ('returncode', False)):
            changed = copy.deepcopy(self.value); changed['original_process'][field] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_original_native_birth_must_exist_and_match(self):
        for number in (None, True, 0, 556):
            changed = copy.deepcopy(self.value); changed['original_process']['native_create_time_100ns'] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_native_handle_pid_must_match_this_original_process(self):
        changed = copy.deepcopy(self.value); changed['calls'][1]['return_value'] = 112
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_signaled_terminated_original_handle_is_required(self):
        for number in (258, (1 << 32) - 1):
            changed = copy.deepcopy(self.value); changed['calls'][3]['return_value'] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_original_native_exit_code_must_match(self):
        changed = copy.deepcopy(self.value); changed['calls'][4]['values']['exit_code'] = 1
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_before_native_valid_handle_observation_is_required(self):
        changed = copy.deepcopy(self.value); changed['calls'][0]['return_value'] = 0
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_closed_bool_alone_never_proves_physical_close(self):
        changed = copy.deepcopy(self.value); changed['calls'][-1]['return_value'] = 1; changed['calls'][-1]['last_error'] = 0
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        self.assertTrue(changed['python_handle_closed_after'])

    def test_invalid_handle_result_requires_error_six(self):
        for number in (0, 5, True, 6.0):
            changed = copy.deepcopy(self.value); changed['calls'][-1]['last_error'] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_correct_public_closed_property_requires_exact_true(self):
        for number in (False, None, 1):
            changed = copy.deepcopy(self.value); changed['python_handle_closed_after'] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        changed = copy.deepcopy(self.value); changed['calls'][-2]['return_value'] = False
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_original_open_property_and_single_attempt_are_required(self):
        for field, number in (('python_handle_closed_before', True), ('close_attempted', False), ('physical_handle_closed', False)):
            changed = copy.deepcopy(self.value); changed[field] = number
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_missing_duplicate_and_reordered_stages_are_rejected(self):
        for kind in ('missing', 'duplicate', 'order'):
            changed = copy.deepcopy(self.value)
            if kind == 'missing': changed['calls'].pop()
            if kind == 'duplicate': changed['calls'][1] = copy.deepcopy(changed['calls'][0])
            if kind == 'order': changed['calls'].reverse()
            with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_stage_fields_and_output_values_are_closed(self):
        changed = copy.deepcopy(self.value); changed['calls'][0]['native_verified'] = True
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        changed = copy.deepcopy(self.value); changed['calls'][0]['values']['injected'] = 1
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_native_returns_errors_and_outputs_reject_bool_float_and_overflow(self):
        for field in ('return_value', 'last_error'):
            for number in (True, 1.0, 1 << 32):
                changed = copy.deepcopy(self.value); changed['calls'][0][field] = number
                with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        changed = copy.deepcopy(self.value); changed['calls'][0]['values']['flags'] = True
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_python_close_returns_none_with_no_native_error_field(self):
        changed = copy.deepcopy(self.value); changed['calls'][5]['return_value'] = True
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)
        changed = copy.deepcopy(self.value); changed['calls'][5]['last_error'] = 0
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(changed)

    def test_failure_metadata_keeps_closed_physical_fact_without_granting_success(self):
        failed = fixture_failed_observation(); result = close.validate_close_observation(failed)
        self.assertTrue(result['validation_only']); self.assertTrue(result['physical_close_claim_consistent'])
        self.assertIn(close.FAILURE, result['status']); self.assertFalse(result['actual_authority'])

    def test_partial_before_native_close_remains_failure_not_a_retry(self):
        failed = fixture_failed_observation(); failed.update(calls=failed['calls'][:1], close_attempted=False,
            physical_handle_closed=False, python_handle_closed_after=None)
        failed['primary_failure'] = dict(stage='GetHandleInformation.before', type='OSError', message='private before failure')
        result = close.validate_close_observation(failed)
        self.assertFalse(result['physical_close_claim_consistent']); self.assertEqual(result['automatic_retries'], 0)

    def test_failed_physical_claim_still_requires_actual_invalid_handle_trace(self):
        failed = fixture_failed_observation(); failed['calls'].pop()
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(failed)

    def test_failure_requires_original_primary_and_bounded_closed_errors(self):
        failed = fixture_failed_observation(); failed['primary_failure'] = None
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(failed)
        failed = fixture_failed_observation(); failed['primary_failure']['native_observer'] = 'untrusted'
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(failed)
        failed = fixture_failed_observation(); failed['primary_failure']['message'] = 'x' * 4097
        with self.assertRaises(close.PopenCloseError): close.validate_close_observation(failed)


class NegativeFrontAndFailureChecks(unittest.TestCase):
    def test_fabricated_process_and_json_rejected_before_native_or_close(self):
        closer = mock.Mock(side_effect=AssertionError('fake close'))
        fake = types.SimpleNamespace(pid=111, returncode=0, _child_created=True,
            _handle=types.SimpleNamespace(closed=False, Close=closer))
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')):
            for candidate in (fake, dict(pid=111, returncode=0, handle=444), None, object()):
                with self.assertRaises(close.PopenCloseError): close.close_original_popen_handle(candidate)
        closer.assert_not_called()

    def test_caller_cannot_supply_a_native_observer_or_callback(self):
        self.assertEqual(list(inspect.signature(close.close_original_popen_handle).parameters), ['process'])
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')):
            with self.assertRaises(TypeError): close.close_original_popen_handle(None, observer=lambda: True)

    def test_json_close_observation_cannot_be_replayed_as_original_process(self):
        positive = fixture_observation(); result = close.validate_close_observation(positive)
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')):
            with self.assertRaises(close.PopenCloseError): close.close_original_popen_handle(positive)
        self.assertTrue(result['validation_only']); self.assertFalse(result['native_authenticity_verified'])

    def test_primary_attachment_preserves_same_exception_and_secondary_facts(self):
        primary = RuntimeError('original close failure'); observation = fixture_failed_observation()
        observation['primary_failure'] = close.error_record('CPython.Handle.Close', primary)
        observation['calls'][5]['exception'] = copy.deepcopy(observation['primary_failure'])
        observation['secondary_failures'] = [dict(stage='GetHandleInformation.after', type='OSError', message='secondary observer failure')]
        returned = close._preserve_failure(primary, observation)
        self.assertIs(returned, primary); self.assertEqual(str(returned), 'original close failure')
        self.assertEqual(returned.popen_close_observation['primary_failure'], observation['primary_failure'])
        self.assertEqual(returned.popen_close_secondary_failures, observation['secondary_failures'])
        self.assertEqual(returned.popen_close_observation['primary_failure']['type'], type(primary).__name__)

    def test_secondary_attachment_does_not_replace_original_baseexception(self):
        class PrimaryStop(BaseException): pass
        primary = PrimaryStop('original stop'); observation = fixture_failed_observation()
        observation['primary_failure'] = close.error_record('CPython.Handle.Close', primary)
        observation['calls'][5]['exception'] = copy.deepcopy(observation['primary_failure'])
        observation['secondary_failures'] = [dict(stage='Handle.closed.after', type='OSError', message='closed property failure')]
        with self.assertRaises(PrimaryStop) as found: raise close._preserve_failure(primary, observation)
        self.assertIs(found.exception, primary)
        self.assertEqual(found.exception.popen_close_secondary_failures[0]['stage'], 'Handle.closed.after')

    def test_attached_failure_is_independent_of_later_metadata_mutation(self):
        primary = OSError('original'); observation = fixture_failed_observation()
        close._preserve_failure(primary, observation); observation['original_process']['pid'] = 999
        self.assertEqual(primary.popen_close_observation['original_process']['pid'], 111)
        self.assertEqual(primary.popen_close_secondary_failures, [])

    def test_error_record_captures_original_type_and_bounded_text(self):
        error = RuntimeError('x' * 5000); result = close.error_record('CPython.Handle.Close', error)
        self.assertEqual(result['type'], 'RuntimeError'); self.assertEqual(len(result['message']), 4096)
        close.validate_error(result)

    def test_default_and_describe_never_native_or_file_work(self):
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')), \
             mock.patch.object(close, 'close_original_popen_handle', side_effect=AssertionError('close')), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('file')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(close.main([]), 0); self.assertEqual(close.main(['--describe']), 0)
        self.assertIn('DESCRIBE_ONLY_NO_IO', output.getvalue())
        self.assertFalse(close.describe()['future_producer_connected'])

    def test_unknown_cli_has_no_live_close_mode_or_automatic_retry(self):
        with mock.patch.object(close, '_windows', side_effect=AssertionError('native')):
            self.assertEqual(close.main(['--close-now']), 2)
        self.assertFalse(close.describe()['previous_native_attempt_retried'])
        self.assertEqual(close.describe()['automatic_retries'], 0)


if __name__ == '__main__':
    raise SystemExit(2)  # Root owns the separately frozen one-time CPU controls.
