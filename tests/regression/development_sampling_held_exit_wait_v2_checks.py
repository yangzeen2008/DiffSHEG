"""Eight fresh CPU controls for E209 original held-process exit waits.

The concrete Windows constructor is never called. A real pump instance made
with object.__new__ consumes only an in-memory original Popen/handle, a pure
QPC contract and synthetic WinAPI replies. No fixture is live native evidence.
"""
import contextlib
import copy
import os
import types
import unittest
from unittest import mock

from assets import development_sampling_model_init_debug_pump_v2 as pump_module
from assets import development_sampling_qpc_contract_v1 as qpc


class MemoryClock:
    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.tick = 1000000
        self.now = 500.0

    def sample(self):
        return {name: self.descriptor[name] for name in
                ('backend', 'host_id', 'boot_id', 'frequency_hz')} | {'tick': self.tick}

    def monotonic(self):
        return self.now

    def advance_wait(self, timeout_ms):
        # Synthetic scheduler progress, never a real sleep or native wait.
        ticks = max(1, timeout_ms * self.descriptor['frequency_hz'] // 1000)
        self.tick += ticks
        self.now += ticks / self.descriptor['frequency_hz']


class MemoryHandle:
    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value


class MemoryWinAPI:
    def __init__(self, clock, replies):
        self.clock = clock
        self.replies = list(replies)
        self.calls = []
        self.last_error = 0
        self.on_wait = None

    @staticmethod
    def c_void_p(value):
        return value

    def set_last_error(self, value):
        self.last_error = value

    def get_last_error(self):
        return self.last_error

    @staticmethod
    def WinError(value):
        return OSError(value, 'CPU_MOCK_WAIT_FAILED')

    def wait(self, handle, timeout_ms):
        self.calls.append((handle, timeout_ms))
        if not self.replies:
            raise AssertionError('Unexpected extra wait; synthetic replies exhausted')
        returned, error = self.replies.pop(0)
        self.last_error = error
        self.clock.advance_wait(timeout_ms)
        if self.on_wait is not None:
            self.on_wait(len(self.calls))
        if isinstance(returned, BaseException):
            raise returned
        return returned


@contextlib.contextmanager
def held_process(replies, *, cleanup=True, births=None):
    """Construct only in-memory custody; keep the real pump identity gates."""
    observed = object.__new__(pump_module.BorrowedModelInitDebugPump)
    descriptor = dict(schema=qpc.SCHEMA, backend=qpc.BACKEND,
        host_id='a' * 64, boot_id='01234567-89ab-cdef-0123-456789abcdef',
        frequency_hz=1000000, owner_nonce='b' * 32, owner_pid=os.getpid(),
        owner_create_time=1.0, owner_start_tick=0,
        owner_deadline_tick=900000000, wall_seconds=900)
    qpc.validate_descriptor(descriptor)
    clock = MemoryClock(descriptor)
    api = MemoryWinAPI(clock, replies)
    handle = MemoryHandle(311)
    process = types.SimpleNamespace(pid=77, _handle=handle)
    binding = dict(handle_value=311, pid=77, native_create_time_100ns=12345678)
    native_job = object()
    native_record = dict(descriptor=descriptor,
        native=types.SimpleNamespace(handle=56), process=process, attached=True)

    def same_job(value):
        if value is not native_job:
            raise AssertionError('Synthetic original Job object replaced')
        return native_record

    native = types.SimpleNamespace(_job=same_job,
        original_worker_close_binding=lambda job, popen: copy.deepcopy(binding))
    observed.native = native
    observed.qpc = qpc
    observed.c = api
    observed.k = types.SimpleNamespace(GetCurrentThreadId=lambda: 17,
        WaitForSingleObject=api.wait)
    observed.owner_pid = os.getpid()
    observed.owner_thread = 17
    observed.native_job = native_job
    observed.native_job_record = native_record
    observed.job = 56
    observed.descriptor = descriptor
    observed.original_deadline_tick = 240000000
    observed.process = process
    observed.binding = binding
    observed.launch_held_binding = copy.deepcopy(binding)
    observed.launch_held_identity = dict(popen_object_id=id(process),
        handle_object_id=id(handle), handle_value=311, pid=77)
    observed.cleanup_started = cleanup
    observed.cleanup_wait_deadline = clock.now + 2 if cleanup else None
    observed.cleanup_descriptor = dict(schema=qpc.CLEANUP_SCHEMA,
        descriptor=copy.deepcopy(descriptor), stop_tick=clock.tick,
        cleanup_deadline_tick=clock.tick + 2000000,
        cleanup_grace_seconds=2) if cleanup else None
    if cleanup:
        qpc.validate_cleanup_descriptor(observed.cleanup_descriptor)
    observed.clock = clock
    observed.last_tick = 0
    observed.original_exit_wait_count = 0
    observed.original_exit_observation = None
    observed.primary = None
    observed.ledger = None
    observed.launch_observation = None
    observed.original_process_fallback_stop = None
    observed.normal_completion = None
    observed.pending_record = None
    observed.pending = None
    observed.job_stop = dict(returned=True) if cleanup else None
    observed.root_held = False
    observed.root_continued = False
    observed.cleanup_drained = False
    observed.live = {}
    observed.debug_open_process_ids = set()
    observed.last_member_query = None
    for name in ('setup_calls', 'events', 'member_observations',
                 'member_transition_observations', 'member_query_saved',
                 'file_close_receipts', 'duplicate_close_receipts',
                 'abandoned_query_closes', 'cleanup_process_stop_observations',
                 'original_exit_attempts', 'errors', 'error_objects'):
        setattr(observed, name, [])
    for name in ('event_count', 'normal_event_count', 'cleanup_event_count',
                 'wait_timeouts', 'peak_rss', 'member_observation_count',
                 'member_transition_observation_count', 'member_native_query_count',
                 'cleanup_member_native_query_count'):
        setattr(observed, name, 0)
    birth_values = list(births or [(12345678, 2), (12345678, 2)])

    def synthetic_birth(self, native_handle, pid, calls):
        if native_handle != 311 or pid != 77 or not birth_values:
            raise AssertionError('Unexpected synthetic held-process birth query')
        birth, code = birth_values.pop(0)
        calls.append(dict(api='CPU_MOCK_BIRTH_EXIT',
            arguments=dict(handle=native_handle, pid=pid), status='RETURNED',
            values=dict(native_create_time_100ns=birth, exit_code=code)))
        return birth, code

    observed._birth_exit = types.MethodType(synthetic_birth, observed)
    state = types.SimpleNamespace(pump=observed, api=api, clock=clock,
        process=process, handle=handle, binding=binding)
    with mock.patch.object(pump_module.time, 'monotonic', side_effect=clock.monotonic):
        yield state


class HeldExitWaitChecks(unittest.TestCase):
    def assert_failed_custody(self, observed):
        receipt = observed.receipt()
        self.assertEqual(receipt['status'], 'FAIL_ORIGINAL_NATIVE_DEBUG_PUMP')
        self.assertIs(receipt['complete'], False)
        self.assertIsNone(receipt['original_held_exit'])
        self.assertEqual(receipt['original_held_exit_attempts'][-1]['status'],
                         'FAIL_ORIGINAL_HELD_PROCESS_EXIT')
        for name in ('scientific_completion', 'model_authority', 'actual_authority',
                     'execution_authorized', 'original_owner_extended',
                     'original_job_created', 'original_job_closed', 'original_popen_closed'):
            self.assertIs(receipt[name], False)
        return receipt['original_held_exit_attempts'][-1]

    def test_cleanup_timeout_then_signal_retains_stale_last_error(self):
        with held_process([(258, 121), (0, 997)]) as state:
            before_cleanup = copy.deepcopy(state.pump.cleanup_descriptor)
            before_monotonic = state.pump.cleanup_wait_deadline
            value = state.pump.observe_original_exit(cleanup=True)
            waits = value['wait_calls']
            self.assertEqual(len(waits), 2)
            self.assertEqual(waits[0]['timeout_ms'], 0)
            self.assertEqual(waits[0]['return_value'], 258)
            self.assertEqual(waits[0]['last_error'], 121)
            self.assertGreater(waits[1]['timeout_ms'], 0)
            self.assertLessEqual(waits[1]['timeout_ms'], 10)
            self.assertEqual(waits[1]['return_value'], 0)
            self.assertEqual(waits[1]['last_error'], 997)
            self.assertIs(value['signaled'], True)
            self.assertEqual(value['native_create_time_100ns'], 12345678)
            self.assertEqual(state.api.calls, [(311, 0), (311, waits[1]['timeout_ms'])])
            self.assertEqual(state.pump.cleanup_descriptor, before_cleanup)
            self.assertEqual(state.pump.cleanup_wait_deadline, before_monotonic)
            for wait in waits:
                self.assertEqual(wait['stage'], 'original_held_popen_exit_cleanup')
                self.assertIs(wait['horizon_extended'], False)
                self.assertIs(wait['requested_timeout_within_original_remaining_budget'], True)
                for point in ('before_budget', 'after_budget'):
                    self.assertEqual(wait[point]['status'], 'PASS_ORIGINAL_REMAINING_HORIZON')
                    self.assertIs(wait[point]['inside_original_qpc_horizon'], True)
                    self.assertIs(wait[point]['inside_original_monotonic_horizon'], True)
            receipt = state.pump.receipt()
            self.assertEqual(receipt['original_held_exit_wait_count'], 2)
            self.assertIs(receipt['complete'], False)
            self.assertIs(receipt['scientific_completion'], False)

    def test_normal_timeout_cannot_start_a_cleanup_wait(self):
        with held_process([(258, 34), (0, 0)], cleanup=False) as state:
            with self.assertRaises(pump_module.DebugPumpError):
                state.pump.observe_original_exit()
            attempt = self.assert_failed_custody(state.pump)
            self.assertEqual(state.api.calls, [(311, 0)])
            self.assertEqual(state.api.replies, [(0, 0)])
            self.assertEqual(attempt['wait_calls'][0]['return_value'], 258)
            self.assertEqual(attempt['wait_calls'][0]['last_error'], 34)
            self.assertEqual(attempt['wait_calls'][0]['stage'], 'original_held_popen_exit_normal')
            self.assertIsNone(state.pump.cleanup_descriptor)
            self.assertIsNone(state.pump.cleanup_wait_deadline)

    def test_each_original_deadline_and_submillisecond_tail_refuse_new_wait(self):
        for edge in ('QPC_ALREADY_EXPIRED', 'MONOTONIC_ALREADY_EXPIRED', 'SUBMILLISECOND'):
            with self.subTest(edge=edge), held_process([(258, 0)]) as state:
                if edge == 'QPC_ALREADY_EXPIRED':
                    state.clock.tick = state.pump.cleanup_descriptor['cleanup_deadline_tick']
                elif edge == 'MONOTONIC_ALREADY_EXPIRED':
                    state.clock.now = state.pump.cleanup_wait_deadline
                else:
                    state.clock.tick = state.pump.cleanup_descriptor['cleanup_deadline_tick'] - 500
                    state.clock.now = state.pump.cleanup_wait_deadline - .0005
                with self.assertRaises(pump_module.DebugPumpError):
                    state.pump.observe_original_exit(cleanup=True)
                attempt = self.assert_failed_custody(state.pump)
                if edge == 'SUBMILLISECOND':
                    self.assertEqual(state.api.calls, [(311, 0)])
                    self.assertEqual(len(attempt['wait_calls']), 1)
                    self.assertEqual(attempt['wait_calls'][0]['before_budget']['maximum_wait_timeout_ms'], 0)
                    self.assertEqual(attempt['wait_calls'][0]['return_value'], 258)
                else:
                    self.assertEqual(state.api.calls, [])
                    self.assertEqual(attempt['wait_calls'], [])
                    check = attempt['budget_checks'][-1]
                    self.assertEqual(check['status'], 'FAIL_ORIGINAL_REMAINING_HORIZON')
                    key = 'inside_original_qpc_horizon' if edge.startswith('QPC') else 'inside_original_monotonic_horizon'
                    self.assertIs(check[key], False)

    def test_failed_and_raised_waits_keep_local_values_and_first_api_cause(self):
        cases = ((0xffffffff, 5, False), (0xffffffff, 5, True),
                 (RuntimeError('CPU_MOCK_WAIT_EXCEPTION'), 823, False),
                 (RuntimeError('CPU_MOCK_WAIT_EXCEPTION_AND_DEADLINE'), 824, True))
        for returned, last_error, late in cases:
            with self.subTest(returned=type(returned).__name__, late=late), held_process([(returned, last_error)]) as state:
                if late:
                    state.api.on_wait = lambda count: setattr(state.clock, 'tick',
                        state.pump.cleanup_descriptor['cleanup_deadline_tick'])
                expected = RuntimeError if isinstance(returned, BaseException) else OSError
                with self.assertRaises(expected) as failed:
                    state.pump.observe_original_exit(cleanup=True)
                attempt = self.assert_failed_custody(state.pump)
                self.assertIs(state.pump.primary, failed.exception)
                wait = attempt['wait_calls'][0]
                self.assertEqual(wait['timeout_ms'], 0)
                self.assertEqual(wait['last_error'], last_error)
                self.assertEqual(state.api.calls, [(311, 0)])
                if isinstance(returned, BaseException):
                    self.assertIs(failed.exception, returned)
                    self.assertEqual(wait['status'], 'RAISED')
                    self.assertIsNone(wait['return_value'])
                    self.assertEqual(wait['exception']['message'], str(returned))
                    self.assertEqual(attempt['calls'][-1]['status'], 'RAISED')
                else:
                    self.assertEqual(wait['status'], 'RETURNED')
                    self.assertEqual(wait['return_value'], 0xffffffff)
                    self.assertEqual(wait['reported_api_failure']['type'], 'OSError')
                    self.assertEqual(attempt['calls'][-1]['last_error'], 5)
                self.assertEqual(state.pump.errors[0]['stage'], 'original_held_popen_wait_call')
                if late:
                    self.assertEqual(wait['after_budget']['status'], 'FAIL_ORIGINAL_REMAINING_HORIZON')
                    self.assertEqual(state.pump.errors[1]['stage'], 'original_held_popen_wait_clock')
                else:
                    self.assertEqual(wait['after_budget']['status'], 'PASS_ORIGINAL_REMAINING_HORIZON')

    def test_signaled_return_after_either_deadline_is_still_failure(self):
        for domain in ('QPC', 'MONOTONIC'):
            with self.subTest(domain=domain), held_process([(0, 45)]) as state:
                if domain == 'QPC':
                    state.api.on_wait = lambda count: setattr(state.clock, 'tick',
                        state.pump.cleanup_descriptor['cleanup_deadline_tick'])
                else:
                    state.api.on_wait = lambda count: setattr(state.clock, 'now', state.pump.cleanup_wait_deadline)
                with self.assertRaises(pump_module.DebugPumpError):
                    state.pump.observe_original_exit(cleanup=True)
                attempt = self.assert_failed_custody(state.pump)
                wait = attempt['wait_calls'][0]
                self.assertEqual(wait['return_value'], 0)
                self.assertEqual(wait['last_error'], 45)
                self.assertEqual(wait['after_budget']['status'], 'FAIL_ORIGINAL_REMAINING_HORIZON')
                self.assertEqual(state.api.calls, [(311, 0)])
                self.assertEqual(state.pump.original_exit_wait_count, 1)

    def test_same_numeric_handle_replacement_and_changed_birth_are_rejected(self):
        for change in ('HANDLE_OBJECT', 'NATIVE_BIRTH'):
            birth_pairs = [(12345678, 2), (12345679, 2)] if change == 'NATIVE_BIRTH' else None
            with self.subTest(change=change), held_process([(0, 0)], births=birth_pairs) as state:
                if change == 'HANDLE_OBJECT':
                    state.api.on_wait = lambda count: setattr(state.process, '_handle', MemoryHandle(311))
                with self.assertRaises(pump_module.DebugPumpError):
                    state.pump.observe_original_exit(cleanup=True)
                attempt = self.assert_failed_custody(state.pump)
                self.assertEqual(state.api.calls, [(311, 0)])
                self.assertEqual(attempt['wait_calls'][0]['return_value'], 0)
                self.assertIs(attempt['signaled'], True)
                if change == 'NATIVE_BIRTH':
                    self.assertEqual(attempt['native_create_time_100ns_after'], 12345679)
                else:
                    self.assertEqual(int(state.process._handle), 311)
                    self.assertNotEqual(id(state.process._handle), state.pump.launch_held_identity['handle_object_id'])

    def test_physical_exit_cannot_clear_prior_failure_and_qpc_cannot_regress(self):
        with held_process([(0, 773)]) as state:
            first = RuntimeError('ORIGINAL_MODEL_INIT_FAILURE')
            state.pump._remember('original_model_init', first)
            value = state.pump.observe_original_exit(cleanup=True)
            receipt = state.pump.receipt()
            self.assertIs(value['signaled'], True)
            self.assertIs(state.pump.primary, first)
            self.assertEqual(receipt['first_failure']['message'], str(first))
            self.assertEqual(receipt['status'], 'FAIL_ORIGINAL_NATIVE_DEBUG_PUMP')
            self.assertIs(receipt['complete'], False)
            self.assertIs(receipt['scientific_completion'], False)
            self.assertIs(receipt['original_held_exit_attempts'][0]['first_failure_preserved'], True)
        with held_process([(0, 0)]) as state:
            state.api.on_wait = lambda count: setattr(state.clock, 'tick', state.pump.last_tick - 1)
            with self.assertRaises(pump_module.DebugPumpError):
                state.pump.observe_original_exit(cleanup=True)
            attempt = self.assert_failed_custody(state.pump)
            check = attempt['wait_calls'][0]['after_budget']
            self.assertEqual(check['status'], 'FAIL_ORIGINAL_REMAINING_HORIZON')
            self.assertIs(check['tick_nonregressing'], False)
            self.assertLess(check['original_sample']['tick'], check['last_tick_before'])

    def test_wait_call_cap_survives_prior_attempts_without_reset(self):
        for used in (256, 255):
            with self.subTest(prior_calls=used), held_process([(258, 0), (0, 0)]) as state:
                state.pump.original_exit_wait_count = used
                with self.assertRaises(pump_module.DebugPumpError):
                    state.pump.observe_original_exit(cleanup=True)
                attempt = self.assert_failed_custody(state.pump)
                self.assertEqual(state.pump.original_exit_wait_count, 256)
                expected = [] if used == 256 else [(311, 0)]
                self.assertEqual(state.api.calls, expected)
                self.assertEqual(len(attempt['wait_calls']), len(expected))
                self.assertEqual(state.pump.receipt()['original_held_exit_wait_call_cap'], 256)
                self.assertIn('Fixed held-process wait call cap', attempt['failure']['message'])


if __name__ == '__main__':
    unittest.main()
