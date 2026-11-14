"""CPU-only fake-clock controls. Native QPC/Jobs/targets/models are never run."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'assets/development_sampling_owned_clock_v1.py'
SPEC = importlib.util.spec_from_file_location('_e181_owned_qpc_cpu_controls', SOURCE)
clock = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(clock)

HOST = 'a'*64
BOOT = '00000000-0000-0000-0000-000000000001'
NONCE = 'b'*32


def sample(tick=1000, frequency=1000):
    return dict(backend=clock.BACKEND, host_id=HOST, boot_id=BOOT, frequency_hz=frequency, tick=tick)


def descriptor(wall=2, frequency=1000, start=1000):
    return clock.make_descriptor(sample(start, frequency), owner_nonce=NONCE, owner_pid=123,
        owner_create_time=1234.5, wall_seconds=wall)


class FakeClock:
    def __init__(self, *, tick=1000, frequency=1000, wall=2, stop=False):
        self.tick = tick
        self.frequency = frequency
        self.stopped = stop
        self.reads = 0
        self.stop_reads = 0
        self.delays = []
        self.guard = clock.Guard(descriptor(wall, frequency, tick), sample_reader=self.read,
            owned_stop_reader=self.stop)

    def read(self):
        self.reads += 1
        return sample(self.tick, self.frequency)

    def stop(self):
        self.stop_reads += 1
        return self.stopped

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.tick += round(seconds*self.frequency)


class ImportControls(unittest.TestCase):
    def test_default_import_and_constructor_no_native_file_process_io(self):
        raw = SOURCE.read_bytes()
        namespaces = {name: object() for name in ('utils', 'models', 'datasets')}
        with mock.patch.dict(sys.modules, namespaces), mock.patch('builtins.open', side_effect=AssertionError('file IO')):
            before = {name: sys.modules[name] for name in namespaces}
            namespace = {'__name__': '_isolated_no_io_qpc'}
            exec(compile(raw, str(SOURCE), 'exec'), namespace)
            native = namespace['NativeQPC']()
            self.assertIsNone(native._api)
            self.assertEqual(before, {name: sys.modules[name] for name in namespaces})
            self.assertNotIn('torch', namespace)

    def test_explicit_fake_native_keeps_fresh_package_names_absent(self):
        with mock.patch.dict(sys.modules):
            for name in ('utils', 'models', 'datasets'): sys.modules.pop(name, None)
            api = {'counter': lambda: 1, 'frequency': lambda: 1000, 'identity': lambda: (HOST, BOOT)}
            with mock.patch.object(clock, '_load_native_api', return_value=api): clock.NativeQPC().sample()
            for name in ('utils', 'models', 'datasets'): self.assertNotIn(name, sys.modules)

    def test_explicit_fake_native_preserves_existing_namespace_objects(self):
        objects = {name: object() for name in ('utils', 'models', 'datasets')}
        api = {'counter': lambda: 1, 'frequency': lambda: 1000, 'identity': lambda: (HOST, BOOT)}
        with mock.patch.dict(sys.modules, objects), mock.patch.object(clock, '_load_native_api', return_value=api):
            clock.NativeQPC().sample()
            for name in objects: self.assertIs(sys.modules[name], objects[name])


class ShapeControls(unittest.TestCase):
    def test_strict_sample_closed_shape_and_types(self):
        clock.validate_sample(sample())
        for key, value in [('extra', 1), ('frequency_hz', True), ('frequency_hz', 0), ('frequency_hz', -1),
                ('frequency_hz', 1.0), ('tick', True), ('tick', -1), ('tick', 1.0), ('tick', 1 << 63),
                ('backend', 'python_perf_counter'), ('host_id', 'A'*64), ('boot_id', 'invalid')]:
            value_dict = sample(); value_dict[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(clock.OwnedClockError): clock.validate_sample(value_dict)
        for key in clock.SAMPLE_KEYS:
            value = sample(); del value[key]
            with self.assertRaises(clock.OwnedClockError): clock.validate_sample(value)

    def test_strict_descriptor_closed_shape_and_owner_types(self):
        for key, value in [('extra', 1), ('schema', 'old_monotonic'), ('owner_nonce', 'c'*31), ('owner_pid', True),
                ('owner_pid', 0), ('owner_create_time', 1234), ('owner_create_time', True),
                ('owner_create_time', float('nan')), ('owner_create_time', float('inf')), ('owner_create_time', 0.0),
                ('wall_seconds', True), ('wall_seconds', 2.0), ('wall_seconds', 0), ('wall_seconds', 901)]:
            value_dict = descriptor(); value_dict[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(clock.OwnedClockError): clock.validate_descriptor(value_dict)
        for key in clock.DESCRIPTOR_KEYS:
            value = descriptor(); del value[key]
            with self.assertRaises(clock.OwnedClockError): clock.validate_descriptor(value)

    def test_deadline_exact_and_overflow_reject(self):
        value = descriptor(); value['owner_deadline_tick'] += 1
        with self.assertRaises(clock.OwnedClockError): clock.validate_descriptor(value)
        with self.assertRaises(clock.OwnedClockError): descriptor(start=clock.MAX_TICK - 1)
        with self.assertRaises(clock.OwnedClockError): descriptor(frequency=clock.MAX_TICK)

    def test_descriptor_original_two_and_ninehundred_budgets(self):
        for wall in (2, 60, 900):
            value = descriptor(wall)
            self.assertEqual(value['owner_deadline_tick'], 1000 + wall*1000)

    def test_current_domain_host_boot_backend_frequency_mismatch_reject(self):
        for key, value in [('host_id', 'b'*64), ('boot_id', '00000000-0000-0000-0000-000000000002'),
                ('backend', 'other'), ('frequency_hz', 2000)]:
            observation = sample(); observation[key] = value
            with self.subTest(key=key), self.assertRaises(clock.OwnedClockError): clock.require_domain(descriptor(), observation)

    def test_owner_exact_nonce_pid_and_birth_join(self):
        value = descriptor()
        self.assertIs(clock.require_owner(value, owner_nonce=NONCE, owner_pid=123, owner_create_time=1234.5), value)
        for nonce, pid, birth in [('c'*32, 123, 1234.5), (NONCE, 124, 1234.5), (NONCE, 123, 1234.6),
                (NONCE, True, 1234.5), (NONCE, 123, 1234)]:
            with self.assertRaises(clock.OwnedClockError): clock.require_owner(value,
                owner_nonce=nonce, owner_pid=pid, owner_create_time=birth)

    def test_two_exact_integer_wall_boundaries_and_overshoot(self):
        for elapsed, admit in [(2000, True), (2010, True), (2015, False), (1999, False), (2011, False)]:
            if admit:
                result = clock.validate_wall_stop(descriptor(), sample(1000 + elapsed))
                self.assertEqual(result['delta_ticks'], elapsed)
            else:
                with self.assertRaises(clock.OwnedClockError): clock.validate_wall_stop(descriptor(), sample(1000 + elapsed))

    def test_nondecimal_frequency_exact_rational_boundaries(self):
        value = descriptor(frequency=3)
        self.assertEqual(clock.validate_wall_stop(value, sample(1006, 3))['delta_ticks'], 6)
        with self.assertRaises(clock.OwnedClockError): clock.validate_wall_stop(value, sample(1007, 3))

    def test_wall_stop_wrong_budget_or_counter_before_start_reject(self):
        with self.assertRaises(clock.OwnedClockError): clock.validate_wall_stop(descriptor(900), sample(3000))
        with self.assertRaises(clock.OwnedClockError): clock.require_domain(descriptor(), sample(999))

    def test_native_boot_decode_opaque_layout_bounds(self):
        boot = 116444736000000123
        raw = boot.to_bytes(8, 'little', signed=True) + (boot + 100).to_bytes(8, 'little', signed=True) + bytes(32)
        self.assertEqual(clock.decode_boot_filetime(raw, status=0, returned_bytes=48), boot)
        for status, size, data in [(True, 48, raw), (1, 48, raw), (0, True, raw), (0, 47, raw), (0, 48, raw[:-1])]:
            with self.assertRaises(clock.OwnedClockError): clock.decode_boot_filetime(data, status=status, returned_bytes=size)
        for b, current in [(116444736000000000, boot), (boot + 200, boot), (-1, boot)]:
            invalid = b.to_bytes(8, 'little', signed=True) + current.to_bytes(8, 'little', signed=True) + bytes(32)
            with self.assertRaises(clock.OwnedClockError): clock.decode_boot_filetime(invalid, status=0, returned_bytes=48)

    def test_target_machine_boot_identity_exact_algorithm(self):
        import hashlib
        import uuid
        machine = '12345678-1234-1234-1234-123456789abc'
        boot = 116444736000000123
        host, identity = clock.identity_from_machine_boot(machine, boot)
        self.assertEqual(host, hashlib.sha256(('win32:' + machine).encode('ascii')).hexdigest())
        self.assertEqual(identity, str(uuid.uuid5(uuid.NAMESPACE_OID, machine + ':bootfiletime100ns:' + str(boot))))
        for bad in (True, 1, machine.upper(), 'bad'):
            with self.assertRaises(clock.OwnedClockError): clock.identity_from_machine_boot(bad, boot)


class NativeMockControls(unittest.TestCase):
    def api(self, *, counters=(1,1), frequencies=(1000,1000), identities=((HOST,BOOT),(HOST,BOOT))):
        return {'counter': mock.Mock(side_effect=counters), 'frequency': mock.Mock(side_effect=frequencies),
            'identity': mock.Mock(side_effect=identities)}

    def test_native_sample_strict_calls_and_lazy_loading(self):
        api = self.api(counters=(1,1,2,2), frequencies=(1000,)*4, identities=((HOST,BOOT),)*4)
        with mock.patch.object(clock, '_load_native_api', return_value=api) as loader:
            native = clock.NativeQPC(); loader.assert_not_called()
            self.assertEqual(native.sample()['tick'], 1); self.assertEqual(native.sample()['tick'], 2)
            loader.assert_called_once(); self.assertEqual(api['identity'].call_count, 4)
            self.assertEqual(api['frequency'].call_count, 4)
            self.assertEqual(api['counter'].call_count, 4)

    def test_invalid_native_frequency_counter_and_shape_reject(self):
        for frequency in (True, 0, -1, 1.0, 1 << 63):
            with mock.patch.object(clock, '_load_native_api', return_value=self.api(frequencies=(frequency, frequency))), \
                    self.assertRaises(clock.OwnedClockError): clock.NativeQPC().sample()
        for tick in (True, -1, 1.0, 1 << 63):
            with mock.patch.object(clock, '_load_native_api', return_value=self.api(counters=(tick,))), \
                    self.assertRaises(clock.OwnedClockError): clock.NativeQPC().sample()
        with mock.patch.object(clock, '_load_native_api', return_value={}):
            with self.assertRaises(clock.OwnedClockError): clock.NativeQPC().sample()

    def test_same_sample_identity_and_frequency_drift_reject(self):
        cases = [self.api(frequencies=(1000, 1001)), self.api(identities=((HOST,BOOT),('b'*64,BOOT)))]
        for api in cases:
            with mock.patch.object(clock, '_load_native_api', return_value=api), self.assertRaises(clock.OwnedClockError):
                clock.NativeQPC().sample()

    def test_later_sample_boot_frequency_regression_reject(self):
        cases = [self.api(counters=(10,10,9,9), frequencies=(1000,)*4, identities=((HOST,BOOT),)*4),
            self.api(counters=(10,10,11,11), frequencies=(1000,1000,1001,1001), identities=((HOST,BOOT),)*4),
            self.api(counters=(10,10,11,11), frequencies=(1000,)*4, identities=((HOST,BOOT),)*2+(('b'*64,BOOT),)*2)]
        for api in cases:
            with mock.patch.object(clock, '_load_native_api', return_value=api):
                native = clock.NativeQPC(); native.sample()
                with self.assertRaises(clock.OwnedClockError): native.sample()

    def test_native_loader_interrupt_preserves_type_entered_facts(self):
        for error in (KeyboardInterrupt(), SystemExit(7), OSError('native link failure')):
            with mock.patch.object(clock, '_load_native_api', side_effect=error), self.assertRaises(type(error)) as caught:
                clock.NativeQPC().sample()
            self.assertEqual(caught.exception.owned_clock_receipt['loader'], 'ENTERED')
            self.assertEqual(caught.exception.owned_clock_receipt['calls'], [])

    def test_native_api_interrupt_after_return_retains_prior_results(self):
        for error in (KeyboardInterrupt(), SystemExit(8), OSError('native query failed')):
            api = self.api(frequencies=(1000,error))
            with mock.patch.object(clock, '_load_native_api', return_value=api), self.assertRaises(type(error)) as caught:
                clock.NativeQPC().sample()
            rows = caught.exception.owned_clock_receipt['calls']
            self.assertEqual(rows[2]['status'], 'RETURNED'); self.assertEqual(rows[2]['value'], 1)
            self.assertEqual(rows[3]['status'], 'ENTERED')

    def test_native_bool_success_types_fail_closed(self):
        self.assertEqual(clock.checked_native_integer(1, 7, label='fake QPC'), 7)
        for status, value in [(0,7),(True,7),(1.0,7),(-1,7),(1,True),(1,-1),(1,1 << 63)]:
            with self.assertRaises(clock.OwnedClockError): clock.checked_native_integer(status,value,label='fake QPC')

    def test_final_counter_includes_validation_work_and_has_immutable_receipt_copy(self):
        api = self.api(counters=(1000, 1015))
        with mock.patch.object(clock, '_load_native_api', return_value=api):
            native = clock.NativeQPC(); result = native.sample()
        self.assertEqual(result['tick'], 1015)
        self.assertEqual([row['api'] for row in native.last_receipt['calls']],
            ['identity_before','frequency_before','counter_before_validation','frequency_after',
             'identity_after','counter_after_validation'])
        copy = native.last_receipt; copy['calls'][0]['status'] = 'CHANGED'
        self.assertEqual(native.last_receipt['calls'][0]['status'], 'RETURNED')

    def test_final_counter_cancel_and_regression_preserve_prior_native_facts(self):
        for final in (999, KeyboardInterrupt(), SystemExit(4)):
            api = self.api(counters=(1000,final))
            with mock.patch.object(clock, '_load_native_api', return_value=api), \
                    self.assertRaises(type(final) if isinstance(final, BaseException) else clock.OwnedClockError) as caught:
                clock.NativeQPC().sample()
            rows = caught.exception.owned_clock_native_receipt['calls']
            self.assertEqual(rows[2]['value'],1000); self.assertEqual(rows[-1]['api'],'counter_after_validation')
            self.assertEqual(rows[-1]['status'],'ENTERED' if isinstance(final,BaseException) else 'RETURNED')


class GuardControls(unittest.TestCase):
    def test_guard_immutable_descriptor_snapshot_and_property_copy(self):
        value = descriptor(); state = FakeClock()
        guard = clock.Guard(value, sample_reader=state.read, owned_stop_reader=state.stop)
        value['owner_deadline_tick'] = 999999
        copy = guard.descriptor; copy['owner_deadline_tick'] = 999999
        self.assertEqual(guard.descriptor['owner_deadline_tick'], 3000)

    def test_exact_deadline_prevents_forward_and_original900_reset(self):
        state = FakeClock(wall=900); state.tick = 901000; operation = mock.Mock()
        with self.assertRaises(clock.OwnedClockError): state.guard.guarded_action('forward', operation)
        operation.assert_not_called()
        self.assertEqual(state.guard.descriptor['owner_deadline_tick'], 901000)

    def test_utc_change_is_unused_by_raw_clock(self):
        state = FakeClock(wall=900)
        with mock.patch('time.time', side_effect=[1e50, -1e50]) as utc:
            state.guard.check(); state.tick += 1; state.guard.check()
        utc.assert_not_called(); self.assertEqual(state.guard.descriptor['owner_deadline_tick'], 901000)

    def test_utc_ttl_expiration_rejects_while_raw900_budget_remains(self):
        state = FakeClock(wall=900); state.guard.check()
        self.assertTrue(clock.validate_utc_freshness(issued_epoch=100,expires_epoch=400,now_epoch=399.9))
        for now in (400,401,99,True,float('nan'),float('inf')):
            with self.assertRaises(clock.OwnedClockError):
                clock.validate_utc_freshness(issued_epoch=100,expires_epoch=400,now_epoch=now)
        with self.assertRaises(clock.OwnedClockError):
            clock.validate_utc_freshness(issued_epoch=100,expires_epoch=401,now_epoch=101)
        self.assertEqual(state.guard.descriptor['owner_deadline_tick'],901000)

    def test_stop_before_action_and_nonbool_refuse(self):
        for stopped in (True, 1, None, 'false'):
            state = FakeClock(stop=stopped); operation = mock.Mock()
            with self.assertRaises(clock.OwnedClockError): state.guard.guarded_action('forward', operation)
            operation.assert_not_called()

    def test_stop_after_action_keeps_returned_io_fact(self):
        state = FakeClock()
        def operation(): state.stopped = True
        with self.assertRaises(clock.OwnedClockError) as caught: state.guard.guarded_action('publish', operation)
        self.assertEqual(caught.exception.owned_clock_receipt['events'][0]['status'], 'RETURNED')
        self.assertEqual(state.stop_reads, 2)

    def test_stop_reader_overruns_original_deadline_reject(self):
        state = FakeClock()
        def stop(): state.tick = 3000; return False
        state.guard = clock.Guard(descriptor(), sample_reader=state.read, owned_stop_reader=stop)
        with self.assertRaises(clock.OwnedClockError): state.guard.check()
        self.assertEqual(state.guard.events[0]['after']['tick'], 3000)

    def test_clock_stop_action_interrupt_type_and_entered_facts(self):
        for mode in ('clock', 'stop', 'action'):
            for kind in (KeyboardInterrupt, SystemExit):
                state = FakeClock()
                def cancel(): raise kind()
                guard = clock.Guard(descriptor(), sample_reader=cancel if mode == 'clock' else state.read,
                    owned_stop_reader=cancel if mode == 'stop' else state.stop)
                with self.assertRaises(kind) as caught: guard.guarded_action('operation', cancel if mode == 'action' else lambda: None)
                events = caught.exception.owned_clock_receipt['events']
                self.assertEqual(events[0]['status'], 'INTERRUPTED' if mode == 'action' else 'NOT_ENTERED')
                self.assertEqual(caught.exception.owned_clock_receipt['automatic_task_retries'], 0)

    def test_post_success_clock_interrupt_preserves_returned_action(self):
        state = FakeClock(); calls = []
        def read():
            calls.append(1)
            if len(calls) == 3: raise SystemExit(9)
            return state.read()
        guard = clock.Guard(descriptor(), sample_reader=read, owned_stop_reader=state.stop)
        with self.assertRaises(SystemExit) as caught: guard.guarded_action('io', lambda: None)
        self.assertEqual(caught.exception.code, 9); self.assertEqual(guard.events[0]['status'], 'RETURNED')

    def test_guard_sample_regression_and_identity_drift_reject(self):
        state = FakeClock(); state.guard.check(); state.tick -= 1
        with self.assertRaises(clock.OwnedClockError): state.guard.check()
        state = FakeClock(); state.guard.check(); state.frequency += 1
        with self.assertRaises(clock.OwnedClockError): state.guard.check()

    def test_native_api_cancel_inside_guard_preserves_native_and_guard_receipts(self):
        api = NativeMockControls().api(frequencies=(1000,KeyboardInterrupt()))
        with mock.patch.object(clock,'_load_native_api',return_value=api):
            native = clock.NativeQPC()
            guard = clock.Guard(descriptor(), sample_reader=native.sample, owned_stop_reader=lambda:False)
            with self.assertRaises(KeyboardInterrupt) as caught: guard.check()
        self.assertEqual(caught.exception.owned_clock_native_receipt['calls'][2]['value'],1)
        self.assertEqual(caught.exception.owned_clock_receipt['native_api_receipt']['calls'][3]['status'],'ENTERED')

    def test_mutated_returned_sample_cannot_change_prior_observation(self):
        observation = sample()
        guard = clock.Guard(descriptor(),sample_reader=lambda:observation,owned_stop_reader=lambda:False)
        guard.check(); observation['tick'] = 9999
        self.assertEqual(guard.events[0]['before']['tick'],1000)
        self.assertEqual(guard.events[0]['after']['tick'],1000)

    def test_fixed_metadata_waits_original_deadline_and_direct_stop(self):
        state = FakeClock()
        for milliseconds in (5, 10, 20, 40): state.guard.wait_ms(milliseconds, sleep=state.sleep)
        self.assertEqual(state.delays, [.005, .01, .02, .04]); self.assertEqual(state.stop_reads, 8)
        self.assertEqual(state.guard.descriptor['owner_deadline_tick'], 3000)

    def test_wait_equal_or_beyond_remaining_refuses_sleep(self):
        for tick in (2995,2996,3000):
            state = FakeClock(); state.tick = tick; sleep = mock.Mock()
            with self.assertRaises(clock.OwnedClockError): state.guard.wait_ms(5, sleep=sleep)
            sleep.assert_not_called()

    def test_wait_stop_after_sleep_before_next_io(self):
        state = FakeClock()
        def sleep(seconds): state.sleep(seconds); state.stopped = True
        with self.assertRaises(clock.OwnedClockError): state.guard.wait_ms(5, sleep=sleep)
        row = state.guard.events[0]
        self.assertEqual(row['status'], 'RETURNED'); self.assertEqual(state.delays, [.005])

    def test_wait_interruption_preserves_type_requested_state(self):
        for kind in (KeyboardInterrupt, SystemExit):
            state = FakeClock()
            def sleep(seconds): raise kind()
            with self.assertRaises(kind) as caught: state.guard.wait_ms(5, sleep=sleep)
            self.assertEqual(caught.exception.owned_clock_receipt['events'][0]['status'], 'INTERRUPTED')
            self.assertEqual(state.guard.events[0]['requested_milliseconds'], 5)

    def test_wait_scheduler_overshoot_retained_not_clipped(self):
        state = FakeClock()
        def sleep(seconds): state.tick = 3015
        with self.assertRaises(clock.OwnedClockError) as caught: state.guard.wait_ms(5, sleep=sleep)
        observations = [row.get('before') for row in caught.exception.owned_clock_receipt['events'] if row.get('before')]
        self.assertEqual(observations[-1]['tick'], 3015)


class PollCleanupControls(unittest.TestCase):
    def test_one_poll_records_work_and_requested_observed_wake(self):
        state = FakeClock()
        def poll(): state.tick += 3; return 'running'
        self.assertEqual(state.guard.poll_once(poll, sleep=state.sleep), 'running')
        row = state.guard.events[0]
        self.assertEqual(row['poll_work_ticks'], 3); self.assertEqual(row['observed_wake_tick'], 1013)
        self.assertEqual(row['intended_wake_tick_ceiling'], 1013); self.assertEqual(state.delays, [.01])

    def test_poll_request_never_exceeds_remaining_deadline(self):
        state = FakeClock(); state.tick = 2997
        with self.assertRaises(clock.OwnedClockError): state.guard.poll_once(lambda: None, sleep=state.sleep)
        self.assertEqual(state.delays, [.003]); self.assertEqual(state.guard.events[0]['wait_state'], 'RETURNED')

    def test_poll_work_overshoot_cannot_sleep_or_admit(self):
        state = FakeClock(); sleep = mock.Mock()
        def poll(): state.tick = 3015
        with self.assertRaises(clock.OwnedClockError): state.guard.poll_once(poll, sleep=sleep)
        sleep.assert_not_called(); self.assertEqual(state.guard.events[0]['status'], 'RETURNED')

    def test_poll_sleep_cancel_preserves_entered_wait(self):
        state = FakeClock()
        def sleep(seconds): raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt) as caught: state.guard.poll_once(lambda: None, sleep=sleep)
        self.assertEqual(caught.exception.owned_clock_receipt['events'][0]['wait_state'], 'ENTERED')

    def test_cleanup_deadline_stop_plus_two_seconds_never_reset(self):
        value = clock.make_cleanup_descriptor(descriptor(), sample(3015))
        self.assertEqual(value['cleanup_deadline_tick'], 5015)
        self.assertEqual(clock.check_cleanup(value, sample(5014)), 1)
        with self.assertRaises(clock.OwnedClockError): clock.check_cleanup(value, sample(5015))
        changed = dict(value); changed['cleanup_deadline_tick'] += 1
        with self.assertRaises(clock.OwnedClockError): clock.validate_cleanup_descriptor(changed)

    def test_cleanup_strict_schema_domain_and_overflow(self):
        value = clock.make_cleanup_descriptor(descriptor(), sample(3000))
        for key, replacement in [('extra', 1), ('schema', 'old'), ('cleanup_grace_seconds', True),
                ('stop_tick', True), ('cleanup_deadline_tick', 5000.0)]:
            changed = dict(value); changed[key] = replacement
            with self.assertRaises(clock.OwnedClockError): clock.validate_cleanup_descriptor(changed)
        with self.assertRaises(clock.OwnedClockError): clock.check_cleanup(value, sample(2999))
        with self.assertRaises(clock.OwnedClockError): clock.make_cleanup_descriptor(descriptor(), sample(clock.MAX_TICK))

    def test_cleanup_guard_freezes_stop_and_deadline_input_and_property(self):
        state = FakeClock(); state.tick = 3015
        value = clock.make_cleanup_descriptor(descriptor(), sample(3015))
        cleanup = clock.CleanupGuard(value,sample_reader=state.read)
        value['stop_tick'] = 9999; value['cleanup_deadline_tick'] = 11999
        altered = cleanup.descriptor; altered['descriptor']['owner_deadline_tick'] = 999999
        self.assertEqual(cleanup.descriptor['cleanup_deadline_tick'],5015)
        self.assertEqual(cleanup.check(),2000)
        state.tick = 5015
        with self.assertRaises(clock.OwnedClockError): cleanup.check()


class SameIOControls(unittest.TestCase):
    def error(self, code):
        error = PermissionError(13, 'same metadata lock'); error.winerror = code; return error

    def test_each_windows_retry_error_fifth_success_exact_waits(self):
        for code in (5,32,33):
            state = FakeClock(); operation = mock.Mock(side_effect=[self.error(code)]*4 + [None])
            receipt = state.guard.retry_same_metadata_io(operation, sleep=state.sleep, windows=True)
            self.assertEqual(operation.call_count, 5); self.assertEqual(state.delays, [.005,.01,.02,.04])
            self.assertEqual(receipt['same_io_retries'], 4); self.assertEqual(receipt['descriptor']['owner_deadline_tick'], 3000)

    def test_persistent_five_calls_preserves_original_oserror(self):
        state = FakeClock(); error = self.error(32); operation = mock.Mock(side_effect=error)
        with self.assertRaises(PermissionError) as caught: state.guard.retry_same_metadata_io(operation,
            sleep=state.sleep, windows=True)
        self.assertIs(caught.exception, error); self.assertEqual(operation.call_count, 5)
        self.assertEqual(len(error.owned_clock_io_receipt['attempts']), 5)

    def test_nonwindows_other_code_bool_no_winerror_once_only(self):
        for windows, code in [(False,32), (True,2), (True,True), (True,None)]:
            state = FakeClock(); operation = mock.Mock(side_effect=self.error(code))
            with self.assertRaises(PermissionError): state.guard.retry_same_metadata_io(operation,
                sleep=state.sleep, windows=windows)
            self.assertEqual(operation.call_count, 1); self.assertEqual(state.delays, [])

    def test_stop_after_first_io_prevents_retry_and_retains_error(self):
        state = FakeClock()
        def io(): state.stopped = True; raise self.error(5)
        with self.assertRaises(clock.OwnedClockError) as caught: state.guard.retry_same_metadata_io(io,
            sleep=state.sleep, windows=True)
        self.assertEqual(caught.exception.owned_clock_io_receipt['attempts'][0]['status'], 'OS_ERROR')
        self.assertEqual(caught.exception.owned_clock_io_receipt['attempts'][0]['winerror'], 5)
        self.assertEqual(state.delays, [])

    def test_clock_interrupt_after_io_error_retains_native_error_fields(self):
        state = FakeClock(); reads = []
        def read():
            reads.append(1)
            if len(reads) == 3: raise KeyboardInterrupt()
            return state.read()
        guard = clock.Guard(descriptor(), sample_reader=read, owned_stop_reader=state.stop)
        with self.assertRaises(KeyboardInterrupt) as caught: guard.retry_same_metadata_io(
            mock.Mock(side_effect=self.error(33)), sleep=state.sleep, windows=True)
        row = caught.exception.owned_clock_io_receipt['attempts'][0]
        self.assertEqual(row['status'], 'OS_ERROR'); self.assertEqual(row['winerror'], 33)

    def test_success_io_postclock_cancel_keeps_returned_fact(self):
        state = FakeClock(); reads = []
        def read():
            reads.append(1)
            if len(reads) == 3: raise SystemExit(11)
            return state.read()
        guard = clock.Guard(descriptor(), sample_reader=read, owned_stop_reader=state.stop)
        with self.assertRaises(SystemExit) as caught: guard.retry_same_metadata_io(lambda: None,
            sleep=state.sleep, windows=True)
        self.assertEqual(caught.exception.code, 11)
        self.assertEqual(caught.exception.owned_clock_io_receipt['attempts'][0]['status'], 'RETURNED')

    def test_metadata_wait_cannot_renew_expired_original900(self):
        state = FakeClock(wall=900); state.tick = 900997; operation = mock.Mock(side_effect=self.error(5))
        with self.assertRaises(clock.OwnedClockError): state.guard.retry_same_metadata_io(operation,
            sleep=state.sleep, windows=True)
        self.assertEqual(operation.call_count, 1); self.assertEqual(state.delays, [])
        self.assertEqual(state.guard.descriptor['owner_deadline_tick'], 901000)

    def test_metadata_operation_and_wait_cancel_no_task_retry(self):
        for where in ('operation', 'sleep'):
            state = FakeClock(); calls = []
            def operation():
                calls.append(1)
                if where == 'operation': raise KeyboardInterrupt()
                raise self.error(32)
            def sleep(seconds): raise SystemExit(12)
            with self.assertRaises(KeyboardInterrupt if where == 'operation' else SystemExit) as caught:
                state.guard.retry_same_metadata_io(operation, sleep=sleep, windows=True)
            self.assertEqual(len(calls), 1); self.assertEqual(caught.exception.owned_clock_io_receipt['automatic_task_retries'], 0)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps(dict(schema='development_sampling_owned_clock_cpu_controls_v1',
        status='PASS_FAKE_QPC_CPU_CONTROLS' if result.wasSuccessful() else 'FAIL_FAKE_QPC_CPU_CONTROLS',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        native_qpc_calls=0, native_jobs=0, actual_model_calls=0, cuda_calls=0, gpu_queries=0,
        process_launches_by_tests=0, arrays_decoded=False, checkpoint_read=False,
        production_integrated=False, training_authorized=False), sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
