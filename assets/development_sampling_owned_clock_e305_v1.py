"""Raw Windows QPC ownership clock; importing or constructing performs no I/O.

This CPU component is not wired into any existing production producer. Explicit
native samples use a common OS counter domain and current host/boot identity;
no Python clock offset, UTC subtraction, fallback, deadline reset or retry of a
task/model is supported. Integer checks precede display-only conversion.
"""
import math
import re

BACKEND = 'WINDOWS_QPC_RAW_V1'
SCHEMA = 'development_sampling_owned_qpc_clock_e305_1800_v1'
CLEANUP_SCHEMA = 'development_sampling_owned_qpc_cleanup_e305_1800_v1'
BOOT_POLICY = 'NT_SYSTEM_TIMEOFDAY_48B_EXACT_BOOTTIME_FILETIME100NS_V1'
MAX_TICK = (1 << 63)-1
SAMPLE_KEYS = ('backend', 'host_id', 'boot_id', 'frequency_hz', 'tick')
DESCRIPTOR_KEYS = ('schema', 'backend', 'host_id', 'boot_id', 'frequency_hz',
    'owner_nonce', 'owner_pid', 'owner_create_time', 'owner_start_tick',
    'owner_deadline_tick', 'wall_seconds')
CLEANUP_KEYS = ('schema', 'descriptor', 'stop_tick', 'cleanup_deadline_tick', 'cleanup_grace_seconds')
UUID_PATTERN = '[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
RETRY_ERRORS = frozenset((5, 32, 33))
RETRY_WAITS_MS = (5, 10, 20, 40)


class OwnedClockError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise OwnedClockError(message)


def integer(value, minimum=0, maximum=MAX_TICK):
    require(type(value) is int and minimum <= value <= maximum, 'Exact bounded integer required')
    return value


def _keys(value, names):
    require(type(value) is dict and set(value) == set(names), 'Closed dictionary fields required')


def validate_sample(value):
    _keys(value, SAMPLE_KEYS)
    require(type(value['backend']) is str and value['backend'] == BACKEND, 'Raw native QPC backend required')
    require(type(value['host_id']) is str and re.fullmatch('[0-9a-f]{64}', value['host_id']) is not None,
        'Hashed current host identity required')
    require(type(value['boot_id']) is str and re.fullmatch(UUID_PATTERN, value['boot_id']) is not None,
        'Canonical current boot UUID required')
    integer(value['frequency_hz'], 1)
    integer(value['tick'])
    return value


def validate_descriptor(value):
    _keys(value, DESCRIPTOR_KEYS)
    require(value['schema'] == SCHEMA and type(value['schema']) is str, 'New raw QPC schema required')
    validate_sample({name: value[name] for name in ('backend', 'host_id', 'boot_id', 'frequency_hz')}
        | {'tick': value['owner_start_tick']})
    require(type(value['owner_nonce']) is str and re.fullmatch('[0-9a-f]{32}', value['owner_nonce']) is not None,
        'Exact owned nonce required')
    integer(value['owner_pid'], 1, (1 << 31)-1)
    require(type(value['owner_create_time']) is float and math.isfinite(value['owner_create_time'])
        and value['owner_create_time'] > 0, 'Exact finite process birth float required')
    integer(value['wall_seconds'], 1, 1800)
    expected = value['owner_start_tick'] + value['wall_seconds'] * value['frequency_hz']
    integer(expected)
    integer(value['owner_deadline_tick'])
    require(value['owner_deadline_tick'] == expected, 'Immutable original integer deadline required')
    return value


def make_descriptor(start_sample, *, owner_nonce, owner_pid, owner_create_time, wall_seconds):
    validate_sample(start_sample)
    # Reject wrong-typed multiplication operands before allocating/calculating.
    integer(wall_seconds, 1, 1800)
    value = dict(schema=SCHEMA, **{name: start_sample[name]
        for name in ('backend', 'host_id', 'boot_id', 'frequency_hz')}, owner_nonce=owner_nonce,
        owner_pid=owner_pid, owner_create_time=owner_create_time, owner_start_tick=start_sample['tick'],
        owner_deadline_tick=start_sample['tick'] + wall_seconds * start_sample['frequency_hz'],
        wall_seconds=wall_seconds)
    return validate_descriptor(value)


def require_domain(descriptor, sample):
    validate_descriptor(descriptor)
    validate_sample(sample)
    require(all(descriptor[name] == sample[name]
        for name in ('backend', 'host_id', 'boot_id', 'frequency_hz')), 'Current QPC host/boot/frequency drift')
    require(sample['tick'] >= descriptor['owner_start_tick'], 'Raw counter moved before original owner start')
    return sample['tick']


def require_owner(descriptor, *, owner_nonce, owner_pid, owner_create_time):
    validate_descriptor(descriptor)
    require(type(owner_nonce) is str and type(owner_pid) is int and type(owner_create_time) is float,
        'Exact owner join types required')
    require((owner_nonce, owner_pid, owner_create_time) ==
        (descriptor['owner_nonce'], descriptor['owner_pid'], descriptor['owner_create_time']),
        'Current owner nonce/PID/birth differs')
    return descriptor


def validate_utc_freshness(*, issued_epoch, expires_epoch, now_epoch):
    """Independent unchanged UTC TTL; never combined with the raw QPC domain."""
    integer(issued_epoch, 0, (1 << 53)-1)
    integer(expires_epoch, 0, (1 << 53)-1)
    require(0 < expires_epoch-issued_epoch <= 300, 'Original at-most-300-second UTC TTL required')
    require(type(now_epoch) in (int, float) and math.isfinite(now_epoch), 'Typed finite current UTC observation required')
    require(issued_epoch <= now_epoch < expires_epoch, 'UTC evidence not yet issued or expired')
    return True


def validate_wall_stop(descriptor, stop_sample):
    """Original inclusive [2, 2.010] interval, exact integer acceptance."""
    stop = require_domain(descriptor, stop_sample)
    require(descriptor['wall_seconds'] == 2, 'Wall-stop evidence retains original two-second cap')
    delta = stop - descriptor['owner_start_tick']
    frequency = descriptor['frequency_hz']
    require(delta >= 2 * frequency and 100 * delta <= 201 * frequency,
        'Actual decision tick outside original [2.000, 2.010] seconds')
    return dict(delta_ticks=delta, frequency_hz=frequency, display_elapsed_seconds=delta/frequency,
        original_execution_interval_admitted=True)


def make_cleanup_descriptor(descriptor, stop_sample):
    stop = require_domain(descriptor, stop_sample)
    deadline = stop + 2 * descriptor['frequency_hz']
    integer(deadline)
    return dict(schema=CLEANUP_SCHEMA, descriptor=dict(descriptor), stop_tick=stop,
        cleanup_deadline_tick=deadline, cleanup_grace_seconds=2)


def validate_cleanup_descriptor(value):
    _keys(value, CLEANUP_KEYS)
    require(value['schema'] == CLEANUP_SCHEMA and type(value['schema']) is str, 'Distinct cleanup schema required')
    descriptor = validate_descriptor(value['descriptor'])
    integer(value['stop_tick'], descriptor['owner_start_tick'])
    integer(value['cleanup_deadline_tick'])
    require(type(value['cleanup_grace_seconds']) is int and value['cleanup_grace_seconds'] == 2
        and value['cleanup_deadline_tick'] == value['stop_tick'] + 2 * descriptor['frequency_hz'],
        'Fixed original cleanup deadline required')
    return value


def check_cleanup(value, sample):
    validate_cleanup_descriptor(value)
    now = require_domain(value['descriptor'], sample)
    require(now >= value['stop_tick'] and now < value['cleanup_deadline_tick'],
        'Original cleanup deadline exhausted or counter moved backwards')
    return value['cleanup_deadline_tick'] - now


class CleanupGuard:
    """Freeze original stop and deadline; terminate/kill steps cannot renew it."""
    def __init__(self, value, *, sample_reader):
        validate_cleanup_descriptor(value)
        require(callable(sample_reader), 'Explicit cleanup sample reader required')
        self._owner = tuple(value['descriptor'][name] for name in DESCRIPTOR_KEYS)
        self._stop_tick = value['stop_tick']
        self._deadline_tick = value['cleanup_deadline_tick']
        self._sample_reader = sample_reader
        self._last_tick = value['stop_tick']
        self.events = []

    @property
    def descriptor(self):
        return dict(schema=CLEANUP_SCHEMA, descriptor=dict(zip(DESCRIPTOR_KEYS, self._owner)),
            stop_tick=self._stop_tick, cleanup_deadline_tick=self._deadline_tick, cleanup_grace_seconds=2)

    def check(self):
        row = dict(status='ENTERED')
        self.events.append(row)
        try:
            sample = self._sample_reader()
            row.update(status='RETURNED', sample=dict(sample) if type(sample) is dict else sample)
            remaining = check_cleanup(self.descriptor, sample)
            require(sample['tick'] >= self._last_tick, 'Cleanup raw QPC regressed')
            self._last_tick = sample['tick']
            row['status'] = 'CHECKED'
            return remaining
        except BaseException as error:
            error.owned_clock_cleanup_receipt = dict(descriptor=self.descriptor, events=self.events,
                failure_type=type(error).__name__)
            raise


def decode_boot_filetime(raw, *, status, returned_bytes):
    require(type(status) is int and status == 0, 'Native boot query STATUS_SUCCESS required')
    require(type(raw) is bytes and len(raw) == 48 and type(returned_bytes) is int and returned_bytes == 48,
        'Exact native time-of-day 48-byte layout required')
    boot = int.from_bytes(raw[:8], 'little', signed=True)
    current = int.from_bytes(raw[8:16], 'little', signed=True)
    require(116444736000000000 < boot <= current <= MAX_TICK, 'Native signed FILETIME bounds required')
    return boot


def identity_from_machine_boot(machine, boot_filetime):
    """Same host hash and exact boot UUID algorithm as the current target."""
    require(type(machine) is str and re.fullmatch(UUID_PATTERN, machine) is not None, 'Canonical MachineGuid required')
    integer(boot_filetime, 116444736000000001)
    import hashlib
    import uuid
    return hashlib.sha256(('win32:' + machine).encode('ascii')).hexdigest(), \
        str(uuid.uuid5(uuid.NAMESPACE_OID, machine + ':bootfiletime100ns:' + str(boot_filetime)))


def _load_native_api():
    """Private lazy ctypes loader; no repository package initializer executes."""
    import os
    require(os.name == 'nt', 'Native Windows QPC required; no fallback')
    import ctypes
    kernel = ctypes.WinDLL('kernel32.dll', use_last_error=True)
    ntdll = ctypes.WinDLL('ntdll.dll')
    counter = kernel.QueryPerformanceCounter
    frequency = kernel.QueryPerformanceFrequency
    counter.argtypes = frequency.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
    counter.restype = frequency.restype = ctypes.c_int
    query = ntdll.NtQuerySystemInformation
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
    query.restype = ctypes.c_long

    def read_integer(function, label):
        output = ctypes.c_longlong()
        status = function(ctypes.byref(output))
        return checked_native_integer(status, int(output.value), label=label)

    def identity():
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\Cryptography', 0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            machine, kind = winreg.QueryValueEx(key, 'MachineGuid')
        require(type(machine) is str and type(kind) is int and kind == winreg.REG_SZ,
            'Typed MachineGuid registry value required')
        machine = machine.strip().lower()
        buffer = (ctypes.c_ubyte * 48)()
        returned = ctypes.c_ulong()
        status = query(3, ctypes.byref(buffer), 48, ctypes.byref(returned))
        boot = decode_boot_filetime(bytes(buffer), status=status, returned_bytes=int(returned.value))
        return identity_from_machine_boot(machine, boot)

    return {'counter': lambda: read_integer(counter, 'QueryPerformanceCounter'),
        'frequency': lambda: read_integer(frequency, 'QueryPerformanceFrequency'), 'identity': identity}


def checked_native_integer(status, value, *, label):
    require(type(status) is int and status == 1, label + ' BOOL success required')
    return integer(value)


class NativeQPC:
    """Explicit access only; cached DLLs, never cached host/boot/frequency facts."""
    def __init__(self):
        self._api = None
        self._identity = None
        self._frequency = None
        self._last_tick = None
        self._last_receipt = None

    @property
    def last_receipt(self):
        if self._last_receipt is None:
            return None
        return {**self._last_receipt, 'calls': [dict(row) for row in self._last_receipt['calls']]}

    def sample(self):
        receipt = dict(status='NATIVE_SAMPLE_PENDING', calls=[])
        self._last_receipt = receipt
        try:
            if self._api is None:
                receipt['loader'] = 'ENTERED'
                api = _load_native_api()
                require(type(api) is dict and set(api) == {'counter', 'frequency', 'identity'}
                    and all(callable(value) for value in api.values()), 'Closed private native API required')
                self._api = api
                receipt['loader'] = 'LOADED'
            values = {}
            for label, key in [('identity_before', 'identity'), ('frequency_before', 'frequency'),
                    ('counter_before_validation', 'counter'), ('frequency_after', 'frequency'), ('identity_after', 'identity')]:
                row = dict(api=label, status='ENTERED')
                receipt['calls'].append(row)
                result = self._api[key]()
                row.update(status='RETURNED', value=result)
                values[label] = result
            require(type(values['identity_before']) is tuple and len(values['identity_before']) == 2
                and type(values['identity_after']) is tuple and len(values['identity_after']) == 2
                and values['identity_before'] == values['identity_after'], 'Same-sample host/boot identity drift')
            integer(values['frequency_before'], 1)
            integer(values['frequency_after'], 1)
            require(values['frequency_before'] == values['frequency_after'], 'Same-sample QPC frequency drift')
            integer(values['counter_before_validation'])
            validated = validate_sample(dict(backend=BACKEND, host_id=values['identity_before'][0],
                boot_id=values['identity_before'][1], frequency_hz=values['frequency_before'],
                tick=values['counter_before_validation']))
            identity = (validated['host_id'], validated['boot_id'])
            require(self._identity is None or identity == self._identity, 'Current QPC host/boot changed')
            require(self._frequency is None or validated['frequency_hz'] == self._frequency, 'Current QPC frequency changed')
            # A sample's decision tick includes prior identity/frequency query
            # work. Keep the earlier counter as evidence, never subtract it.
            row = dict(api='counter_after_validation', status='ENTERED')
            receipt['calls'].append(row)
            final_tick = self._api['counter']()
            row.update(status='RETURNED', value=final_tick)
            integer(final_tick)
            require(final_tick >= values['counter_before_validation'], 'QPC regressed during native identity validation')
            sample = {**validated, 'tick': final_tick}
            require(self._last_tick is None or sample['tick'] >= self._last_tick, 'Native QPC counter regressed')
            self._identity = identity
            self._frequency = sample['frequency_hz']
            self._last_tick = sample['tick']
            receipt['status'] = 'NATIVE_SAMPLE_VALIDATED'
            return sample
        except BaseException as error:
            receipt.update(status='NATIVE_SAMPLE_FAILED_OR_INTERRUPTED', failure_type=type(error).__name__)
            error.owned_clock_receipt = receipt
            error.owned_clock_native_receipt = receipt
            raise


class Guard:
    """Immutable owner deadline with direct typed STOP and entered-action facts."""
    def __init__(self, descriptor, *, sample_reader, owned_stop_reader):
        validate_descriptor(descriptor)
        require(callable(sample_reader) and callable(owned_stop_reader), 'Direct clock and STOP readers required')
        self._descriptor = tuple(descriptor[name] for name in DESCRIPTOR_KEYS)
        self._sample_reader = sample_reader
        self._owned_stop_reader = owned_stop_reader
        self._last_tick = descriptor['owner_start_tick']
        self.events = []

    @property
    def descriptor(self):
        return dict(zip(DESCRIPTOR_KEYS, self._descriptor))

    def _sample(self, row, key):
        row[key + '_state'] = 'ENTERED'
        sample = self._sample_reader()
        row[key + '_state'] = 'RETURNED'
        # Record returned observation before validation, including malformed facts.
        row[key] = dict(sample) if type(sample) is dict else sample
        now = require_domain(self.descriptor, sample)
        require(now >= self._last_tick, 'Observed QPC counter regression')
        self._last_tick = now
        return now

    def _failure(self, error):
        receipt = dict(schema='development_sampling_owned_qpc_guard_receipt_v1',
            descriptor=self.descriptor, events=self.events, failure_type=type(error).__name__,
            automatic_task_retries=0, budget_extension=False)
        if hasattr(error, 'owned_clock_native_receipt'):
            receipt['native_api_receipt'] = error.owned_clock_native_receipt
        error.owned_clock_receipt = receipt

    def check(self, label='check'):
        row = dict(operation='CHECK', label=label, status='ENTERED')
        self.events.append(row)
        try:
            before = self._sample(row, 'before')
            require(before < self.descriptor['owner_deadline_tick'], 'Original raw QPC deadline exhausted')
            row['stop_state'] = 'ENTERED'
            stopped = self._owned_stop_reader()
            row.update(stop_state='RETURNED', stopped=stopped)
            require(type(stopped) is bool and not stopped, 'Direct typed owned STOP must be false')
            after = self._sample(row, 'after')
            require(after < self.descriptor['owner_deadline_tick'], 'Original raw QPC deadline exhausted after STOP read')
            row['status'] = 'CHECKED'
            return after
        except BaseException as error:
            row.update(status='FAILED_OR_INTERRUPTED', failure_type=type(error).__name__)
            self._failure(error)
            raise

    def guarded_action(self, label, action):
        require(callable(action), 'Guarded action callable required')
        row = dict(operation='ACTION', label=label, status='NOT_ENTERED')
        self.events.append(row)
        try:
            row['before_tick'] = self.check(label + ':before')
            row['status'] = 'ENTERED'
            result = action()
            row['status'] = 'RETURNED'
            row['after_tick'] = self.check(label + ':after')
            row['status'] = 'GUARDED_ACTION_COMPLETED'
            return result
        except BaseException as error:
            # Keep RETURNED facts when a post-action clock or STOP cancels.
            row['failure_type'] = type(error).__name__
            if row['status'] == 'ENTERED': row['status'] = 'INTERRUPTED'
            self._failure(error)
            raise

    def wait_ms(self, milliseconds, *, sleep, label='wait'):
        integer(milliseconds, 1, 40)
        require(callable(sleep), 'Explicit wait callable required')
        row = dict(operation='WAIT', label=label, requested_milliseconds=milliseconds, status='NOT_ENTERED')
        self.events.append(row)
        try:
            now = self.check(label + ':before')
            frequency = self.descriptor['frequency_hz']
            remaining = self.descriptor['owner_deadline_tick'] - now
            require(milliseconds * frequency < remaining * 1000, 'Fixed wait cannot fit original raw deadline')
            row.update(start_tick=now, intended_wake_tick_ceiling=now + (milliseconds * frequency + 999)//1000,
                status='ENTERED')
            sleep(milliseconds/1000)
            row['status'] = 'RETURNED'
            row['observed_wake_tick'] = self.check(label + ':after')
            row['status'] = 'WAIT_COMPLETED'
            return row
        except BaseException as error:
            row['failure_type'] = type(error).__name__
            if row['status'] == 'ENTERED': row['status'] = 'INTERRUPTED'
            self._failure(error)
            raise

    def poll_once(self, poll, *, sleep):
        """One bounded poll and at most one min(10ms, remaining) requested wait.

        No busy wait is implemented. Scheduler/poll overshoot is recorded and
        remains a deadline failure. Caller separately freezes iteration bounds.
        """
        require(callable(poll) and callable(sleep), 'Explicit poll and wait callables required')
        row = dict(operation='POLL', status='NOT_ENTERED')
        self.events.append(row)
        try:
            row['poll_start_tick'] = self.check('poll:before')
            row['status'] = 'ENTERED'
            result = poll()
            row['status'] = 'RETURNED'
            now = self.check('poll:after')
            row['poll_end_tick'] = now
            row['poll_work_ticks'] = now - row['poll_start_tick']
            remaining = self.descriptor['owner_deadline_tick'] - now
            frequency = self.descriptor['frequency_hz']
            # Fractions are recorded as integers; only the sleep request is float.
            numerator = min(10 * frequency, remaining * 1000)
            row.update(requested_sleep_numerator=numerator, requested_sleep_denominator=1000 * frequency,
                intended_wake_tick_ceiling=now + (numerator + 999)//1000, wait_state='ENTERED')
            sleep(numerator/(1000 * frequency))
            row['wait_state'] = 'RETURNED'
            row['observed_wake_tick'] = self.check('poll:wake')
            row['status'] = 'POLL_COMPLETED'
            return result
        except BaseException as error:
            row['failure_type'] = type(error).__name__
            self._failure(error)
            raise

    def retry_same_metadata_io(self, operation, *, sleep, windows):
        """Same injected metadata operation only; file ownership is caller's duty.

        This never writes a file by itself and cannot restart a task or model.
        On exhaustion/non-retryable I/O the original OSError is preserved with
        every entered attempt/wait, including successful I/O before cancellation.
        """
        require(callable(operation) and callable(sleep) and type(windows) is bool, 'Typed same-I/O callbacks required')
        receipt = dict(schema='development_sampling_owned_qpc_same_io_receipt_v1', descriptor=self.descriptor,
            status='PENDING', attempts=[], maximum_attempts=5, automatic_task_retries=0, budget_extension=False)
        try:
            for index in range(5):
                row = dict(index=index + 1, status='NOT_ENTERED')
                receipt['attempts'].append(row)
                row['before_tick'] = self.check('metadata:before')
                row['status'] = 'ENTERED'
                failure = None
                try:
                    operation()
                except OSError as error:
                    row.update(status='OS_ERROR', failure_type=type(error).__name__, errno=error.errno,
                        winerror=getattr(error, 'winerror', None), message=str(error))
                    failure = error
                except BaseException as error:
                    row.update(status='INTERRUPTED', failure_type=type(error).__name__)
                    raise
                else:
                    row['status'] = 'RETURNED'
                # I/O status precedes any clock/STOP callbacks that can interrupt.
                row['after_tick'] = self.check('metadata:after')
                if failure is None:
                    receipt.update(status='COMPLETED', same_io_retries=index)
                    return receipt
                if not windows or type(row['winerror']) is not int or row['winerror'] not in RETRY_ERRORS or index == 4:
                    raise failure
                row['wait'] = self.wait_ms(RETRY_WAITS_MS[index], sleep=sleep, label='metadata:retry_wait')
        except BaseException as error:
            receipt.update(status='FAILED_OR_INTERRUPTED', failure_type=type(error).__name__)
            error.owned_clock_io_receipt = receipt
            self._failure(error)
            raise
