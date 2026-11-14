"""E185 bounded full-job support; default/import is metadata only.

The frozen E176 scheduler can use the durable Journal and injected fixture
Monitor below. This is not a native full-job admission/dispatch adapter. The
worker's observed resources cannot enforce an OS hard RSS limit, and backend
close is not parent process cleanup. Actual construction remains fail closed
until a concrete reviewed entry gate can issue a typed admission capability.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import time

SCHEMA = 'development_sampling_job_support_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
PARENT_SEAL_RESERVATION_BYTES = 256 << 10
MAX_JSON_BYTES = 128 << 10
MAX_ARRAY_BYTES = 8 << 20
SHAPE = (4, 34, 192)
CHAIN_SHAPE = (4, 16, 34, 192)
REFERENCE_SHAPE = (2, 4, 16, 34, 192)
MODE_COUNTS = dict(reference=dict(windows=33, chains=2, calls=6600),
                   timing=dict(windows=51, chains=3, calls=8500))
ACTUAL_READY = False


class JobSupportError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise JobSupportError(message)


def integer(value, *, maximum=None):
    require(type(value) is int and value >= 0 and (maximum is None or value <= maximum),
            'Exact bounded nonnegative integer required')
    return value


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise JobSupportError('Finite JSON metadata required') from error


def _plain_info(path, *, directory=False):
    path = Path(path)
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain path with no symbolic links or reparse ancestors required')
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Regular directory/file required')
    return info


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino)


class Monitor:
    """One original QPC deadline, actual prehook accounting and observation caps.

    Fixture callbacks are injected explicitly and count synthetic forwards.
    Actual mode cannot currently be created: require_job_capability rejects
    without a reviewed concrete capability issuing path. Actual hook callbacks
    cannot be simulated by calling before_forward directly. Telemetry is an
    observer; the native parent must separately contain and terminate its Job.
    """
    def __init__(self, *, descriptor, owner, sample_reader, resource_reader,
                 fixture_only=True, stop_reader=None, owned_stop_path=None,
                 capability=None, root=None):
        from assets import development_sampling_qpc_contract_v1 as qpc
        qpc.validate_descriptor(descriptor)
        require(type(fixture_only) is bool, 'Explicit boolean fixture provenance')
        require(descriptor['wall_seconds'] == CAPS['wall_seconds'], 'Original fixed 900-second owner cap')
        require(type(owner) is dict and set(owner) == {'pid', 'create_time'}
                and type(owner['pid']) is int and type(owner['create_time']) is float
                and owner == dict(pid=descriptor['owner_pid'], create_time=descriptor['owner_create_time']),
                'Original exact owner PID/birth join required')
        require(callable(sample_reader) and callable(resource_reader), 'Explicit raw clock/resource readers')
        if not fixture_only:
            from assets.development_sampling_job_admission_v1 import require_job_capability
            require_job_capability(capability, descriptor=descriptor, owner=owner, caps=CAPS)
            require(ACTUAL_READY, 'Concrete reviewed full-job native adapter is not connected')
            require(stop_reader is None and owned_stop_path is not None, 'Actual direct owned STOP path required')
            from assets import probe_development_sampling_owned_stop_v7 as owned
            stop_reader = lambda: owned.read_owned_stop(owned_stop_path, descriptor)
        else:
            require(capability is None and owned_stop_path is None and callable(stop_reader),
                    'Fixture explicit STOP callback without actual capability/path')
        self.fixture_only = fixture_only
        self.owner = copy.deepcopy(owner)
        self.sample_reader = sample_reader
        self.resource_reader = resource_reader
        self.stop_reader = stop_reader
        self.guard = qpc.clock_module(root=root).Guard(descriptor, sample_reader=sample_reader,
                                                      owned_stop_reader=stop_reader)
        self.field_calls = 0
        self.raw_export_bytes = PARENT_SEAL_RESERVATION_BYTES
        self.parent_seal_reservation_bytes = PARENT_SEAL_RESERVATION_BYTES
        self.stage = 'prepared'
        self.peaks = dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        self.check_count = 0
        self.guard_event_count = 0
        self.guard_event_sha256 = hashlib.sha256()
        self.critical_guard_events = []
        self.hook_observer = None
        self.hook_handle = None
        self.hook_model = None
        self.before_forward_calls = 0
        self.check('monitor_started')

    @property
    def descriptor(self):
        return self.guard.descriptor

    def _collect_guard_events(self):
        # An injected operation may perform nested monitor.check calls. Keep
        # its original mutable ACTION row until the original Guard finalizes
        # it; a premature snapshot would lose RETURNED/postcheck facts.
        completed = {'CHECKED', 'GUARDED_ACTION_COMPLETED', 'WAIT_COMPLETED', 'POLL_COMPLETED'}
        rows = [row for row in self.guard.events if row.get('status') in completed]
        retained = [row for row in self.guard.events if row.get('status') not in completed]
        for row in rows:
            self.guard_event_sha256.update((canonical(row) + '\n').encode('utf8'))
        self.guard_event_count += len(rows)
        if not self.stage.startswith('forward_'):
            self.critical_guard_events.extend(copy.deepcopy(rows))
            self.critical_guard_events = self.critical_guard_events[-64:]
        self.guard.events[:] = retained

    def check(self, stage=None):
        if stage is not None:
            require(type(stage) is str and 0 < len(stage) <= 160, 'Bounded resource stage string')
            self.stage = stage
        try:
            self.guard.check(self.stage + ':before')
            integer(self.field_calls, maximum=CAPS['field_calls'])
            integer(self.raw_export_bytes, maximum=CAPS['raw_export_bytes'])
            values = self.guard.guarded_action('resource_read', self.resource_reader)
            require(type(values) is dict and set(values) == set(self.peaks), 'Exact resource telemetry fields')
            for key, value in values.items():
                integer(value)
                self.peaks[key] = max(self.peaks[key], value)
            require(values['cuda_reserved_bytes'] >= values['cuda_allocated_bytes'], 'CUDA reserved below allocated')
            for key in ('cuda_allocated_bytes', 'host_rss_bytes'):
                require(values[key] <= CAPS[key], 'Observed resource cap exhausted: ' + key)
            tick = self.guard.check(self.stage + ':after')
            self.check_count += 1
            self._collect_guard_events()
            return tick
        except BaseException as error:
            error.job_monitor_receipt = self.receipt()
            raise

    def action(self, label, operation):
        require(type(label) is str and 0 < len(label) <= 160 and callable(operation), 'Bounded explicit action')
        self.check(label + ':entry')
        try:
            result = self.guard.guarded_action(label, operation)
            self.check(label + ':return')
            return result
        except BaseException as error:
            error.job_monitor_receipt = self.receipt()
            raise

    def before_forward(self, *unused):
        if not self.fixture_only:
            require(self.hook_handle is not None and len(unused) == 2
                    and unused[0] is self.hook_model and type(unused[1]) is tuple,
                    'Only the original registered actual model prehook can count actual forwards')
        self._observe_forward()

    def bind_registered_model_hook(self, model, hook_handle):
        """Bind the original cost backend's registered prehook before sampling."""
        require(not self.fixture_only and ACTUAL_READY and self.field_calls == 0
                and self.hook_handle is None and hook_handle is not None,
                'Actual original model/hook binding requires concrete admitted backend')
        require(callable(getattr(hook_handle, 'remove', None)), 'Original removable model hook handle')
        self.hook_model = model
        self.hook_handle = hook_handle

    def _observe_forward(self):
        self.check('forward_before_entry')
        require(self.field_calls < CAPS['field_calls'], 'Next field entry exceeds fixed 10000 cap')
        self.field_calls += 1
        self.before_forward_calls += 1
        self.check('forward_entered')

    def register_model_hook(self, model):
        require(not self.fixture_only and ACTUAL_READY, 'Actual model hook requires concrete admitted backend')
        require(self.hook_handle is None and self.field_calls == 0, 'One actual model hook before any forward')
        require(callable(getattr(model, 'register_forward_pre_hook', None)), 'Actual model prehook registration API')
        self.hook_model = model
        def observer(observed_model, inputs):
            require(observed_model is self.hook_model and type(inputs) is tuple, 'Original model hook identity')
            self._observe_forward()
        self.hook_observer = observer
        self.hook_handle = self.action('model_hook_registration', lambda: model.register_forward_pre_hook(observer))
        return self.hook_handle

    def reserve_export(self, size):
        integer(size, maximum=CAPS['raw_export_bytes'])
        self.check('before_export_reservation')
        require(self.raw_export_bytes + size <= CAPS['raw_export_bytes'],
                'Encoded export including fixed parent seal reservation exhausted')
        self.raw_export_bytes += size
        self.check('export_reserved')

    def remaining_seconds(self, label='remaining_seconds'):
        tick = self.check(label)
        return (self.descriptor['owner_deadline_tick'] - tick) / self.descriptor['frequency_hz']

    def failure_facts(self, error):
        error.job_monitor_receipt = self.receipt()

    def receipt(self):
        return dict(schema=SCHEMA, fixture_only=self.fixture_only,
            actual_ready=False, actual_model_calls=0 if self.fixture_only else self.field_calls,
            simulated_field_calls=self.field_calls if self.fixture_only else 0,
            entered_field_calls=self.field_calls, clock_descriptor=self.descriptor,
            owner=copy.deepcopy(self.owner), observed_resource_peaks=dict(self.peaks),
            raw_export_bytes=self.raw_export_bytes,
            parent_seal_reservation_bytes=self.parent_seal_reservation_bytes,
            current_stage=self.stage, successful_resource_checks=self.check_count,
            successful_guard_event_count=self.guard_event_count,
            successful_guard_event_sha256=self.guard_event_sha256.hexdigest(),
            critical_guard_events=copy.deepcopy(self.critical_guard_events),
            pending_or_failed_guard_events=copy.deepcopy(self.guard.events),
            worker_resource_observation_only=True, os_hard_rss_enforced_by_worker=False,
            parent_cleanup_verified=False, automatic_task_retries=0, budget_extension=False)


class Journal:
    """Exclusive fsync publication with completion counters and durable starts.

    One started window that lacks a locally accepted complete publication is
    unknown. Its partial output/complete file is preserved for parent review;
    no exception path deletes, replaces, repairs or restarts any window.
    """
    def __init__(self, directory, monitor, *, mode, io_writer=None, io_fsync=None,
                 io_open=None, sleep=time.sleep, windows=None):
        require(type(mode) is str and mode in MODE_COUNTS, 'One fixed reference or timing job')
        require(type(getattr(monitor, 'fixture_only', None)) is bool, 'Explicit monitor provenance')
        self.monitor = monitor
        self.fixture_only = monitor.fixture_only
        self.mode = mode
        self.directory = Path(directory).absolute()
        self.paths = {}
        self.publications = []
        self.window_count = 0
        self.chain_count = 0
        self.active_window = None
        self.window_records = []
        self.chain_records = []
        self.last_chain_window_count = 0
        self.io_writer = os.write if io_writer is None else io_writer
        self.io_fsync = os.fsync if io_fsync is None else io_fsync
        self.io_open = os.open if io_open is None else io_open
        self.sleep = sleep
        self.windows = os.name == 'nt' if windows is None else windows
        require(all(callable(value) for value in (self.io_writer, self.io_fsync, self.io_open, sleep))
                and type(self.windows) is bool, 'Explicit same-file I/O callbacks')
        require(self.fixture_only or all(value is None for value in (io_writer, io_fsync, io_open)),
                'Production I/O cannot be substituted')
        self.monitor.check('journal_directory_before')
        if not self.directory.exists():
            require(self.directory.parent.is_dir(), 'Existing plain parent directory required')
            _plain_info(self.directory.parent, directory=True)
            self.monitor.action('journal_directory_create', lambda: self.directory.mkdir())
        self.directory_identity = _identity(_plain_info(self.directory, directory=True))
        require(not any(self.directory.iterdir()), 'Fresh empty journal directory; no task resumption/retry')
        self.monitor.check('journal_directory_after')

    def _directory_check(self):
        require(_identity(_plain_info(self.directory, directory=True)) == self.directory_identity,
                'Original journal directory identity changed')

    def _same_io(self, label, operation):
        self.monitor.check(label + ':before_same_io')
        result = self.monitor.guard.retry_same_metadata_io(operation, sleep=self.sleep, windows=self.windows)
        self.monitor.check(label + ':after_same_io')
        return dict(label=label, status=result['status'], maximum_attempts=result['maximum_attempts'],
                    entered_attempts=len(result['attempts']), same_io_retries=result['same_io_retries'],
                    original_receipt_sha256=hashlib.sha256(canonical(result).encode('utf8')).hexdigest(),
                    automatic_task_retries=0, budget_extension=False)

    def publish(self, name, payload):
        require(type(name) is str and re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}', name)
                and name.endswith(('.json', '.npz')) and name not in self.paths,
                'Unique confined journal basename required')
        require(type(payload) is bytes and 0 < len(payload) <= MAX_ARRAY_BYTES,
                'Bounded encoded journal bytes required')
        path = self.directory / name
        self._directory_check()
        require(not path.exists() and not path.is_symlink(), 'Exclusive journal publication; existing file forbidden')
        self.monitor.reserve_export(len(payload))
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
        handle = [None]
        def open_once():
            self._directory_check()
            require(handle[0] is None, 'Original exclusive open cannot be reentered after success')
            handle[0] = self.io_open(path, flags, 0o600)
        publication = dict(name=name, encoded_bytes=len(payload), status='RESERVED_NOT_OPENED',
                           same_io_receipts=[], accepted=False)
        self.publications.append(publication)
        primary_failure = None
        try:
            publication['same_io_receipts'].append(self._same_io('exclusive_open', open_once))
            require(type(handle[0]) is int and handle[0] >= 0, 'Typed exclusive file handle')
            identity = _identity(os.fstat(handle[0]))
            publication.update(status='ORIGINAL_HANDLE_OPENED', original_file_identity=identity)
            offset = 0
            while offset < len(payload):
                data = memoryview(payload)[offset:offset + (64 << 10)]
                written = [None]
                def write_same_offset():
                    self._directory_check()
                    require(_identity(os.fstat(handle[0])) == identity, 'Original export handle changed')
                    os.lseek(handle[0], offset, os.SEEK_SET)
                    written[0] = self.io_writer(handle[0], data)
                    require(type(written[0]) is int and 0 < written[0] <= len(data), 'Positive bounded write progress')
                publication['same_io_receipts'].append(self._same_io('same_handle_write', write_same_offset))
                offset += written[0]
                publication['confirmed_written_bytes'] = offset
            publication['same_io_receipts'].append(self._same_io('same_handle_fsync', lambda: self.io_fsync(handle[0])))
            info = _plain_info(path)
            require(_identity(info) == identity and info.st_size == len(payload), 'Original full exported file identity/size')
            self.monitor.check('publication_durably_written')
            binding = dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            self.paths[name] = binding
            publication.update(status='DURABLE_REQUIRES_PARENT_REVIEW', accepted=True, binding=binding)
            return copy.deepcopy(binding)
        except BaseException as error:
            primary_failure = error
            publication.update(status='UNKNOWN_PARTIAL_OR_UNACCEPTED_PRESERVED', failure_type=type(error).__name__)
            error.job_journal_receipt = self.receipt()
            raise
        finally:
            if handle[0] is not None:
                try:
                    os.close(handle[0])
                except BaseException as cleanup_failure:
                    secondary = dict(stage='original_export_handle_close',
                                     failure_type=type(cleanup_failure).__name__, message=str(cleanup_failure))
                    publication.setdefault('secondary_cleanup_failures', []).append(secondary)
                    if primary_failure is not None:
                        primary_failure.job_journal_receipt = self.receipt()
                    else:
                        publication.update(status='UNKNOWN_UNACCEPTED_CLOSE_FAILURE_PRESERVED', accepted=False)
                        self.paths.pop(name, None)
                        cleanup_failure.job_journal_receipt = self.receipt()
                        raise

    def json(self, name, value):
        require(type(value) is dict, 'JSON metadata object required')
        require('schema' not in value or type(value['schema']) is str and value['schema'] == SCHEMA,
                'Journal schema cannot be changed')
        require('fixture_only' not in value or type(value['fixture_only']) is bool
                and value['fixture_only'] is self.fixture_only, 'Journal provenance cannot be changed')
        self.monitor.check('json_encode_before')
        payload = (canonical({**value, 'schema': SCHEMA, 'fixture_only': self.fixture_only}) + '\n').encode('utf8')
        require(len(payload) <= MAX_JSON_BYTES, 'Bounded JSON publication')
        self.monitor.check('json_encode_after')
        return self.publish(name, payload)

    def array(self, name, arrays):
        """NumPy is imported only on this explicit numeric array publication path."""
        self.monitor.check('array_encode_before')
        import numpy as np
        values = {'output': arrays} if type(arrays) is np.ndarray else arrays
        require(type(values) is dict and 1 <= len(values) <= 2, 'One/two bounded numeric output arrays')
        total = 0
        for key, value in values.items():
            require(type(key) is str and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}', key), 'Confined NPZ array key')
            require(type(value) is np.ndarray and value.shape in (SHAPE, CHAIN_SHAPE, REFERENCE_SHAPE)
                    and value.dtype == np.float32 and np.isfinite(value).all(), 'Finite fixed float32 output shapes')
            total += value.nbytes
        require(total + 32768 <= MAX_ARRAY_BYTES, 'Bounded uncompressed array payload')
        buffer = io.BytesIO()
        np.savez(buffer, **values)
        payload = buffer.getvalue()
        require(len(payload) <= MAX_ARRAY_BYTES, 'Bounded encoded arrays')
        self.monitor.check('array_encode_after')
        return self.publish(name, payload)

    def begin_window(self, metadata):
        require(type(metadata) is dict and self.active_window is None, 'One new window with no active unknown predecessor')
        number = self.window_count + 1
        require(number <= MODE_COUNTS[self.mode]['windows'], 'Fixed per-job window bound')
        require(metadata.get('mode') == self.mode and type(metadata.get('steps')) is int
                and metadata['steps'] in (50, 25) and type(metadata.get('window_index')) is int
                and 0 <= metadata['window_index'] < 16, 'Frozen scheduler window mode/step/index metadata')
        immutable = canonical(metadata)
        active = dict(number=number, metadata=immutable, calls_before=self.monitor.field_calls,
                      status='UNKNOWN_UNTIL_COMPLETE_ACCEPTED')
        self.active_window = active
        active['started'] = self.json('window_%04d_started.json' % number,
            dict(status='WINDOW_STARTED_NOT_COMPLETE', window_number=number,
                 actual_field_calls_before=0 if self.fixture_only else self.monitor.field_calls,
                 simulated_field_calls_before=self.monitor.field_calls if self.fixture_only else 0,
                 entered_field_calls_before=self.monitor.field_calls, **metadata))
        return number

    def complete_window(self, number, array, metadata, seconds, calls):
        active = self.active_window
        require(active is not None and type(number) is int and number == active['number'] == self.window_count + 1,
                'Original active consecutive window required')
        require(canonical(metadata) == active['metadata'], 'Window metadata changed after durable start')
        require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
                'Positive synchronized sampling duration required')
        require(type(calls) is int and calls == 4 * metadata['steps']
                and self.monitor.field_calls == active['calls_before'] + calls, 'Observed RK4 window hook count join')
        import numpy as np
        require(type(array) is np.ndarray and array.shape == SHAPE and array.dtype == np.float32
                and np.isfinite(array).all(), 'Finite fixed complete window output')
        output = self.array('window_%04d_output.npz' % number, array)
        complete = self.json('window_%04d_complete.json' % number,
            dict(status='WINDOW_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW', window_number=number,
                 entered_field_calls=self.monitor.field_calls, window_field_calls=calls,
                 sampling_seconds=seconds, normalized_sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest(),
                 output=output, started=active['started'], resources=self.monitor.receipt(), **metadata))
        self.window_records.append(copy.deepcopy(complete))
        self.window_count += 1
        self.active_window = None
        return complete

    def complete_chain(self, row, windows):
        require(type(row) is dict and type(windows) is list and len(windows) == 16,
                'One complete sixteen-window chain required')
        require(self.active_window is None and self.chain_count < MODE_COUNTS[self.mode]['chains'],
                'Fixed complete chain bound without unknown active window')
        require(self.window_count >= self.last_chain_window_count + 16,
                'A complete chain cannot reuse earlier completed windows')
        require(windows == self.window_records[-16:], 'Original latest sixteen completed window bindings required')
        number = self.chain_count + 1
        binding = self.json('chain_%02d_complete.json' % number,
            dict(status='CHAIN_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW', chain_number=number,
                 entered_field_calls=self.monitor.field_calls, windows=windows, **row))
        self.chain_records.append(binding)
        self.chain_count += 1
        self.last_chain_window_count = self.window_count
        return binding

    def receipt(self):
        publications = []
        for original in self.publications:
            row = {key: copy.deepcopy(value) for key, value in original.items() if key != 'same_io_receipts'}
            receipts = original['same_io_receipts']
            row['successful_same_io_operations'] = len(receipts)
            row['same_io_retries'] = sum(item['same_io_retries'] for item in receipts)
            row['successful_same_io_receipts_sha256'] = hashlib.sha256(canonical(receipts).encode('utf8')).hexdigest()
            # Full failures remain on the original exception's raw clock I/O
            # receipt. Successful same-operation facts are compact, not erased.
            publications.append(row)
        return dict(schema=SCHEMA, fixture_only=self.fixture_only, actual_ready=False,
            original_directory_identity=copy.deepcopy(getattr(self, 'directory_identity', None)),
            completed_windows=self.window_count, completed_chains=self.chain_count,
            active_unknown_window=copy.deepcopy(self.active_window),
            publications=publications, paths=copy.deepcopy(self.paths),
            completed_window_bindings=copy.deepcopy(self.window_records),
            completed_chain_bindings=copy.deepcopy(self.chain_records),
            raw_export_bytes=self.monitor.raw_export_bytes,
            parent_seal_reservation_bytes=PARENT_SEAL_RESERVATION_BYTES,
            original_qpc_descriptor=self.monitor.descriptor,
            scientific_completion=False, parent_cleanup_verified=False,
            automatic_task_retries=0, budget_extension=False)


if __name__ == '__main__':
    print(canonical(dict(schema=SCHEMA, status='CPU_PREPARED_FULL_JOB_SUPPORT_NOT_CONNECTED',
        actual_ready=False, resource_caps=CAPS, parent_seal_reservation_bytes=PARENT_SEAL_RESERVATION_BYTES,
        numpy_imported=False, torch_imported=False, native_calls=0, process_launches=0,
        actual_model_calls=0, optimizer_updates=0, scientific_completion=False)))
