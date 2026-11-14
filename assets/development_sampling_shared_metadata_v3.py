"""Bounded metadata snapshots with delete-sharing; imports/default perform no I/O.

Explicit reads reuse the frozen native descriptor opener. A concurrently
replaced directory entry may produce either complete old or complete new
bytes. Snapshot custody belongs to the descriptor, not a path-stat identity.
This CPU repair is not wired into the frozen E179 GPU producers.
"""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

MAX_METADATA_BYTES = 1 << 20
MAX_EXPORT_BYTES = 32 << 20
MAX_ARTIFACTS = 256
DEPENDENCY = dict(path='utils/rollout_process_supervisor.py', bytes=34068,
    sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')
TRANSIENT_DIRECT_NAMES = frozenset(('worker_resources.json.pending', 'worker_report.json.pending'))
PENDING_BYTE_CEILINGS = {'worker_resources.json.pending': 4096, 'worker_report.json.pending': MAX_METADATA_BYTES}
REPLACE_ATTEMPTS = 5
REPLACE_WAIT_SECONDS = (.005, .010, .020, .040)
RETRY_WINERRORS = frozenset((5, 32, 33))


class SharedMetadataError(ValueError):
    pass


class SharedMetadataReplaceError(SharedMetadataError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _windows():
    return os.name == 'nt'


def bounded_replace_metadata(candidate, target, *, deadline, owned_stop_reader,
                             clock=time.monotonic, sleep=time.sleep, replace=os.replace):
    receipt = {}
    try:
        return _bounded_replace_metadata(candidate, target, deadline=deadline,
            owned_stop_reader=owned_stop_reader, clock=clock, sleep=sleep, replace=replace, receipt=receipt)
    except BaseException as failure:
        # Cancellation in validation, STOP reader, clock or waiting preserves
        # original exception type and all I/O evidence collected so far.
        if not isinstance(failure, SharedMetadataReplaceError):
            receipt['status'] = 'REPLACE_INTERRUPTED'
            failure.metadata_replace_receipt = receipt
        raise


def _bounded_replace_metadata(candidate, target, *, deadline, owned_stop_reader,
                              clock, sleep, replace, receipt):
    """One metadata publication, at most five calls inside its original deadline.

    Delete-sharing readers do not promise that MoveFileEx can replace a held
    destination. Only Windows 5/32/33 permit this same I/O to wait 5/10/20/40ms.
    The STOP reader is called directly, never through telemetry/monitor.check.
    This function does not restart a worker, model call, budget or task.
    """
    receipt.update(status='REPLACE_PENDING', deadline=deadline, attempts=[], waits=[],
        maximum_attempts=REPLACE_ATTEMPTS, requested_wait_seconds=list(REPLACE_WAIT_SECONDS),
        automatic_task_retries=0, budget_extension=False)
    def refuse(message):
        receipt['status'] = 'REPLACE_REJECTED'
        receipt['reason'] = message
        raise SharedMetadataReplaceError(message, receipt)
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        refuse('Finite positive original absolute deadline required')
    if not callable(owned_stop_reader): refuse('Direct owned STOP reader required')
    def check():
        now = clock()
        if type(now) not in (int, float) or not math.isfinite(now): refuse('Finite monotonic clock required')
        if now >= deadline: refuse('Original absolute deadline exhausted')
        stopped = owned_stop_reader()
        if type(stopped) is not bool: refuse('Typed direct owned STOP observation required')
        if stopped: refuse('Owned STOP requested')
        return now
    check()
    target = Path(target).absolute(); candidate = Path(candidate).absolute()
    if target.name not in ('worker_resources.json', 'worker_report.json') or candidate != target.with_name(target.name+'.pending'):
        refuse('Exact sibling canonical/pending metadata names required')
    maximum = PENDING_BYTE_CEILINGS[candidate.name]
    # Both paths and their parents are plain regular bounded metadata. No
    # JSON format/size/type failure receives a Windows I/O retry.
    try:
        _plain(target); _plain(candidate)
        original = read_bytes(target, maximum=maximum)
        proposed = read_bytes(candidate, maximum=maximum)
        parse_json_bytes(original, maximum=maximum); parse_json_bytes(proposed, maximum=maximum)
    except (OSError, SharedMetadataError) as failure:
        refuse('Metadata precondition rejected: '+repr(failure))
    receipt.update(candidate=str(candidate), target=str(target), candidate_bytes=len(proposed),
        candidate_sha256=hashlib.sha256(proposed).hexdigest(), original_bytes=len(original),
        original_sha256=hashlib.sha256(original).hexdigest())
    for index in range(REPLACE_ATTEMPTS):
        started = check()
        row = dict(index=index+1, started_monotonic=started)
        receipt['attempts'].append(row)
        try:
            replace(candidate, target)
        except OSError as failure:
            row.update(status='OS_ERROR', type=type(failure).__name__, errno=failure.errno,
                winerror=getattr(failure, 'winerror', None), message=str(failure))
            row['finished_monotonic'] = clock()
            if not _windows() or row['winerror'] not in RETRY_WINERRORS:
                refuse('Non-retryable metadata replace error')
            if index+1 == REPLACE_ATTEMPTS: refuse('Five metadata replace attempts exhausted')
            now = check(); delay = REPLACE_WAIT_SECONDS[index]
            if now+delay >= deadline: refuse('Original deadline cannot contain fixed metadata wait')
            waited = dict(after_attempt=index+1, requested_seconds=delay, started_monotonic=now)
            receipt['waits'].append(waited)
            sleep(delay)
            waited['finished_monotonic'] = clock()
            check()
        except BaseException as failure:
            row.update(status='INTERRUPTED', type=type(failure).__name__, message=repr(failure))
            receipt['status'] = 'REPLACE_INTERRUPTED'
            # Preserve cancellation type while making its attempted I/O evidence available.
            failure.metadata_replace_receipt = receipt
            raise
        else:
            row['status'] = 'REPLACED'
            row['finished_monotonic'] = clock()
            check()
            receipt['status'] = 'REPLACED'
            receipt['same_io_retries'] = len(receipt['attempts'])-1
            return receipt


def require(value, message):
    if not value: raise SharedMetadataError(message)


def _limit(value, ceiling=MAX_METADATA_BYTES):
    require(type(value) is int and 0 < value <= ceiling, 'Fixed typed metadata/export ceiling')
    return value


def _regular(info):
    return stat.S_ISREG(info.st_mode) and not (getattr(info, 'st_file_attributes', 0) & 0x400)


def _plain(path):
    path = Path(path).absolute()
    require(path.resolve() == path, 'Plain resolved metadata path')
    for member in (path, *path.parents):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not (getattr(info, 'st_file_attributes', 0) & 0x400),
            'Symlink/reparse metadata path rejected')
    return path


def _opener():
    """Only an explicit reader loads and checks the frozen stdlib dependency."""
    root = Path(__file__).resolve().parents[1]
    source = root/DEPENDENCY['path']
    info = source.lstat()
    require(_regular(info) and info.st_size == DEPENDENCY['bytes'], 'Frozen opener source shape')
    raw = source.read_bytes()
    require(len(raw) == DEPENDENCY['bytes'] and hashlib.sha256(raw).hexdigest() == DEPENDENCY['sha256'],
        'Frozen delete-sharing opener source identity')
    if str(root) not in sys.path: sys.path.insert(0, str(root))
    module = importlib.import_module('utils.rollout_process_supervisor')
    require(Path(module.__file__).resolve() == source, 'Concrete frozen opener module path')
    return module._open_read_descriptor


def _descriptor_stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


class Snapshot:
    def __init__(self, stream, maximum, before):
        self._stream = stream; self._maximum = maximum; self._before = before; self._used = False

    def read_bytes(self):
        require(not self._used and not self._stream.closed, 'One read per live bounded descriptor snapshot')
        self._used = True
        raw = self._stream.read(self._maximum + 1)
        after = os.fstat(self._stream.fileno())
        require(_regular(after) and after.st_size <= self._maximum and len(raw) <= self._maximum,
            'Snapshot regular type and limit+1 growth ceiling')
        require(_descriptor_stamp(after) == _descriptor_stamp(self._before) and len(raw) == after.st_size,
            'Same descriptor changed or was incompletely read')
        return raw

    def read_json(self):
        return parse_json_bytes(self.read_bytes(), maximum=self._maximum)


@contextmanager
def shared_snapshot(path, *, maximum=MAX_METADATA_BYTES):
    maximum = _limit(maximum)
    path = _plain(path)
    info = path.lstat()
    require(_regular(info) and info.st_size <= maximum, 'Bounded regular metadata before descriptor open')
    descriptor = _opener()(path)
    stream = None
    try:
        before = os.fstat(descriptor)
        require(_regular(before) and before.st_size <= maximum, 'Bounded regular opened descriptor')
        stream = os.fdopen(descriptor, 'rb'); descriptor = None
        yield Snapshot(stream, maximum, before)
    finally:
        if stream is not None: stream.close()
        if descriptor is not None: os.close(descriptor)


def read_bytes(path, *, maximum=MAX_METADATA_BYTES):
    with shared_snapshot(path, maximum=maximum) as snapshot: return snapshot.read_bytes()


def _json_value(value, depth=0):
    require(depth <= 64, 'Bounded JSON nesting')
    kind = type(value)
    if value is None or kind in (str, bool): return
    if kind is int: require(len(str(abs(value))) <= 20, 'Bounded integer metadata')
    elif kind is float: require(math.isfinite(value), 'Finite JSON number')
    elif kind is list:
        for item in value: _json_value(item, depth+1)
    elif kind is dict:
        require(all(type(key) is str for key in value), 'String JSON keys')
        for item in value.values(): _json_value(item, depth+1)
    else: raise SharedMetadataError('Strict JSON values')


def parse_json_bytes(raw, *, maximum=MAX_METADATA_BYTES):
    maximum = _limit(maximum)
    require(type(raw) is bytes and len(raw) <= maximum, 'Bounded raw UTF8 metadata bytes')
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    def integer(value):
        require(len(value.lstrip('-')) <= 20, 'Bounded integer metadata')
        return int(value)
    def floating(value):
        result = float(value); require(math.isfinite(result), 'Finite JSON floating number'); return result
    def constant(value): raise SharedMetadataError('Nonfinite JSON constant')
    try:
        value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
            parse_int=integer, parse_float=floating, parse_constant=constant)
        _json_value(value)
        return value
    except (UnicodeError, ValueError, RecursionError) as failure:
        raise SharedMetadataError('Strict bounded UTF8 JSON: '+str(failure)) from failure


def read_json(path, *, maximum=MAX_METADATA_BYTES):
    return parse_json_bytes(read_bytes(path, maximum=maximum), maximum=maximum)


def encoded_bytes_snapshot(output, *, maximum=MAX_EXPORT_BYTES):
    """Conservative scan: only the two direct pending files may vanish.

    Canonical/unknown disappearance rejects. A vanished declared pending file
    reserves its fixed metadata ceiling (resources 4096, report 1MiB). Present
    pending files must obey that ceiling; observed bytes are never discounted.
    This poll cannot reconstruct arbitrary unobserved/deleted historical files.
    No writer or task is retried, and the 256-artifact ceiling remains fixed.
    """
    maximum = _limit(maximum, MAX_EXPORT_BYTES)
    output = _plain(output)
    require(output.is_dir(), 'Plain output directory')
    total = count = 0
    for path in output.rglob('*'):
        try:
            info = path.lstat()
        except FileNotFoundError:
            require(path.parent == output and path.name in TRANSIENT_DIRECT_NAMES,
                'Canonical/unknown enumerated artifact disappeared')
            count += 1
            total += PENDING_BYTE_CEILINGS[path.name]
            require(count <= MAX_ARTIFACTS and total <= maximum,
                'Fixed artifact/export ceiling including vanished pending metadata reserve')
            continue
        require(not stat.S_ISLNK(info.st_mode) and not (getattr(info, 'st_file_attributes', 0) & 0x400),
            'Output symlink/reparse rejected')
        if stat.S_ISDIR(info.st_mode): continue
        require(_regular(info), 'Only regular output artifacts')
        if path.parent == output and path.name in TRANSIENT_DIRECT_NAMES:
            require(info.st_size <= PENDING_BYTE_CEILINGS[path.name], 'Declared pending metadata byte ceiling')
        count += 1; total += info.st_size
        require(count <= MAX_ARTIFACTS and total <= maximum, 'Fixed artifact/export ceiling')
    return total


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe', action='store_true')
    parser.parse_args(argv)
    print(json.dumps(dict(status='STATIC_SHARED_METADATA_DESCRIPTION_ONLY',
        metadata_maximum_bytes=MAX_METADATA_BYTES, artifact_maximum_count=MAX_ARTIFACTS,
        export_maximum_bytes=MAX_EXPORT_BYTES, frozen_opener=DEPENDENCY,
        pending_disappearance_names=sorted(TRANSIENT_DIRECT_NAMES),
        pending_byte_ceilings=PENDING_BYTE_CEILINGS,
        replace_maximum_attempts=REPLACE_ATTEMPTS, replace_wait_seconds=list(REPLACE_WAIT_SECONDS),
        retry_windows_errors=sorted(RETRY_WINERRORS), existing_canonical_required=True,
        reader_guarantees_held_destination_replace=False,
        file_reads=0, file_writes=0, process_launches=0, model_calls=0, cuda_calls=0,
        arrays_decoded=False, checkpoint_read=False, automatic_retries=0,
        frozen_gpu_producers_modified=False), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
