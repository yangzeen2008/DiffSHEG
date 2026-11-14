"""Bounded metadata snapshots with delete-sharing; imports/default perform no I/O.

Explicit reads reuse the frozen native descriptor opener. A concurrently
replaced directory entry may produce either complete old or complete new
bytes. Snapshot custody belongs to the descriptor, not a path-stat identity.
This version supplies the E180 production metadata publication boundary.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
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
_ISOLATED_NATIVE_MODULE = None


class SharedMetadataError(ValueError):
    pass


class SharedMetadataReplaceError(SharedMetadataError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _check_publication(deadline, owned_stop_reader, clock):
    require(type(deadline) in (int, float) and math.isfinite(deadline) and deadline > 0,
        'Finite positive original absolute deadline required')
    require(callable(owned_stop_reader), 'Direct owned STOP reader required')
    now = clock()
    require(type(now) in (int, float) and math.isfinite(now), 'Finite monotonic clock required')
    require(now < deadline, 'Original absolute deadline exhausted')
    stopped = owned_stop_reader()
    require(type(stopped) is bool and not stopped, 'Typed direct owned STOP must be false')
    return now


def _attach_publication(failure, receipt):
    receipt['status'] = 'PUBLICATION_FAILED_OR_INTERRUPTED'
    receipt['failure_type'] = type(failure).__name__
    receipt['failure_message'] = repr(failure)
    if isinstance(failure, SharedMetadataReplaceError):
        receipt['publication_io'] = failure.receipt
    elif hasattr(failure, 'metadata_replace_receipt'):
        receipt['publication_io'] = failure.metadata_replace_receipt
    failure.metadata_publish_receipt = receipt


def bounded_link_metadata(candidate, target, *, deadline, owned_stop_reader,
                          clock=time.monotonic, sleep=time.sleep, link=os.link, unlink=os.unlink):
    """First canonical publication is exclusive; a foreign existing file survives.

    Only the same link I/O can retry Windows 5/32/33, with the fixed four waits.
    Failed post-link checks revoke only this candidate's inode while pending
    exists. After pending was unlinked, own canonical remains failed raw
    evidence. There is no worker/model retry or deadline renewal.
    """
    receipt = dict(status='LINK_PENDING', deadline=deadline, attempts=[], waits=[],
        maximum_attempts=REPLACE_ATTEMPTS, requested_wait_seconds=list(REPLACE_WAIT_SECONDS),
        automatic_task_retries=0, budget_extension=False, pending_unlink='NOT_ENTERED',
        own_canonical_cleanup='NOT_REQUIRED')
    identity = None; linked = False
    try:
        _check_publication(deadline, owned_stop_reader, clock)
        target = Path(target).absolute(); candidate = Path(candidate).absolute()
        require(target.name in ('worker_resources.json', 'worker_report.json')
            and candidate == target.with_name(target.name+'.pending'),
            'Exact sibling canonical/pending metadata names required')
        _plain(target.parent); _plain(candidate)
        require(not target.exists() and not target.is_symlink(), 'First canonical metadata already exists')
        maximum = PENDING_BYTE_CEILINGS[candidate.name]
        proposed = read_bytes(candidate, maximum=maximum); parse_json_bytes(proposed, maximum=maximum)
        info = candidate.lstat(); identity = (info.st_dev, info.st_ino)
        receipt.update(candidate=str(candidate), target=str(target), candidate_bytes=len(proposed),
            candidate_sha256=hashlib.sha256(proposed).hexdigest(), original_bytes=None, original_sha256=None)
        for index in range(REPLACE_ATTEMPTS):
            row = dict(index=index+1, started_monotonic=_check_publication(deadline, owned_stop_reader, clock))
            receipt['attempts'].append(row)
            try:
                # os.link never replaces an existing destination, including one
                # created between the absence check and this call.
                link(candidate, target)
            except OSError as failure:
                row.update(status='OS_ERROR', type=type(failure).__name__, errno=failure.errno,
                    winerror=getattr(failure, 'winerror', None), message=str(failure))
                row['finished_monotonic'] = _finite_clock(clock)
                require(_windows() and row['winerror'] in RETRY_WINERRORS,
                    'Non-retryable first metadata link error')
                require(index+1 < REPLACE_ATTEMPTS, 'Five metadata link attempts exhausted')
                now = _check_publication(deadline, owned_stop_reader, clock)
                delay = REPLACE_WAIT_SECONDS[index]
                require(now+delay < deadline, 'Original deadline cannot contain fixed metadata wait')
                wait = dict(after_attempt=index+1, requested_seconds=delay, started_monotonic=now)
                receipt['waits'].append(wait); sleep(delay)
                wait['finished_monotonic'] = _finite_clock(clock)
                _check_publication(deadline, owned_stop_reader, clock)
            except BaseException as failure:
                row.update(status='INTERRUPTED', type=type(failure).__name__, message=repr(failure))
                raise
            else:
                # Record successful I/O before any callback can interrupt.
                linked = True; row['status'] = 'LINKED'
                row['finished_monotonic'] = _finite_clock(clock)
                _check_publication(deadline, owned_stop_reader, clock)
                current = candidate.lstat()
                require((current.st_dev, current.st_ino) == identity, 'Own pending inode custody before unlink')
                receipt['pending_unlink'] = 'ENTERED'; unlink(candidate)
                receipt['pending_unlink'] = 'UNLINKED'
                _check_publication(deadline, owned_stop_reader, clock)
                receipt.update(status='LINKED', same_io_retries=len(receipt['attempts'])-1)
                return receipt
    except BaseException as failure:
        if linked and receipt['pending_unlink'] == 'UNLINKED':
            receipt['own_canonical_cleanup'] = 'RETAINED_FAILED_RAW_CANONICAL_AFTER_PENDING_UNLINK'
        elif linked:
            try:
                current = target.lstat()
                if (current.st_dev, current.st_ino) == identity:
                    try:
                        pending_info = candidate.lstat()
                    except FileNotFoundError:
                        receipt['own_canonical_cleanup'] = 'RETAINED_FAILED_RAW_CANONICAL_OWN_PENDING_ABSENT'
                    else:
                        if (pending_info.st_dev, pending_info.st_ino) == identity:
                            receipt['own_canonical_cleanup'] = 'ENTERED'; os.unlink(target)
                            receipt['own_canonical_cleanup'] = 'UNLINKED_OWN_CANONICAL'
                        else:
                            receipt['own_canonical_cleanup'] = 'RETAINED_FAILED_RAW_CANONICAL_FOREIGN_PENDING'
                else:
                    receipt['own_canonical_cleanup'] = 'FOREIGN_INODE_UNTOUCHED'
            except FileNotFoundError:
                receipt['own_canonical_cleanup'] = 'ALREADY_ABSENT'
            except BaseException as cleanup_failure:
                receipt['own_canonical_cleanup'] = 'CLEANUP_FAILED'
                receipt['cleanup_failure'] = repr(cleanup_failure)
        receipt['status'] = 'LINK_FAILED_OR_INTERRUPTED'
        receipt['failure_type'] = type(failure).__name__; receipt['failure_message'] = repr(failure)
        failure.metadata_replace_receipt = receipt
        raise


def _finite_clock(clock):
    now = clock()
    require(type(now) in (int, float) and math.isfinite(now), 'Finite monotonic clock required')
    return now


def publish_json_metadata(target, value, *, deadline, owned_stop_reader, first_only=False,
                          clock=time.monotonic, sleep=time.sleep, fsync=os.fsync,
                          replace=os.replace, link=os.link, unlink=os.unlink):
    """Bounded exclusive pending write and one first-link or replacement operation.

    Candidate bytes and actual write/fsync/publication I/O states are attached
    to every exception, including cancellation. Remaining failed pending files survive.
    Success has no pending artifact. Imports and default never call this API.
    """
    receipt = dict(status='PUBLICATION_PENDING', deadline=deadline,
        automatic_task_retries=0, budget_extension=False, write=dict(status='NOT_ENTERED'))
    try:
        _check_publication(deadline, owned_stop_reader, clock)
        require(type(first_only) is bool, 'Typed first-only publication mode')
        target = Path(target).absolute()
        require(target.name in ('worker_resources.json', 'worker_report.json'), 'Closed canonical metadata names')
        _plain(target.parent)
        pending = target.with_name(target.name+'.pending'); maximum = PENDING_BYTE_CEILINGS[pending.name]
        # Validation occurs before any pending file is created.
        raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')
        parse_json_bytes(raw, maximum=maximum)
        require(not pending.exists() and not pending.is_symlink(), 'Exclusive pending metadata required')
        existing = target.exists()
        require(not first_only or not existing, 'First-only metadata refuses existing canonical')
        receipt.update(target=str(target), candidate=str(pending), mode='REPLACE' if existing else 'FIRST_LINK',
            candidate_bytes=len(raw), candidate_sha256=hashlib.sha256(raw).hexdigest())
        _check_publication(deadline, owned_stop_reader, clock)
        row = receipt['write']; row['status'] = 'OPEN_ENTERED'
        with pending.open('xb') as stream:
            info = os.fstat(stream.fileno()); row.update(status='OPENED', device=info.st_dev, inode=info.st_ino)
            row['write_entered'] = True; count = stream.write(raw)
            row.update(bytes_written=count, status='WRITTEN')
            require(count == len(raw), 'Complete bounded metadata write')
            stream.flush(); row['flushed'] = True; row['fsync_entered'] = True
            fsync(stream.fileno()); row.update(fsynced=True, status='FSYNCED')
        _check_publication(deadline, owned_stop_reader, clock)
        io = (bounded_replace_metadata(pending, target, deadline=deadline, owned_stop_reader=owned_stop_reader,
                  clock=clock, sleep=sleep, replace=replace) if existing else
              bounded_link_metadata(pending, target, deadline=deadline, owned_stop_reader=owned_stop_reader,
                  clock=clock, sleep=sleep, link=link, unlink=unlink))
        receipt['publication_io'] = io
        _check_publication(deadline, owned_stop_reader, clock)
        require(not pending.exists(), 'Successful metadata publication leaves no pending file')
        receipt['status'] = 'PUBLISHED'
        return receipt
    except BaseException as failure:
        _attach_publication(failure, receipt)
        raise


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
            row['finished_monotonic'] = _finite_clock(clock)
            if not _windows() or row['winerror'] not in RETRY_WINERRORS:
                refuse('Non-retryable metadata replace error')
            if index+1 == REPLACE_ATTEMPTS: refuse('Five metadata replace attempts exhausted')
            now = check(); delay = REPLACE_WAIT_SECONDS[index]
            if now+delay >= deadline: refuse('Original deadline cannot contain fixed metadata wait')
            waited = dict(after_attempt=index+1, requested_seconds=delay, started_monotonic=now)
            receipt['waits'].append(waited)
            sleep(delay)
            waited['finished_monotonic'] = _finite_clock(clock)
            check()
        except BaseException as failure:
            row.update(status='INTERRUPTED', type=type(failure).__name__, message=repr(failure))
            receipt['status'] = 'REPLACE_INTERRUPTED'
            # Preserve cancellation type while making its attempted I/O evidence available.
            failure.metadata_replace_receipt = receipt
            raise
        else:
            row['status'] = 'REPLACED'
            row['finished_monotonic'] = _finite_clock(clock)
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
    global _ISOLATED_NATIVE_MODULE
    root = Path(__file__).resolve().parents[1]
    source = root/DEPENDENCY['path']
    info = source.lstat()
    require(_regular(info) and info.st_size == DEPENDENCY['bytes'], 'Frozen opener source shape')
    raw = source.read_bytes()
    require(len(raw) == DEPENDENCY['bytes'] and hashlib.sha256(raw).hexdigest() == DEPENDENCY['sha256'],
        'Frozen delete-sharing opener source identity')
    # A resource publication precedes the deliberately fresh inference loader.
    # Execute only the hash-bound stdlib source in a private module object;
    # never initialize or occupy the models/datasets/utils package namespace.
    if _ISOLATED_NATIVE_MODULE is None:
        spec = importlib.util.spec_from_file_location('_diffsheg_e180_metadata_native_opener_v5', source)
        require(spec is not None and spec.loader is not None, 'Concrete frozen opener module spec')
        module = importlib.util.module_from_spec(spec)
        # Execute these exact already-bound bytes, without consulting/writing
        # a pyc cache or rereading another path through a package loader.
        exec(compile(raw, str(source), 'exec', dont_inherit=True), module.__dict__)
        _ISOLATED_NATIVE_MODULE = module
    module = _ISOLATED_NATIVE_MODULE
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
        retry_windows_errors=sorted(RETRY_WINERRORS), existing_canonical_required=False,
        first_publication='EXCLUSIVE_PENDING_FSYNC_LINK_UNLINK',
        reader_guarantees_held_destination_replace=False,
        file_reads=0, file_writes=0, process_launches=0, model_calls=0, cuda_calls=0,
        arrays_decoded=False, checkpoint_read=False, automatic_retries=0,
        historical_gpu_producers_modified=False, production_integration_version=5), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
