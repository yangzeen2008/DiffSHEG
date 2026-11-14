"""Bounded metadata snapshots with delete-sharing; imports/default perform no I/O.

Explicit reads reuse the frozen native descriptor opener. A concurrently
replaced directory entry may produce either complete old or complete new
bytes. Snapshot custody belongs to the descriptor, not a path-stat identity.
This version supplies the E182 raw-QPC production metadata publication boundary.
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


def _clock_module():
    # The central contract performs the explicit byte-bound private load.
    from assets import development_sampling_qpc_contract_v1 as contract
    return contract.clock_module()


def _guard(descriptor, owned_stop_reader, sample_reader):
    require(callable(sample_reader), 'Explicit raw QPC sample reader required')
    require(callable(owned_stop_reader), 'Direct typed owned STOP reader required')
    from assets import development_sampling_qpc_contract_v1 as contract
    contract.validate_descriptor(descriptor)
    receipt = dict(status='CLOCK_SOURCE_LOAD_NOT_ENTERED', clock_descriptor=dict(descriptor))
    try:
        for label in ('before_source_load', 'after_source_load'):
            receipt[label+'_state'] = 'ENTERED'
            sample = sample_reader()
            receipt.update({label+'_state': 'RETURNED', label: sample})
            now = contract.require_domain(descriptor, sample)
            require(now < descriptor['owner_deadline_tick'], 'Original deadline includes bound clock source loading')
            stopped = owned_stop_reader()
            require(type(stopped) is bool and not stopped, 'Direct typed owned STOP before/after source loading')
            if label == 'before_source_load':
                receipt['status'] = 'CLOCK_SOURCE_LOAD_ENTERED'
                clock = _clock_module()
                receipt['status'] = 'CLOCK_SOURCE_LOAD_RETURNED'
        return clock.Guard(descriptor, sample_reader=sample_reader, owned_stop_reader=owned_stop_reader)
    except BaseException as failure:
        receipt.update(status='CLOCK_SOURCE_LOAD_FAILED_OR_INTERRUPTED', failure_type=type(failure).__name__)
        failure.metadata_clock_source_receipt = receipt
        raise


def _attach_publication(failure, receipt):
    receipt['status'] = 'PUBLICATION_FAILED_OR_INTERRUPTED'
    receipt['failure_type'] = type(failure).__name__
    receipt['failure_message'] = repr(failure)
    if hasattr(failure, 'metadata_replace_receipt'):
        receipt['publication_io'] = failure.metadata_replace_receipt
    if hasattr(failure, 'owned_clock_receipt'):
        receipt['clock_guard_receipt'] = failure.owned_clock_receipt
    failure.metadata_publish_receipt = receipt


def _windows():
    return os.name == 'nt'


def _metadata_preconditions(candidate, target, *, replace, guard, receipt):
    target = Path(target).absolute(); candidate = Path(candidate).absolute()
    require(target.name in ('worker_resources.json', 'worker_report.json')
        and candidate == target.with_name(target.name+'.pending'),
        'Exact sibling canonical/pending metadata names required')
    maximum = PENDING_BYTE_CEILINGS[candidate.name]
    def observe():
        _plain(target.parent); _plain(candidate)
        proposed = read_bytes(candidate, maximum=maximum)
        parse_json_bytes(proposed, maximum=maximum)
        info = candidate.lstat()
        require(_regular(info), 'Owned pending regular inode required')
        original = None
        if replace:
            _plain(target)
            original = read_bytes(target, maximum=maximum)
            parse_json_bytes(original, maximum=maximum)
        else:
            require(not target.exists() and not target.is_symlink(), 'First canonical metadata already exists')
        receipt.update(candidate=str(candidate), target=str(target), candidate_bytes=len(proposed),
            candidate_sha256=hashlib.sha256(proposed).hexdigest(),
            original_bytes=None if original is None else len(original),
            original_sha256=None if original is None else hashlib.sha256(original).hexdigest())
        return info.st_dev, info.st_ino
    return candidate, target, guard.guarded_action('metadata:validate', observe)


def _bounded_metadata_io(candidate, target, *, descriptor, owned_stop_reader,
        sample_reader, sleep, operation, replace, unlink=os.unlink):
    guard = _guard(descriptor, owned_stop_reader, sample_reader)
    receipt = dict(schema='development_sampling_qpc_metadata_io_v1',
        status='REPLACE_PENDING' if replace else 'LINK_PENDING',
        clock_descriptor=guard.descriptor, maximum_attempts=REPLACE_ATTEMPTS,
        requested_wait_seconds=list(REPLACE_WAIT_SECONDS), attempts=[],
        automatic_task_retries=0, budget_extension=False, pending_unlink='NOT_ENTERED',
        own_canonical_cleanup='NOT_REQUIRED')
    linked = False; identity = None
    try:
        guard.check('metadata:initial')
        candidate, target, identity = _metadata_preconditions(candidate, target,
            replace=replace, guard=guard, receipt=receipt)
        def same_io():
            nonlocal linked
            # Record entry before the platform call, and successful return before
            # a raw counter or direct STOP callback can cancel the operation.
            row = dict(index=len(receipt['attempts'])+1, status='ENTERED')
            receipt['attempts'].append(row)
            try:
                operation(candidate, target)
            except OSError as failure:
                row.update(status='OS_ERROR', type=type(failure).__name__, errno=failure.errno,
                    winerror=getattr(failure, 'winerror', None), message=str(failure))
                raise
            except BaseException as failure:
                row.update(status='INTERRUPTED', type=type(failure).__name__, message=repr(failure))
                raise
            else:
                linked = not replace
                row['status'] = 'REPLACED' if replace else 'LINKED'
        clock_io = guard.retry_same_metadata_io(same_io, sleep=sleep, windows=_windows())
        receipt['clock_io_receipt'] = clock_io
        if not replace:
            def unlink_owned_pending():
                current = candidate.lstat()
                require((current.st_dev, current.st_ino) == identity, 'Own pending inode custody before unlink')
                receipt['pending_unlink'] = 'ENTERED'
                unlink(candidate)
                receipt['pending_unlink'] = 'UNLINKED'
            guard.guarded_action('metadata:unlink_own_pending', unlink_owned_pending)
        guard.check('metadata:completed')
        receipt.update(status='REPLACED' if replace else 'LINKED',
            same_io_retries=len(receipt['attempts'])-1, clock_guard_events=guard.events)
        return receipt
    except BaseException as failure:
        # Once a canonical write has returned, it is retained as failed raw
        # evidence if cancellation prevents the bounded pending unlink.
        if linked:
            receipt['own_canonical_cleanup'] = 'RETAINED_FAILED_RAW_CANONICAL'
        receipt.update(status='REPLACE_FAILED_OR_INTERRUPTED' if replace else 'LINK_FAILED_OR_INTERRUPTED',
            failure_type=type(failure).__name__, failure_message=repr(failure), clock_guard_events=guard.events)
        if hasattr(failure, 'owned_clock_io_receipt'):
            receipt['clock_io_receipt'] = failure.owned_clock_io_receipt
        if hasattr(failure, 'owned_clock_native_receipt'):
            receipt['native_clock_failure'] = failure.owned_clock_native_receipt
        failure.metadata_replace_receipt = receipt
        raise


def bounded_link_metadata(candidate, target, *, descriptor, owned_stop_reader,
        sample_reader, sleep=time.sleep, link=os.link, unlink=os.unlink):
    return _bounded_metadata_io(candidate, target, descriptor=descriptor,
        owned_stop_reader=owned_stop_reader, sample_reader=sample_reader, sleep=sleep,
        operation=link, replace=False, unlink=unlink)


def bounded_replace_metadata(candidate, target, *, descriptor, owned_stop_reader,
        sample_reader, sleep=time.sleep, replace=os.replace):
    return _bounded_metadata_io(candidate, target, descriptor=descriptor,
        owned_stop_reader=owned_stop_reader, sample_reader=sample_reader, sleep=sleep,
        operation=replace, replace=True)


def publish_json_metadata(target, value, *, descriptor, owned_stop_reader,
        sample_reader, first_only=False, sleep=time.sleep, fsync=os.fsync,
        replace=os.replace, link=os.link, unlink=os.unlink):
    """One owned publication under the inherited original integer deadline.

    Entry/return facts survive post-I/O cancellation and native counter failure.
    No model, worker, task, deadline or publication namespace is retried.
    """
    guard = _guard(descriptor, owned_stop_reader, sample_reader)
    receipt = dict(schema='development_sampling_qpc_metadata_publish_v1',
        status='PUBLICATION_PENDING', clock_descriptor=guard.descriptor,
        automatic_task_retries=0, budget_extension=False, write=dict(status='NOT_ENTERED'))
    try:
        guard.check('publication:initial')
        require(type(first_only) is bool, 'Typed first-only publication mode')
        target = Path(target).absolute()
        require(target.name in ('worker_resources.json', 'worker_report.json'), 'Closed canonical metadata names')
        def prepare():
            _plain(target.parent)
            pending = target.with_name(target.name+'.pending')
            maximum = PENDING_BYTE_CEILINGS[pending.name]
            raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')
            parse_json_bytes(raw, maximum=maximum)
            require(not pending.exists() and not pending.is_symlink(), 'Exclusive pending metadata required')
            existing = target.exists()
            require(not first_only or not existing, 'First-only metadata refuses existing canonical')
            receipt.update(target=str(target), candidate=str(pending), mode='REPLACE' if existing else 'FIRST_LINK',
                candidate_bytes=len(raw), candidate_sha256=hashlib.sha256(raw).hexdigest())
            return pending, raw, existing
        pending, raw, existing = guard.guarded_action('publication:prepare', prepare)
        row = receipt['write']
        def write_owned_pending():
            row['status'] = 'OPEN_ENTERED'
            with pending.open('xb') as stream:
                info = os.fstat(stream.fileno())
                row.update(status='OPENED', device=info.st_dev, inode=info.st_ino)
                row['write_entered'] = True
                count = stream.write(raw)
                row.update(bytes_written=count, status='WRITTEN')
                require(count == len(raw), 'Complete bounded metadata write')
                guard.check('publication:after_write')
                row['flush_entered'] = True
                stream.flush(); row['flushed'] = True
                guard.check('publication:after_flush')
                row['fsync_entered'] = True
                fsync(stream.fileno()); row.update(fsynced=True, status='FSYNCED')
                guard.check('publication:after_fsync')
        guard.guarded_action('publication:write_pending', write_owned_pending)
        io = (bounded_replace_metadata(pending, target, descriptor=guard.descriptor,
                owned_stop_reader=owned_stop_reader, sample_reader=sample_reader, sleep=sleep, replace=replace)
            if existing else bounded_link_metadata(pending, target, descriptor=guard.descriptor,
                owned_stop_reader=owned_stop_reader, sample_reader=sample_reader, sleep=sleep,
                link=link, unlink=unlink))
        receipt['publication_io'] = io
        guard.guarded_action('publication:verify_pending_absent',
            lambda: require(not pending.exists(), 'Successful metadata publication leaves no pending file'))
        receipt.update(status='PUBLISHED', clock_guard_events=guard.events)
        return receipt
    except BaseException as failure:
        receipt['clock_guard_events'] = guard.events
        _attach_publication(failure, receipt)
        raise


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
        spec = importlib.util.spec_from_file_location('_diffsheg_e182_metadata_native_opener_v6', source)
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


def read_json(path, *, maximum=MAX_METADATA_BYTES, descriptor=None,
              sample_reader=None, owned_stop_reader=None):
    def operation():
        return parse_json_bytes(read_bytes(path, maximum=maximum), maximum=maximum)
    values = (descriptor, sample_reader, owned_stop_reader)
    if all(value is None for value in values):
        return operation()
    require(all(value is not None for value in values), 'Complete raw descriptor and direct readers required')
    return _guard(descriptor, owned_stop_reader, sample_reader).guarded_action('metadata:read_json', operation)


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
        historical_gpu_producers_modified=False, production_integration_version=6), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
