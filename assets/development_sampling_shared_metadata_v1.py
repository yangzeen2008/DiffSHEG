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

MAX_METADATA_BYTES = 1 << 20
MAX_EXPORT_BYTES = 32 << 20
MAX_ARTIFACTS = 256
DEPENDENCY = dict(path='utils/rollout_process_supervisor.py', bytes=34068,
    sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')
TRANSIENT_DIRECT_NAMES = frozenset(('worker_resources.json.pending', 'worker_report.json.pending'))
PENDING_BYTE_CEILINGS = {'worker_resources.json.pending': 4096, 'worker_report.json.pending': MAX_METADATA_BYTES}


class SharedMetadataError(ValueError):
    pass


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
        file_reads=0, file_writes=0, process_launches=0, model_calls=0, cuda_calls=0,
        arrays_decoded=False, checkpoint_read=False, automatic_retries=0,
        frozen_gpu_producers_modified=False), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
