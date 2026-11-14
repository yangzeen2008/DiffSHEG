"""Explicit metadata-only export size candidate, not a production replacement.

Every enumerated file keeps three fresh metadata observations in their original
order: lstat, a second non-following stat, and final stat for kind and size.
Plain directory ancestry is checked only on its first use within one call. The
local directory set does not survive a call and never deduplicates file bytes.
This is a changed directory-observation policy, not an atomic snapshot or an
equivalence claim for the old repeated ancestry observations. No raw content,
native resource, model, GPU, reference, or training authority is obtained here.
"""
import os
from pathlib import Path
import stat

SCHEMA = 'development_sampling_export_size_v1'


class ExportSizeError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise ExportSizeError(message)


def describe():
    """Return the candidate's closed scope without observing a directory."""
    return dict(schema=SCHEMA, candidate_only=True, production_wired=False,
        scope='EXPLICIT_DIRECTORY_METADATA_SIZE_ONLY', actual_authority=False,
        arrays_decoded=False, model_calls=0, gpu_calls=0, process_launches=0,
        persistent_cache=False, directory_cache='ONE_CALL_FIRST_USE_ONLY',
        file_observations=['lstat', 'stat_follow_symlinks_false', 'final_stat'],
        atomic_snapshot=False, repeated_directory_observation_equivalent=False)


def _pair(path):
    first = path.lstat()
    second = os.stat(path, follow_symlinks=False)
    _require(not stat.S_ISLNK(first.st_mode)
             and not getattr(first, 'st_file_attributes', 0) & 0x400,
             'Plain metadata without symbolic links or reparse points')
    _require(not stat.S_ISLNK(second.st_mode)
             and not getattr(second, 'st_file_attributes', 0) & 0x400,
             'Fresh second metadata without symbolic links or reparse points')
    return second


def _ancestry(path, seen_directories):
    for parent in path.parents:
        if parent in seen_directories:
            continue
        info = _pair(parent)
        _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory ancestry')
        seen_directories.add(parent)


def _directory(path, seen_directories):
    if path in seen_directories:
        return
    _pair(path)
    _ancestry(path, seen_directories)
    info = path.stat()
    _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory')
    seen_directories.add(path)


def _file(path, seen_directories):
    _pair(path)
    _ancestry(path, seen_directories)
    info = path.stat()
    _require(stat.S_ISREG(info.st_mode), 'Expected regular file')
    return info


def export_bytes(directory):
    """Sum final metadata sizes, including pending names, with no saved cache.

Direct directory traversal/check failures propagate. As in the existing rule,
any FileNotFoundError during observation of a file name containing ``.pending``
is skipped; the exception's origin, including ancestry, is not distinguished.
The walk and metadata reads are not an atomic filesystem snapshot.
    """
    directory = Path(directory).absolute()
    seen_directories = set()
    _directory(directory, seen_directories)
    total = 0
    for base, dirs, names in os.walk(directory, followlinks=False):
        for name in dirs:
            _directory(Path(base).absolute() / name, seen_directories)
        for name in names:
            path = Path(base).absolute() / name
            try:
                total += _file(path, seen_directories).st_size
            except FileNotFoundError:
                _require('.pending' in name,
                         'Only journal pending publication may disappear')
    return total
