"""Unwired export size candidate with shared lexical walk-base construction.

This preserves v1's metadata-read order and one-call, first-use directory
observation policy. Each file still has a fresh lstat, a fresh non-following
stat, and a fresh final stat. A walk base's absolute Path and its lexical
ancestor tuple are shared by that base's child names; neither holds metadata.
The ancestor tuple is constructed only after a child's pair has succeeded.
No cache survives the call, and no raw content, native resource, model, GPU,
reference, or training authority is obtained. This is not an atomic snapshot.
"""
import os
from pathlib import Path
import stat

from assets import development_sampling_export_size_v1 as original

SCHEMA = 'development_sampling_export_size_v2'
ExportSizeError = original.ExportSizeError
_require = original._require


def describe():
    """Return the candidate's scope without observing a directory."""
    return dict(schema=SCHEMA, candidate_only=True, production_wired=False,
        scope='EXPLICIT_DIRECTORY_METADATA_SIZE_ONLY', actual_authority=False,
        arrays_decoded=False, model_calls=0, gpu_calls=0, process_launches=0,
        persistent_cache=False, directory_cache='ONE_CALL_FIRST_USE_ONLY',
        lexical_cache='ONE_WALK_BASE_WITHIN_ONE_CALL_METADATA_FREE',
        file_observations=['lstat', 'stat_follow_symlinks_false', 'final_stat'],
        atomic_snapshot=False, repeated_directory_observation_equivalent=False)


class _WalkBase:
    """Metadata-free lexical paths shared only by one yielded walk base."""

    def __init__(self, base):
        self.path = Path(base).absolute()
        self._child_ancestors = None

    def child(self, name):
        return self.path / name

    def child_ancestors(self):
        if self._child_ancestors is None:
            self._child_ancestors = (self.path,) + tuple(self.path.parents)
        return self._child_ancestors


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


def _ancestry(path, seen_directories, walk_base=None):
    parents = path.parents if walk_base is None else walk_base.child_ancestors()
    for parent in parents:
        if parent in seen_directories:
            continue
        info = _pair(parent)
        _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory ancestry')
        seen_directories.add(parent)


def _directory(path, seen_directories, walk_base=None):
    if path in seen_directories:
        return
    _pair(path)
    _ancestry(path, seen_directories, walk_base)
    info = path.stat()
    _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory')
    seen_directories.add(path)


def _file(path, seen_directories, walk_base=None):
    _pair(path)
    _ancestry(path, seen_directories, walk_base)
    info = path.stat()
    _require(stat.S_ISREG(info.st_mode), 'Expected regular file')
    return info


def export_bytes(directory):
    """Sum final metadata sizes with v1's pending-file exception rule.

Direct directory traversal/check failures propagate. Any FileNotFoundError
during observation of a name containing ``.pending`` is skipped, including a
FileNotFoundError from its ancestry. The walk and reads are not an atomic
filesystem snapshot. Empty walk bases do not construct unused lexical paths.
    """
    directory = Path(directory).absolute()
    seen_directories = set()
    _directory(directory, seen_directories)
    total = 0
    for base, dirs, names in os.walk(directory, followlinks=False):
        walk_base = None
        for name in dirs:
            if walk_base is None:
                walk_base = _WalkBase(base)
            _directory(walk_base.child(name), seen_directories, walk_base)
        for name in names:
            if walk_base is None:
                walk_base = _WalkBase(base)
            path = walk_base.child(name)
            try:
                total += _file(path, seen_directories, walk_base).st_size
            except FileNotFoundError:
                _require('.pending' in name,
                         'Only journal pending publication may disappear')
    return total
