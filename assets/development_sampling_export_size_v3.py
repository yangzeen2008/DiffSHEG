"""Unwired export-size candidate with direct string-path metadata dispatch.

The v2 walk, first-use directory order and three fresh file reads remain.
Only lexical paths are shared within a call. Seen-directory keys remain Path
objects, including Windows case folding. Ordinary os.walk leaf names use a
string join; other names retain Path joining and normalization semantics.
Child ancestor tuples stay lazy until the child's metadata pair succeeds.

For ordinary CPython paths, direct os.lstat/os.stat request the same filesystem
operations as Path.lstat/Path.stat. Custom pathlib accessors, Path subclasses,
method monkeypatches and trusted-module mutation are outside that dispatch
equivalence claim. This is not an atomic snapshot or execution authority.
"""
import os
from pathlib import Path
import stat

from assets import development_sampling_export_size_v2 as original

SCHEMA = 'development_sampling_export_size_v3'
ExportSizeError = original.ExportSizeError
_require = original._require


def describe():
    """Describe the candidate without a walk, metadata read or resource call."""
    return dict(schema=SCHEMA, candidate_only=True, production_wired=False,
        scope='EXPLICIT_DIRECTORY_METADATA_SIZE_ONLY', actual_authority=False,
        arrays_decoded=False, model_calls=0, gpu_calls=0, process_launches=0,
        native_resource_calls=0, persistent_cache=False,
        directory_cache='ONE_CALL_FIRST_USE_ONLY',
        lexical_cache='ONE_WALK_BASE_WITHIN_ONE_CALL_METADATA_FREE',
        seen_directory_keys='PATH_OBJECTS_WITH_PLATFORM_CASE_SEMANTICS',
        file_observations=['lstat', 'stat_follow_symlinks_false', 'final_stat'],
        path_dispatch=['os.lstat(str)', 'os.stat(str, follow_symlinks=False)', 'os.stat(str)'],
        ordinary_walk_leaf_string_join=True, other_names_use_Path_join=True,
        pathname_accessor_monkeypatch_equivalence=False,
        observed_metadata_cached_between_calls=False,
        atomic_snapshot=False, repeated_directory_observation_equivalent=False)


def _ordinary_leaf(name):
    return type(name) is str and name not in ('', '.', '..') and os.sep not in name \
        and (os.altsep is None or os.altsep not in name) \
        and (os.name != 'nt' or ':' not in name)


def _text(path):
    return path if type(path) is str else str(path)


class _WalkBase:
    """One metadata-free base; Path keys and lazy ancestors keep v2 semantics."""
    def __init__(self, base):
        self.path = Path(base).absolute()
        text = str(self.path)
        self._prefix = text if text.endswith(os.sep) else text + os.sep
        self._child_ancestors = None

    def child(self, name):
        if _ordinary_leaf(name):
            return self._prefix + name
        return str(self.path / name)

    def child_ancestors(self):
        if self._child_ancestors is None:
            self._child_ancestors = (self.path,) + tuple(self.path.parents)
        return self._child_ancestors


def _pair(path):
    text = _text(path)
    first = os.lstat(text)
    second = os.stat(text, follow_symlinks=False)
    _require(not stat.S_ISLNK(first.st_mode)
             and not getattr(first, 'st_file_attributes', 0) & 0x400,
             'Plain metadata without symbolic links or reparse points')
    _require(not stat.S_ISLNK(second.st_mode)
             and not getattr(second, 'st_file_attributes', 0) & 0x400,
             'Fresh second metadata without symbolic links or reparse points')
    return second


def _ancestry(path, seen_directories, walk_base=None):
    parents = Path(path).parents if walk_base is None else walk_base.child_ancestors()
    for parent in parents:
        if parent in seen_directories:
            continue
        info = _pair(parent)
        _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory ancestry')
        seen_directories.add(parent)


def _directory(path, seen_directories, walk_base=None):
    key = Path(path)
    if key in seen_directories:
        return
    _pair(path)
    _ancestry(key, seen_directories, walk_base)
    info = os.stat(_text(path))
    _require(stat.S_ISDIR(info.st_mode), 'Expected plain directory')
    seen_directories.add(key)


def _file(path, seen_directories, walk_base=None):
    _pair(path)
    _ancestry(path, seen_directories, walk_base)
    info = os.stat(_text(path))
    _require(stat.S_ISREG(info.st_mode), 'Expected regular file')
    return info


def export_bytes(directory):
    """Observe every v2 metadata boundary afresh, with its pending-name rule.

    Direct directory failures propagate. FileNotFoundError from any part of a
    name containing .pending, including ancestry, remains the only skipped
    file failure. No observed value or directory census survives this call.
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
