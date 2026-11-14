"""Explicit metadata-only identity pass; never issues an execution capability.

Every invocation observes each directory once and each file twice. The directory
set is local to that invocation. Raw hashes remain declarations: this helper
does not read file contents, validate a runtime profile, or replace raw custody.
Ancestry observations are not an atomic filesystem snapshot or a sandbox.
"""
from pathlib import Path
import stat

SOURCE_FIELDS = ('device', 'inode', 'size', 'mtime_ns', 'ctime_ns')
RUNTIME_FIELDS = ('device', 'inode', 'size', 'mtime_ns')
SOURCE_FILE_CAP = 1 << 20
SOURCE_TOTAL_CAP = 16 << 20
RUNTIME_IMAGE_CAP = 16 << 20
RUNTIME_RELATIVE_FILES = frozenset({
    '.venv/pyvenv.cfg',
    '.venv/Lib/site-packages/psutil/__init__.py',
    '.venv/Lib/site-packages/psutil/_common.py',
    '.venv/Lib/site-packages/psutil/_ntuples.py',
    '.venv/Lib/site-packages/psutil/_psutil_windows.pyd',
    '.venv/Lib/site-packages/psutil/_pswindows.py',
})


class IdentityPassError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise IdentityPassError(message)


def _path(value, *, absolute_allowed=False):
    _require(type(value) is str and value and '\x00' not in value, 'Plain declared path')
    path = Path(value)
    _require('..' not in path.parts, 'No parent traversal')
    if path.is_absolute():
        _require(absolute_allowed and str(path) == value, 'Canonical absolute runtime image path')
    else:
        _require(not path.drive and ':' not in value and '\\' not in value
            and path.as_posix() == value and value not in ('.', ''), 'Canonical relative declared path')
    return path


def _binding(value, *, runtime=False):
    _require(type(value) is dict and set(value) == {'path', 'bytes', 'sha256'}, 'Closed raw binding metadata')
    path = _path(value['path'], absolute_allowed=runtime)
    cap = RUNTIME_IMAGE_CAP if path.is_absolute() else SOURCE_FILE_CAP
    _require(type(value['bytes']) is int and 0 <= value['bytes'] <= cap
        and (value['bytes'] > 0 or (not runtime and value['path'] == 'utils/__init__.py')),
        'Original declared per-file raw byte limit')
    digest = value['sha256']
    _require(type(digest) is str and len(digest) == 64
        and all(c in '0123456789abcdef' for c in digest), 'Declared lowercase raw SHA-256')
    return path


def _validated_plan(source_rows, runtime_files, root):
    # All input validation is pure and finishes before the first lstat.
    _require(type(root) in (str, type(Path())), 'Explicit plain root, without PathLike callbacks')
    root = Path(root)
    _require(root.is_absolute() and '..' not in root.parts, 'Absolute lexical root')
    _require(type(source_rows) is list and 0 < len(source_rows) <= 128, 'Bounded complete source list')
    _require(type(runtime_files) is list and len(runtime_files) == 8, 'Exactly eight base-runtime rows')
    plan, source_paths, runtime_paths = [], [], []
    source_bytes = 0
    for row in source_rows:
        _require(type(row) is dict and set(row) == {'binding', 'identity'}, 'Closed source row')
        path = _binding(row['binding'])
        _require(not path.is_absolute() and row['binding']['path'].endswith('.py'), 'Relative Python source')
        identity = row['identity']
        _require(type(identity) is dict and set(identity) == set(SOURCE_FIELDS)
            and all(type(identity[k]) is int and identity[k] > 0
                for k in ('device', 'inode', 'mtime_ns', 'ctime_ns'))
            and type(identity['size']) is int and identity['size'] == row['binding']['bytes'],
            'Original five-field source identity')
        source_paths.append(row['binding']['path'])
        source_bytes += row['binding']['bytes']
        plan.append((root/path, dict(identity), SOURCE_FIELDS, 'source'))
    _require(source_paths == sorted(set(source_paths)) and source_bytes <= SOURCE_TOTAL_CAP,
        'Sorted unique sources and original aggregate raw source limit')
    for row in runtime_files:
        _require(type(row) is dict
            and set(row) == {'binding', 'path', 'device', 'inode', 'size', 'mtime_ns'}, 'Closed runtime row')
        path = _binding(row['binding'], runtime=True)
        _require(type(row['path']) is str and row['path'] == row['binding']['path']
            and all(type(row[k]) is int and row[k] > 0 for k in RUNTIME_FIELDS)
            and row['size'] == row['binding']['bytes'], 'Original four-field runtime identity')
        runtime_paths.append(row['path'])
        plan.append((path if path.is_absolute() else root/path,
            {key: row[key] for key in RUNTIME_FIELDS}, RUNTIME_FIELDS, 'runtime'))
    _require(runtime_paths == sorted(set(runtime_paths)), 'Sorted unique runtime paths')
    relative = {name for name in runtime_paths if not Path(name).is_absolute()}
    images = [Path(name) for name in runtime_paths if Path(name).is_absolute()]
    _require(relative == RUNTIME_RELATIVE_FILES and len(images) == 2
        and {path.name for path in images} == {'python.exe', 'python39.dll'}
        and images[0].parent == images[1].parent, 'Original six runtime files and adjacent base images')
    _require(len({item[0] for item in plan}) == len(plan), 'No file aliases or overlapping source/runtime paths')
    return tuple(plan), source_bytes


def _plain(info, *, directory):
    _require(not stat.S_ISLNK(info.st_mode)
        and not getattr(info, 'st_file_attributes', 0) & 0x400, 'No links or reparse points')
    _require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
        'Plain directory ancestry' if directory else 'Regular bound file')


def _identity(info, fields):
    values = dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns)
    if 'ctime_ns' in fields:
        values['ctime_ns'] = info.st_ctime_ns
    return values


def identity_pass(source_rows, runtime_files, *, root):
    """Check all declared identities with only within-pass directory deduplication."""
    plan, source_bytes = _validated_plan(source_rows, runtime_files, root)
    checked_directories = set()
    file_calls = 0
    for path, expected, fields, kind in plan:
        for directory in reversed(path.parents):
            if directory not in checked_directories:
                _plain(directory.lstat(), directory=True)
                checked_directories.add(directory)
        first = path.lstat()
        file_calls += 1
        _plain(first, directory=False)
        _require(_identity(first, fields) == expected, 'Original '+kind+' identity before final check')
        final = path.lstat()
        file_calls += 1
        _plain(final, directory=False)
        _require(_identity(final, fields) == expected, 'Original '+kind+' final identity')
    return dict(status='PASS_METADATA_IDENTITIES_ONLY', source_files=len(source_rows), runtime_files=len(runtime_files),
        directory_lstat_calls=len(checked_directories), file_lstat_calls=file_calls,
        total_lstat_calls=len(checked_directories)+file_calls, declared_source_bytes=source_bytes,
        source_identity_fields=list(SOURCE_FIELDS), runtime_identity_fields=list(RUNTIME_FIELDS),
        directory_cache_scope='CURRENT_PASS_ONLY', raw_sha256_verified=False,
        metadata_only=True, actual_authority=False, execution_ready=False)


def describe():
    """Pure metadata; an import or description does not inspect a path."""
    return dict(schema='development_sampling_identity_pass_v1', metadata_only=True, actual_authority=False,
        execution_ready=False, directory_cache_scope='CURRENT_PASS_ONLY', file_lstat_calls_per_file=2,
        source_max_files=128, source_file_cap_bytes=SOURCE_FILE_CAP, source_total_cap_bytes=SOURCE_TOTAL_CAP,
        runtime_files=8, runtime_image_cap_bytes=RUNTIME_IMAGE_CAP, raw_sha256_verified=False,
        source_identity_fields=list(SOURCE_FIELDS), runtime_identity_fields=list(RUNTIME_FIELDS),
        filesystem_snapshot_atomic=False)
