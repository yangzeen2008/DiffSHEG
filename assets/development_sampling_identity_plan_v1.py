"""Precompiled lexical identity declarations, never execution authority.

Compilation reuses every frozen identity_pass_v1 validation before any lstat.
Only immutable paths, expected field values, and declared hash strings survive
compilation. Each check observes every declared directory once in the original
first-use order and every file twice. No observed metadata survives a pass.
The private exact-type registry prevents ordinary token reconstruction, not
trusted-module modification; it is not a sandbox or a raw custody capability.
"""
from collections import namedtuple
import weakref

from assets import development_sampling_identity_pass_v1 as original

SCHEMA = 'development_sampling_identity_plan_v1'
IdentityPlanError = original.IdentityPassError
_factory_key = object()
_records = weakref.WeakKeyDictionary()
_Compiled = namedtuple('_Compiled', 'operations declarations source_count source_bytes root directory_count')


class IdentityPlan:
    """Opaque reusable declarations; no filesystem observation is stored here."""
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        original._require(cls is IdentityPlan and key is _factory_key,
                          'Identity plan requires its concrete pure compiler')
        return super().__new__(cls)

    def receipt(self):
        record = _registered(self)
        rows = []
        for kind, path, byte_count, digest, fields, expected in record.declarations:
            rows.append(dict(kind=kind, binding=dict(path=path, bytes=byte_count, sha256=digest),
                             identity=dict(zip(fields, expected))))
        return dict(schema=SCHEMA, status='COMPILED_DECLARATIONS_ONLY', root=str(record.root),
            declarations=rows, source_files=record.source_count, runtime_files=8,
            declared_source_bytes=record.source_bytes, directory_first_use_count=record.directory_count,
            metadata_only=True, actual_authority=False, execution_ready=False,
            raw_sha256_verified=False, observed_metadata_stored=False,
            plan_cache_scope='LEXICAL_DECLARATIONS_ONLY_NO_CROSS_PASS_OBSERVATIONS')


def _registered(plan):
    original._require(type(plan) is IdentityPlan and plan in _records,
                      'Exact compiler-registered identity declarations required')
    return _records[plan]


def compile_plan(source_rows, runtime_files, *, root):
    """Validate once and retain immutable lexical steps, without inspecting files."""
    validated, source_bytes = original._validated_plan(source_rows, runtime_files, root)
    root_path = original.Path(root)
    operations, declarations = [], []
    seen_directories = set()
    source_count = len(source_rows)
    for index, (path, expected, fields, kind) in enumerate(validated):
        for directory in reversed(path.parents):
            if directory not in seen_directories:
                operations.append(('directory', directory, (), (), 'directory'))
                seen_directories.add(directory)
        frozen_expected = tuple(expected[field] for field in fields)
        operations.append(('file', path, frozen_expected, fields, kind))
        row = source_rows[index] if kind == 'source' else runtime_files[index - source_count]
        binding = row['binding']
        declarations.append((kind, binding['path'], binding['bytes'], binding['sha256'],
                             fields, frozen_expected))
    token = IdentityPlan(_factory_key)
    # All record members are immutable declarations, never stat results or readers.
    _records[token] = _Compiled(tuple(operations), tuple(declarations), source_count,
                               source_bytes, root_path, len(seen_directories))
    return token


def _values(info, fields):
    values = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if fields == original.SOURCE_FIELDS:
        values += (info.st_ctime_ns,)
    return values


def check_plan(plan):
    """Observe the original metadata order afresh, without recompiling declarations."""
    record = _registered(plan)
    directory_calls = 0
    file_calls = 0
    for operation, path, expected, fields, kind in record.operations:
        if operation == 'directory':
            original._plain(path.lstat(), directory=True)
            directory_calls += 1
            continue
        first = path.lstat()
        file_calls += 1
        original._plain(first, directory=False)
        original._require(_values(first, fields) == expected,
                          'Original ' + kind + ' identity before final check')
        final = path.lstat()
        file_calls += 1
        original._plain(final, directory=False)
        original._require(_values(final, fields) == expected, 'Original ' + kind + ' final identity')
    return dict(status='PASS_METADATA_IDENTITIES_ONLY', source_files=record.source_count, runtime_files=8,
        directory_lstat_calls=directory_calls, file_lstat_calls=file_calls,
        total_lstat_calls=directory_calls + file_calls, declared_source_bytes=record.source_bytes,
        source_identity_fields=list(original.SOURCE_FIELDS), runtime_identity_fields=list(original.RUNTIME_FIELDS),
        directory_cache_scope='CURRENT_PASS_ONLY', raw_sha256_verified=False,
        metadata_only=True, actual_authority=False, execution_ready=False)


def describe():
    """Declare the compiler's scope without filesystem I/O or implicit checking."""
    receipt = original.describe()
    receipt.update(schema=SCHEMA, plan_cache_scope='LEXICAL_DECLARATIONS_ONLY_NO_CROSS_PASS_OBSERVATIONS',
        observed_metadata_stored=False, compile_reads_file_contents=False,
        per_pass_validation_repeated=False, raw_hashes_are_declarations_only=True,
        private_registry_is_sandbox=False)
    return receipt
