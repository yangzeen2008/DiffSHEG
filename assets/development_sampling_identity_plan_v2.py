"""Precompiled string-path identity declarations, never execution authority.

Compilation reuses every frozen identity_pass_v1 validation before any lstat.
Only immutable lexical paths, expected values, and declared hashes survive
compilation. Every check performs the original directory-first-use observations
and both fresh file observations in their original order. No observed metadata
survives a pass, and raw hashes remain unverified declarations.

For the declared CPython 3.9 runtime, ordinary Path.lstat delegates to
os.lstat(Path); this candidate precomputes the same str(Path) and calls
os.lstat(str) directly. It changes the Python dispatch seam, not the requested
filesystem operation. Path.lstat monkeypatches, custom pathlib accessors, and
trusted-module mutation are outside that equivalence claim. Tracebacks point to
this implementation; underlying filesystem exceptions are not caught or changed.
The private exact-type registry prevents ordinary token reconstruction, not
trusted-module modification; it is not a sandbox or a raw custody capability.
"""
from collections import namedtuple
import os
import weakref

from assets import development_sampling_identity_pass_v1 as original

SCHEMA = 'development_sampling_identity_plan_v2'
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
        return dict(schema=SCHEMA, status='COMPILED_DECLARATIONS_ONLY', root=record.root,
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
    """Validate once and freeze strings and messages without inspecting files."""
    validated, source_bytes = original._validated_plan(source_rows, runtime_files, root)
    operations, declarations = [], []
    seen_directories = set()
    source_count = len(source_rows)
    for index, (path, expected, fields, kind) in enumerate(validated):
        for directory in reversed(path.parents):
            if directory not in seen_directories:
                operations.append(('directory', str(directory), (), False, '', ''))
                seen_directories.add(directory)
        frozen_expected = tuple(expected[field] for field in fields)
        operations.append(('file', str(path), frozen_expected, kind == 'source',
                           'Original ' + kind + ' identity before final check',
                           'Original ' + kind + ' final identity'))
        row = source_rows[index] if kind == 'source' else runtime_files[index - source_count]
        binding = row['binding']
        declarations.append((kind, binding['path'], binding['bytes'], binding['sha256'],
                             fields, frozen_expected))
    token = IdentityPlan(_factory_key)
    # Strings, tuples, integers, and bools are declarations, never stat results/readers.
    _records[token] = _Compiled(tuple(operations), tuple(declarations), source_count,
                               source_bytes, str(original.Path(root)), len(seen_directories))
    return token


def check_plan(plan):
    """Observe the original metadata order with fresh os.lstat string-path calls."""
    record = _registered(plan)
    lstat = os.lstat
    directory_calls = 0
    file_calls = 0
    for operation, path, expected, source, before_message, final_message in record.operations:
        if operation == 'directory':
            original._plain(lstat(path), directory=True)
            directory_calls += 1
            continue
        first = lstat(path)
        file_calls += 1
        original._plain(first, directory=False)
        first_values = (first.st_dev, first.st_ino, first.st_size, first.st_mtime_ns)
        if source:
            first_values += (first.st_ctime_ns,)
        original._require(first_values == expected, before_message)
        final = lstat(path)
        file_calls += 1
        original._plain(final, directory=False)
        final_values = (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns)
        if source:
            final_values += (final.st_ctime_ns,)
        original._require(final_values == expected, final_message)
    return dict(status='PASS_METADATA_IDENTITIES_ONLY', source_files=record.source_count, runtime_files=8,
        directory_lstat_calls=directory_calls, file_lstat_calls=file_calls,
        total_lstat_calls=directory_calls + file_calls, declared_source_bytes=record.source_bytes,
        source_identity_fields=list(original.SOURCE_FIELDS), runtime_identity_fields=list(original.RUNTIME_FIELDS),
        directory_cache_scope='CURRENT_PASS_ONLY', raw_sha256_verified=False,
        metadata_only=True, actual_authority=False, execution_ready=False)


def describe():
    """Describe declaration-only compilation without filesystem I/O or checking."""
    receipt = original.describe()
    receipt.update(schema=SCHEMA, plan_cache_scope='LEXICAL_DECLARATIONS_ONLY_NO_CROSS_PASS_OBSERVATIONS',
        observed_metadata_stored=False, compile_reads_file_contents=False,
        per_pass_validation_repeated=False, raw_hashes_are_declarations_only=True,
        private_registry_is_sandbox=False, path_dispatch='os.lstat(str)',
        immutable_path_strings_precompiled=True, failure_messages_precompiled=True,
        filesystem_operation_order_unchanged=True, pathname_accessor_monkeypatch_equivalence=False,
        underlying_lstat_errors_caught=False)
    return receipt
