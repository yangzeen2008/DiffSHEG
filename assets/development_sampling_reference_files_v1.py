"""Private synthetic reference publication and reload, never real authority.

The frozen Journal already supplies the array writer. This adapter adds the
complete file, original-file custody and numeric joins needed by a future
timing loader. Its process-local registry establishes CPU fixture provenance;
it is not protection against hostile in-process monkeypatching. No actual
model, GPU or scientific reference issuing path is connected.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import weakref
import zipfile

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_reference_files_v1'
REFERENCE_NAME = 'normalized_outputs.npz'
REFERENCE_SHAPE = (2, 4, 16, 34, 192)
WINDOW_SHAPE = (4, 34, 192)
SEEDS = (144123, 244123)
ARCHIVED_PRIVATE_DIRECTORY = ROOT / 'logs/e188_full_material_reference_files_20261011/private_fixture_v1/reference'
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 32 << 20
MAX_JSON_BYTES = 128 << 10
MAX_NPY_HEADER = 16384
SEAL_RESERVATION = 256 << 10
_SCOPES = weakref.WeakKeyDictionary()
_TOKENS = weakref.WeakKeyDictionary()


class ReferenceFilesError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ReferenceFilesError(message)


class FixtureScope:
    __slots__ = ('__weakref__',)

    def __new__(cls, *unused, **kwargs):
        raise ReferenceFilesError('Only the private fixture directory factory creates a scope')


class FixtureReference:
    __slots__ = ('__weakref__',)

    def __new__(cls, *unused, **kwargs):
        raise ReferenceFilesError('Only private fixture publication creates a reference token')


def _plain(path, *, directory=False):
    path = Path(path).absolute()
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain path with no symbolic link or reparse ancestor required')
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Original regular directory/file required')
    return info


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _pair(info):
    return (info.st_dev, info.st_ino)


def _state(value, registry, cls):
    # Type and registry membership precede every path or file operation.
    require(type(value) is cls and value in registry, 'Original private fixture registry object required')
    return registry[value]


def create_fixture_scope(directory):
    """Exclusively create an empty private directory, without real array reads."""
    require(type(directory) in (str, Path) or isinstance(directory, Path), 'Explicit private directory path')
    require('..' not in Path(directory).parts, 'Parent traversal is forbidden for a private fixture directory')
    directory = Path(directory).absolute()
    require(directory != ROOT and (not directory.is_relative_to(ROOT) or directory == ARCHIVED_PRIVATE_DIRECTORY),
            'Workspace research paths are forbidden; only the fresh E188 private fixture path is allowed')
    _plain(directory.parent, directory=True)
    require(not directory.exists() and not directory.is_symlink(), 'Fresh exclusive private directory required')
    directory.mkdir()
    info = _plain(directory, directory=True)
    require(not any(directory.iterdir()), 'New fixture directory must be empty')
    token = object.__new__(FixtureScope)
    _SCOPES[token] = dict(directory=directory, original_pair=_pair(info), publication_attempted=False)
    return token


def fixture_directory(scope):
    state = _state(scope, _SCOPES, FixtureScope)
    require(_pair(_plain(state['directory'], directory=True)) == state['original_pair'], 'Original private directory changed')
    return state['directory']


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise ReferenceFilesError('Finite fixture JSON required') from error


def _binding(name, raw):
    return dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _validate_binding(binding):
    require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}, 'Closed original file binding required')
    name = binding['path']
    require(type(name) is str and Path(name).name == name and '/' not in name and '\\' not in name,
            'Confined fixture basename required')
    require(type(binding['bytes']) is int and 0 < binding['bytes'] <= MAX_FILE_BYTES
            and type(binding['sha256']) is str and len(binding['sha256']) == 64
            and all(c in '0123456789abcdef' for c in binding['sha256']), 'Bounded positive original file binding')
    require(not name.endswith('.json') or binding['bytes'] <= MAX_JSON_BYTES, 'Bounded original JSON before file read')
    return binding


def _read_original(directory, binding, identity=None):
    _validate_binding(binding)
    name = binding['path']
    path = directory / name
    before = _identity(_plain(path))
    require(before['size'] == binding['bytes'], 'Original file size must match binding before opening')
    with path.open('rb') as stream:
        opened = _identity(os.fstat(stream.fileno()))
        raw = stream.read(binding['bytes'] + 1)
        after_handle = _identity(os.fstat(stream.fileno()))
    after = _identity(_plain(path))
    require(before == opened == after_handle == after and (identity is None or before == identity),
            'Original device/inode/size/mtime/ctime changed')
    require(_binding(name, raw) == binding, 'Original encoded file size or SHA changed')
    return raw, before


def _json(raw):
    require(len(raw) <= MAX_JSON_BYTES, 'Bounded private JSON metadata')
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key forbidden')
            result[key] = value
        return result
    try:
        return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ReferenceFilesError('Nonfinite JSON forbidden')))
    except (UnicodeError, ValueError, RecursionError) as error:
        if isinstance(error, ReferenceFilesError):
            raise
        raise ReferenceFilesError('Strict original fixture JSON required') from error


def _preflight_npz(raw, *, member, shape):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_FILE_BYTES, 'Bounded encoded NPZ bytes required')
    require((member, shape) in (('step_50.npy', REFERENCE_SHAPE), ('output.npy', WINDOW_SHAPE)),
            'Only the fixed complete reference or window member is supported')
    # The fixed writer produces one uncompressed member and no archive comment.
    # Bound the central directory before ZipFile constructs any member objects.
    require(len(raw) >= 22 and raw[-22:-18] == b'PK\x05\x06', 'Exact bounded ZIP end record without trailing bytes/comment')
    end = struct.unpack('<4s4H2LH', raw[-22:])
    require(end[1:5] == (0, 0, 1, 1) and end[7] == 0 and 0 < end[5] <= 4096
            and end[6] + end[5] == len(raw) - 22 and raw[:4] == b'PK\x03\x04',
            'Single-member non-split ZIP central directory required')
    nbytes = math.prod(shape) * 4
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            rows = archive.infolist()
            require(len(rows) == 1 and rows[0].filename == member, 'Exact unique NPZ member; duplicates/extra paths forbidden')
            item = rows[0]
            require(not item.flag_bits & 1 and not item.is_dir() and item.header_offset == 0
                    and stat.S_IFMT(item.external_attr >> 16) != stat.S_IFLNK
                    and item.compress_type == zipfile.ZIP_STORED and item.compress_size == item.file_size
                    and 0 < item.file_size <= nbytes + MAX_NPY_HEADER + 12 and len(item.extra) <= 1024,
                    'Unencrypted ordinary uncompressed bounded numeric member required')
            payload = archive.read(item)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as error:
        raise ReferenceFilesError('Malformed bounded NPZ archive') from error
    require(payload[:6] == b'\x93NUMPY' and len(payload) >= 10, 'NPY numeric member required')
    version = tuple(payload[6:8])
    require(version in ((1, 0), (2, 0)), 'Bounded NPY v1/v2 header only')
    offset = 10 if version == (1, 0) else 12
    require(len(payload) >= offset, 'Complete NPY header length required')
    length = struct.unpack('<H' if offset == 10 else '<I', payload[8:offset])[0]
    require(0 < length <= MAX_NPY_HEADER and offset + length + nbytes == len(payload), 'Exact bounded NPY header and float32 payload length')
    try:
        header = ast.literal_eval(payload[offset:offset+length].decode('latin1').strip())
    except (SyntaxError, ValueError, TypeError, RecursionError) as error:
        raise ReferenceFilesError('Literal numeric NPY header required') from error
    require(type(header) is dict and set(header) == {'descr', 'fortran_order', 'shape'}
            and header['descr'] == '<f4' and header['fortran_order'] is False
            and type(header['shape']) is tuple and header['shape'] == shape
            and all(type(value) is int for value in header['shape']), 'Exact C-order little-endian float32 shape; no object or pickle')
    return dict(member=member, shape=list(shape), dtype='<f4', fortran_order=False,
                decoded_payload_bytes=nbytes, header_bytes=length, arrays_decoded=False)


def preflight_reference(raw):
    """Pure standard-library byte validation; no array decoding or authority."""
    return _preflight_npz(raw, member='step_50.npy', shape=REFERENCE_SHAPE)


def _expected_names(*, final=False):
    names = {'model_identity_before.json', 'chain_01_complete.json', 'chain_02_complete.json'}
    names.update('window_%04d_%s' % (number, suffix) for number in range(1, 34)
                 for suffix in ('started.json', 'complete.json', 'output.npz'))
    if final:
        names.add(REFERENCE_NAME)
    return names


def _validate_records(raws, bindings, *, expected_model_sha):
    model = _json(raws['model_identity_before.json'])
    require(type(model) is dict and model.get('schema') == 'development_sampling_job_support_v1'
            and model.get('fixture_only') is True and model.get('status') == 'STATE_BEFORE_SINGLE_JOB'
            and model.get('state_sha256') == expected_model_sha
            and type(model.get('optimizer_updates')) is int and model['optimizer_updates'] == 0,
            'Original private model-state metadata joins frozen zero-update result')
    windows = []
    schedule = [(144123, 0, 'reference_warmup')]
    schedule += [(seed, index, 'reference') for seed in SEEDS for index in range(16)]
    for number, (seed, index, kind) in enumerate(schedule, 1):
        started_name = 'window_%04d_started.json' % number
        complete_name = 'window_%04d_complete.json' % number
        output_name = 'window_%04d_output.npz' % number
        started = _json(raws[started_name]); complete = _json(raws[complete_name])
        expected = dict(schema='development_sampling_job_support_v1', fixture_only=True, mode='reference',
            window_number=number, steps=50, seed=seed+index, seed_base=seed, window_index=index, kind=kind,
            repetition=None, timed=False, own_generated_history=kind == 'reference', prefix_present=index != 0,
            commit_slice=[0, 30] if index == 0 else [20, 30], lookahead_discarded=4)
        require(type(started) is dict and type(complete) is dict, 'Original complete JSON objects required')
        for document in (started, complete):
            require(all(document.get(key) == value and type(document.get(key)) is type(value)
                        for key, value in expected.items()), 'Exact source/seed/window/50-step schedule required')
        require(started.get('status') == 'WINDOW_STARTED_NOT_COMPLETE'
                and complete.get('status') == 'WINDOW_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW', 'Complete started/output/accepted window required')
        for key, value in (('entered_field_calls_before', (number-1)*200), ('actual_field_calls_before', 0),
                           ('simulated_field_calls_before', (number-1)*200)):
            require(type(started.get(key)) is int and started[key] == value, 'Exact synthetic entered-call schedule')
        require(type(complete.get('entered_field_calls')) is int and complete['entered_field_calls'] == number*200
                and type(complete.get('window_field_calls')) is int and complete['window_field_calls'] == 200,
                'Exact RK4/50 window call join')
        require(complete.get('started') == bindings[started_name] and complete.get('output') == bindings[output_name],
                'Complete JSON binds original started/output files')
        for document in (started, complete):
            prefix = document.get('prefix_raw_sha256')
            require(prefix is None if index == 0 else type(prefix) is str and len(prefix) == 64
                    and all(c in '0123456789abcdef' for c in prefix), 'Cold prefix absent and later own-prefix SHA required')
        require(started.get('prefix_raw_sha256') == complete.get('prefix_raw_sha256'), 'Original immutable prefix SHA join')
        require(type(complete.get('normalized_sha256')) is str and len(complete['normalized_sha256']) == 64
                and all(c in '0123456789abcdef' for c in complete['normalized_sha256']), 'Window normalized SHA required')
        seconds = complete.get('sampling_seconds')
        require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, 'Positive synthetic sampling observation')
        windows.append((started, complete))
    chains = []
    for number, start in enumerate((2, 18), 1):
        row = _json(raws['chain_%02d_complete.json' % number])
        require(type(row) is dict and row.get('schema') == 'development_sampling_job_support_v1'
                and row.get('fixture_only') is True and row.get('status') == 'CHAIN_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW',
                'Original complete private chain JSON')
        for key, value in dict(chain_number=number, steps=50, seed=SEEDS[number-1], kind='reference', repetition=None,
                               timed=False, entered_field_calls=(start+15)*200).items():
            require(row.get(key) == value and type(row.get(key)) is type(value), 'Exact ordered two-seed reference chains')
        require(row.get('windows') == [bindings['window_%04d_complete.json' % i] for i in range(start, start+16)]
                and row.get('window_field_calls') == [200]*16 and all(type(value) is int for value in row['window_field_calls']),
                'Original sixteen complete windows bound exactly once in order')
        require(type(row.get('normalized_sha256')) is str and len(row['normalized_sha256']) == 64
                and all(c in '0123456789abcdef' for c in row['normalized_sha256']), 'Complete chain normalized SHA required')
        chains.append(row)
    return windows, chains


def _capture(directory, bindings, monitor):
    require(type(bindings) is list and 1 <= len(bindings) <= 103, 'Bounded original fixture binding list')
    for row in bindings:
        _validate_binding(row)
    require(sum(row['bytes'] for row in bindings) + SEAL_RESERVATION <= MAX_TOTAL_BYTES,
            'Aggregate original fixture read bytes plus seal reservation exceed 32MiB')
    names = {row['path'] for row in bindings}
    require(names == _expected_names(final=REFERENCE_NAME in names) and len(bindings) == len(names), 'Exact original complete fixture file set required')
    require({path.name for path in directory.iterdir()} == names, 'No extra/untracked fixture files or directories')
    raws = {}; identities = {}
    for binding in sorted(bindings, key=lambda row: row['path']):
        monitor.check('reference_capture_before')
        raw, identity = _read_original(directory, binding)
        raws[binding['path']] = raw; identities[binding['path']] = identity
        monitor.check('reference_capture_after')
    return raws, identities


def publish_fixture_reference(scope, result, journal):
    """Use the original Journal array writer, then bind its complete publication."""
    state = _state(scope, _SCOPES, FixtureScope)
    require(not state['publication_attempted'], 'One explicit fixture publication attempt; no retry/resume')
    state['publication_attempted'] = True
    directory = fixture_directory(scope)
    from assets import development_sampling_job_support_v1 as support
    require(type(journal) is support.Journal and type(journal.monitor) is support.Monitor
            and journal.fixture_only is True and journal.monitor.fixture_only is True
            and journal.mode == 'reference' and journal.directory == directory, 'Original private fixture Journal/Monitor required')
    monitor = journal.monitor
    monitor.check('reference_publication_entry')
    require(journal.window_count == 33 and type(journal.window_count) is int
            and journal.chain_count == 2 and type(journal.chain_count) is int
            and journal.active_window is None and monitor.field_calls == 6600 and type(monitor.field_calls) is int,
            'Complete 33-window/2-chain/6600 synthetic reference with no unknown window required')
    require(type(result) is dict and result.get('fixture_only') is True and result.get('scientific_completion') is False
            and result.get('parent_cleanup_verified') is False and result.get('backend_cleanup_finished') is True
            and result.get('state_unchanged') is True and result.get('gradients_absent') is True
            and type(result.get('optimizer_updates')) is int and result['optimizer_updates'] == 0
            and type(result.get('model_hash_before')) is str and len(result['model_hash_before']) == 64
            and all(c in '0123456789abcdef' for c in result['model_hash_before'])
            and result.get('model_hash_before') == result.get('model_hash_after'), 'Frozen completed private zero-update result required')
    timing = result.get('timing')
    require(type(timing) is dict and timing.get('mode') == 'reference'
            and timing.get('observed_field_calls') == 6600 and type(timing.get('observed_field_calls')) is int
            and timing.get('completed_windows') == 33 and type(timing.get('completed_windows')) is int
            and timing.get('completed_chains') == 2 and type(timing.get('completed_chains')) is int,
            'Completed frozen reference timing metadata required')
    outputs = result.get('normalized_outputs')
    require(type(outputs) is dict and set(outputs) == {'step_50'}, 'Only the complete step_50 reference is published')
    import numpy as np
    value = outputs['step_50']
    require(type(value) is np.ndarray and value.shape == REFERENCE_SHAPE and value.dtype == np.dtype('<f4')
            and value.flags.c_contiguous and not value.flags.f_contiguous and np.isfinite(value).all(),
            'Finite C float32 complete two-seed reference required')
    require(set(journal.paths) == _expected_names() and journal.window_records ==
            [journal.paths['window_%04d_complete.json' % i] for i in range(1,34)] and journal.chain_records ==
            [journal.paths['chain_%02d_complete.json' % i] for i in range(1,3)], 'Original complete Journal publication order required')
    before, _ = _capture(directory, list(journal.paths.values()), monitor)
    _validate_records(before, journal.paths, expected_model_sha=result['model_hash_before'])
    binding = journal.array(REFERENCE_NAME, {'step_50': value})
    require(binding == journal.paths[REFERENCE_NAME], 'Original complete Journal publication binding')
    bindings = copy.deepcopy(sorted(journal.paths.values(), key=lambda row: row['path']))
    raws, identities = _capture(directory, bindings, monitor)
    preflight_reference(raws[REFERENCE_NAME])
    receipt = journal.receipt()
    require(all(row['accepted'] is True and row['status'] == 'DURABLE_REQUIRES_PARENT_REVIEW'
                and not row.get('secondary_cleanup_failures', []) for row in receipt['publications']), 'All original publications durably accepted without close failure')
    for publication in receipt['publications']:
        require(publication['binding'] in bindings and publication['original_file_identity'] ==
                {key: identities[publication['name']][key] for key in ('device','inode')}, 'Original exclusive Journal inode join')
    total = sum(row['bytes'] for row in bindings)
    require(total + SEAL_RESERVATION <= MAX_TOTAL_BYTES and monitor.raw_export_bytes == total + SEAL_RESERVATION,
            'All encoded fixture bytes plus original parent seal reservation counted inside 32MiB')
    token = object.__new__(FixtureReference)
    _TOKENS[token] = dict(scope=scope, directory=directory, bindings=bindings, identities=identities,
        directory_identity=_identity(_plain(directory, directory=True)), monitor=monitor,
        descriptor=copy.deepcopy(monitor.descriptor), encoded_file_bytes=total, model_state_sha=result['model_hash_before'])
    return token


def _recheck(state):
    require(state['monitor'].fixture_only is True and state['monitor'].descriptor == state['descriptor'], 'Original fixture owner budget cannot be renewed')
    require(_identity(_plain(state['directory'], directory=True)) == state['directory_identity'], 'Original sealed directory device/inode/size/mtime/ctime changed')
    require({path.name for path in state['directory'].iterdir()} == _expected_names(final=True), 'Original exact private file set changed')
    raws = {}
    for binding in state['bindings']:
        state['monitor'].check('reference_reload_custody_before')
        raws[binding['path']], _ = _read_original(state['directory'], binding, state['identities'][binding['path']])
        state['monitor'].check('reference_reload_custody_after')
    return raws


def _decode(raw, name, np):
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=MAX_NPY_HEADER) as archive:
            require(archive.files == [name], 'Original unique numeric array key')
            value = archive[name].copy(order='C')
    except (ValueError, TypeError, EOFError, OSError, zipfile.BadZipFile) as error:
        if isinstance(error, ReferenceFilesError):
            raise
        raise ReferenceFilesError('Bounded private float32 NPZ decode failed') from error
    require(value.dtype == np.dtype('<f4') and value.flags.c_contiguous and np.isfinite(value).all(), 'Finite C float32 private reference/window required')
    return value


def _sha(value):
    return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def load_fixture_reference(token):
    """Reload only registry-owned new synthetic files; real authority stays closed."""
    state = _state(token, _TOKENS, FixtureReference)
    monitor = state['monitor']; monitor.check('reference_reload_entry')
    raws = _recheck(state)
    bindings = {row['path']: row for row in state['bindings']}
    records, chains = _validate_records(raws, bindings, expected_model_sha=state['model_state_sha'])
    preflight_reference(raws[REFERENCE_NAME])
    for number in range(1,34):
        _preflight_npz(raws['window_%04d_output.npz' % number], member='output.npy', shape=WINDOW_SHAPE)
    monitor.check('reference_numeric_decode_before')
    import numpy as np
    reference = _decode(raws[REFERENCE_NAME], 'step_50', np)
    require(reference.shape == REFERENCE_SHAPE, 'Complete reference shape after decode')
    for number, (started, complete) in enumerate(records,1):
        value = _decode(raws['window_%04d_output.npz' % number], 'output', np)
        require(value.shape == WINDOW_SHAPE and _sha(value) == complete['normalized_sha256'], 'Window raw numeric bytes join original normalized SHA')
        if number == 1:
            continue
        seed_index, window_index = divmod(number-2,16)
        require(value.tobytes(order='C') == reference[seed_index,:,window_index].tobytes(order='C'), 'Complete reference seed/clip/window order differs from original 32 windows')
        if window_index:
            prefix = reference[seed_index,:,window_index-1,10:30]
            require(value[:,:20].tobytes(order='C') == prefix.tobytes(order='C')
                    and _sha(prefix) == started['prefix_raw_sha256'], 'Bitwise own generated prefix and original prefix SHA required')
    for seed_index, chain in enumerate(chains):
        require(_sha(reference[seed_index]) == chain['normalized_sha256'], 'Complete two-seed chain normalized SHA join')
    monitor.check('reference_numeric_decode_after')
    _recheck(state)
    monitor.check('reference_reload_complete')
    return {'seed%d' % seed: reference[index].copy(order='C') for index, seed in enumerate(SEEDS)}


def fixture_reference_receipt(token):
    state = _state(token, _TOKENS, FixtureReference)
    _recheck(state)
    return dict(schema=SCHEMA, status='PRIVATE_CPU_REFERENCE_FILES_BOUND', fixture_only=True,
        private_fixture_provenance_only=True, hostile_inprocess_monkeypatch_protection=False,
        directory=str(state['directory']), reference_binding=copy.deepcopy(next(row for row in state['bindings'] if row['path'] == REFERENCE_NAME)),
        source_window_files=33, reference_windows=32, reference_chains=2, encoded_file_bytes=state['encoded_file_bytes'],
        reserved_parent_seal_bytes=SEAL_RESERVATION, original_descriptor=copy.deepcopy(state['descriptor']),
        files=[dict(binding=copy.deepcopy(row), identity=copy.deepcopy(state['identities'][row['path']])) for row in state['bindings']],
        directory_identity=copy.deepcopy(state['directory_identity']), actual_authority=False, real_reference_admitted=False,
        actual_gpu_launches=0, model_calls=0, native_calls=0, optimizer_updates=0, training_authorized=False)


def require_real_reference_authority(value):
    raise ReferenceFilesError('Concrete admitted real full-reference authority is not implemented; private fixtures cannot authorize scientific decode or GPU execution')


def load_real_reference(authority, *unused, **kwargs):
    require_real_reference_authority(authority)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_PRIVATE_CPU_FIXTURE_ADAPTER',
        actual_authority=False, real_reference_admitted=False, execution_ready=False,
        arrays_decoded=False, native_calls=0, process_launches=0, model_calls=0,
        optimizer_updates=0, training_authorized=False,
        adapter_gap='complete reference publication and numeric file joins; Journal writer already exists')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv == ['--describe']:
        print(_canonical(describe()))
        return 0
    print(_canonical(dict(status='NOT_ADMITTED', actual_authority=False, real_reference_admitted=False,
                          arrays_decoded=False, native_calls=0, process_launches=0, model_calls=0)))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
