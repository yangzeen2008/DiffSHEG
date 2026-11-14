"""E189 explicit CPU physical-bank loader with original material custody.

Import/default uses only the standard library and performs no I/O. The explicit
loader requires a registered v2 raw-material observation before reading bank,
card or the byte-bound validator. It grants no model, device or GPU authority.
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
from types import ModuleType
import weakref
import zipfile

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_material_adapter_v1'
VALIDATOR = dict(path='assets/development_condition_bank_v1.py', bytes=9546,
    sha256='fea0a8989aa72097e6dbc675cae4d47a1fd4ee43ebd19833b151eb6fa40da748')
MAX_BANK_BYTES = 32 << 20
MAX_CARD_BYTES = 1 << 20
MAX_HEADER_BYTES = 16384
CHUNK_BYTES = 1 << 20
FIXED_CLIPS = ('1_wayne_0_114_114', '2_scott_0_104_104',
               '3_solomon_0_81_81', '4_lawrence_0_87_87')
BANK_SPEC = {
    'audio': ('<f4', (4,16,36266)), 'mel': ('<f4', (4,16,34,128)),
    'hubert': ('<f4', (4,16,34,1024)), 'speaker': ('<i4', (4,16,1)),
    'target': ('<f4', (4,16,34,192)), 'target_joined': ('<f4', (4,184,192)),
    'raw_gt_axis_angle': ('<f8', (4,184,141)), 'raw_gt_face': ('<f8', (4,184,51)),
    'aa_mean': ('<f4', (141,)), 'aa_std': ('<f4', (141,)),
    'face_mean': ('<f4', (51,)), 'face_std': ('<f4', (51,)),
    'official_aa_mean': ('<f8', (141,)), 'official_aa_std': ('<f8', (141,)),
    'official_face_mean': ('<f8', (51,)), 'official_face_std': ('<f8', (51,)),
}


class AdapterError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AdapterError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, *, directory=False):
    for parent in (*reversed(path.parents), path):
        info = parent.lstat()
        require(not parent.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Original CPU bank paths reject symbolic links and reparse ancestors')
        require(stat.S_ISDIR(info.st_mode) if parent != path or directory else stat.S_ISREG(info.st_mode),
                'Plain original CPU bank directory or regular file required')
    require(info.st_ino > 0, 'Original CPU bank inode required')
    return info


def _read_bound(root, item, maximum, check):
    """Guarded bounded original-inode byte read, independent of NumPy decoding."""
    binding = item['binding']; relative = binding['path']
    require(type(relative) is str and relative and ':' not in relative and '\\' not in relative
            and not relative.startswith('/') and all(p not in ('', '.', '..') for p in relative.split('/')),
            'Canonical original bank path required')
    require(type(binding['bytes']) is int and 0 < binding['bytes'] <= maximum,
            'Separate bank/card/validator raw byte cap required')
    path = root / relative
    check(); observed = _identity(_plain(path)); check()
    require(observed == item['identity'], 'Original bank/card/validator identity changed before read')
    chunks = []; remaining = binding['bytes']
    check()
    with path.open('rb') as stream:
        check()
        require(_identity(os.fstat(stream.fileno())) == observed,
                'Original bank/card/validator changed between observation and open')
        while remaining:
            check(); raw = stream.read(min(CHUNK_BYTES, remaining)); check()
            require(type(raw) is bytes and 0 < len(raw) <= min(CHUNK_BYTES, remaining),
                    'Bounded bank/card/validator stream ended early')
            chunks.append(raw); remaining -= len(raw)
        check()
        require(_identity(os.fstat(stream.fileno())) == observed,
                'Original bank/card/validator changed during guarded read')
        check()
    check()
    require(_identity(_plain(path)) == observed, 'Original bank/card/validator replaced after guarded read')
    raw = b''.join(chunks)
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Original bank/card/validator raw hash differs')
    check()
    return raw


def _validator_item(root, check):
    check(); identity = _identity(_plain(root / VALIDATOR['path'])); check()
    require(identity['size'] == VALIDATOR['bytes'], 'Fixed physical bank validator size differs')
    return dict(binding=copy.deepcopy(VALIDATOR), identity=identity)


def _strict_card(raw):
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate bank card JSON key')
            result[key] = value
        return result
    def integer(raw_value):
        require(len(raw_value.lstrip('-')) <= 20, 'Bounded bank card JSON integer')
        return int(raw_value)
    def floating(raw_value):
        value = float(raw_value)
        require(math.isfinite(value), 'Finite bank card JSON number')
        return value
    try:
        value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_int=integer,
            parse_float=floating, parse_constant=lambda x: (_ for _ in ()).throw(AdapterError('Nonfinite bank card JSON')))
        _canonical(value)
        require(type(value) is dict and value.get('schema') == 'e175_development_condition_bank_v1',
                'Fixed E175 CPU bank card schema required')
        return value
    except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError) as error:
        if isinstance(error, AdapterError):
            raise
        raise AdapterError('Strict bounded bank card JSON required') from error


def _npy_header(stream, item, expected):
    first = stream.read(8)
    require(len(first) == 8 and first[:6] == b'\x93NUMPY', 'Numeric NPY magic required')
    version = first[6:]
    require(version in (b'\x01\x00', b'\x02\x00'), 'Only bounded ASCII NPY v1/v2 required')
    width = 2 if version == b'\x01\x00' else 4
    length_raw = stream.read(width)
    require(len(length_raw) == width, 'Complete bounded NPY header length required')
    length = struct.unpack('<H' if width == 2 else '<I', length_raw)[0]
    require(0 < length <= MAX_HEADER_BYTES, 'NPY header exceeds its independent cap')
    header_raw = stream.read(length)
    require(len(header_raw) == length, 'Complete bounded NPY header required')
    try:
        parsed = ast.parse(header_raw.decode('ascii').strip(), mode='eval')
        require(isinstance(parsed.body, ast.Dict) and len(parsed.body.keys) == 3,
                'Exact NPY header dictionary without duplicate keys required')
        keys = [ast.literal_eval(key) for key in parsed.body.keys]
        require(len(set(keys)) == 3 and set(keys) == {'descr','fortran_order','shape'},
                'Closed NPY header fields required')
        header = ast.literal_eval(parsed)
    except (UnicodeError, SyntaxError, ValueError, TypeError, RecursionError) as error:
        if isinstance(error, AdapterError):
            raise
        raise AdapterError('Plain bounded literal NPY header required') from error
    dtype, shape = expected
    require(type(header['descr']) is str and header['descr'] == dtype,
            'Exact little endian numeric NPY dtype required; object/pickle is refused')
    require(header['fortran_order'] is False and type(header['shape']) is tuple
            and all(type(d) is int for d in header['shape']) and header['shape'] == shape,
            'Exact C order fixed NPY shape required')
    bytes_expected = math.prod(shape) * int(dtype[-1])
    require(item.file_size == 8 + width + length + bytes_expected,
            'Declared NPY member must equal its exact header and array byte count')
    return dict(name=item.filename, dtype=dtype, shape=list(shape), array_bytes=bytes_expected,
                header_bytes=8 + width + length, compression_method=item.compress_type,
                compressed_bytes=item.compress_size, decoded_member_bytes=item.file_size)


def _preflight(raw, check):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BANK_BYTES, 'Bounded encoded bank bytes required')
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, EOFError, OSError, struct.error) as error:
        raise AdapterError('Bounded numeric NPZ central metadata rejected') from error
    with archive:
        members = archive.infolist()
        require(len(members) == 16 and {m.filename for m in members} == {n + '.npy' for n in BANK_SPEC},
                'Exact sixteen unique numeric NPZ bank members required')
        require(not archive.comment, 'Unbound NPZ archive comments refused')
        total = 0; rows = []
        for item in members:
            # Guards are deliberately outside archive-error handling: the
            # original STOP/deadline/resource exception remains primary.
            check()
            require(not item.is_dir() and not item.flag_bits & ~0x800
                    and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                    'Only unencrypted bounded STORED/DEFLATED numeric NPZ members required')
            spec = BANK_SPEC[item.filename[:-4]]
            data_bytes = math.prod(spec[1]) * int(spec[0][-1])
            require(0 < item.compress_size <= len(raw) and data_bytes < item.file_size
                    <= data_bytes + MAX_HEADER_BYTES + 12,
                    'Independent declared decompression and header bound exceeded')
            total += item.file_size
            require(total <= MAX_BANK_BYTES, 'Aggregate decoded bank member bytes exceed 32 MiB')
            try:
                with archive.open(item, 'r') as stream:
                    row = _npy_header(stream, item, spec)
            except (zipfile.BadZipFile, EOFError, OSError, struct.error) as error:
                raise AdapterError('Bounded numeric NPZ local-header metadata rejected') from error
            rows.append(row)
            check()
        return dict(member_count=16, total_decoded_member_bytes=total,
                    total_array_bytes=sum(r['array_bytes'] for r in rows), members=rows)


_factory_key = object()
_records = weakref.WeakKeyDictionary()


class VerifiedBank:
    """Registered immutable CPU array snapshot; never an execution capability."""
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is VerifiedBank and key is _factory_key, 'Concrete physical bank loader required')
        return super().__new__(cls)

    def receipt(self):
        return copy.deepcopy(_record(self)['receipt'])


def _record(token):
    require(type(token) is VerifiedBank and token in _records,
            'Original registered CPU VerifiedBank required; JSON, callbacks and booleans cannot substitute')
    return _records[token]


def load_verified_bank(custody, *, root, check):
    """Explicit CPU bank decode. Raw checkpoint decoding/model work is absent."""
    from assets import development_sampling_full_material_v2 as material
    # Registry verification precedes NumPy import, root metadata and file reads.
    require(type(custody) is material.MaterialCustody, 'Original v2 CPU material custody required')
    original_root = material.custody_root(custody)
    original = custody.receipt()
    require(callable(check), 'Explicit CPU operation check required; it does not issue authority')
    require(isinstance(root, (str, Path)) and Path(root).absolute() == original_root,
            'Original registered material root must match the bank adapter root')
    require(original['actual_authority'] is False and original['arrays_decoded'] is False
            and original['raw_checkpoint_bytes_verified'] is True,
            'A live raw CPU material observation is required before bank decoding')
    check()
    bank_item = material.verify_file(custody, 'bank', root=original_root, check=check)
    card_item = material.verify_file(custody, 'card', root=original_root, check=check)
    validator_item = _validator_item(original_root, check)
    bank_raw = _read_bound(original_root, bank_item, MAX_BANK_BYTES, check)
    card_raw = _read_bound(original_root, card_item, MAX_CARD_BYTES, check)
    validator_raw = _read_bound(original_root, validator_item, MAX_CARD_BYTES, check)
    card = _strict_card(card_raw)
    bank_binding = {k: bank_item['binding'][k] for k in ('path','bytes','sha256')}
    require(card.get('bank') == bank_binding and type(card.get('clips')) is list
            and len(card['clips']) == 4 and type(card.get('array_audit')) is dict,
            'Original bank/card source and complete physical audit join required')
    require(type(card.get('model_calls')) is int and card['model_calls'] == 0
            and type(card.get('cuda_calls')) is int and card['cuda_calls'] == 0,
            'CPU input card cannot describe generated model/GPU observations')
    if original['fixture_only'] is False:
        require(tuple(row.get('clip') for row in card['clips']) == FIXED_CLIPS
                and all(row.get('original_split') == 'train' and row.get('split') == 'train'
                        for row in card['clips']), 'Exact four fixed real train source nominations required')
    archive_receipt = _preflight(bank_raw, check)
    check()
    # Compile exactly verified source bytes; repository pyc/package loaders are
    # not involved in the physical validator import.
    validator = ModuleType('_diffsheg_e189_bound_bank_validator')
    validator.__file__ = str(original_root / VALIDATOR['path'])
    exec(compile(validator_raw, validator.__file__, 'exec', dont_inherit=True), validator.__dict__)
    check()
    import numpy as np
    dtype_names = {'float32':'<f4', 'float64':'<f8', 'int32':'<i4'}
    require({name: (dtype_names[dtype], shape)
             for name, (dtype, shape) in validator.BANK_SPEC.items()} == BANK_SPEC,
            'Byte-bound validator and independent archive shape/dtype specs differ')
    check()
    with np.load(io.BytesIO(bank_raw), allow_pickle=False, max_header_size=MAX_HEADER_BYTES) as arrays:
        require(set(arrays.files) == set(BANK_SPEC) and len(arrays.files) == 16, 'Exact decoded bank keys required')
        bank = {}
        for name in BANK_SPEC:
            check(); bank[name] = arrays[name]; check()
    check()
    audit = validator.validate_bank(bank, card['clips'])
    check()
    require(_canonical(audit) == _canonical(card['array_audit']),
            'Current complete physical bank audit differs from original bound card')
    immutable = {}
    for name, value in bank.items():
        check()
        # Immutable bytes backing prevents a caller from turning writeability
        # back on. Each retrieval reconstructs an independent metadata view.
        immutable[name] = (value.tobytes(order='C'), value.dtype.str, tuple(value.shape))
        check()
    material.verify_file(custody, 'bank', root=original_root, check=check)
    material.verify_file(custody, 'card', root=original_root, check=check)
    _read_bound(original_root, validator_item, MAX_CARD_BYTES, check)
    require(material.custody_root(custody) == original_root
            and custody.receipt()['profile_sha256'] == original['profile_sha256'],
            'Original material registry/profile changed during bank decoding')
    receipt = dict(schema=SCHEMA, status='CPU_PHYSICAL_TRAIN_BANK_VERIFIED_NO_EXECUTION_AUTHORITY',
        fixture_only=original['fixture_only'], material_profile_sha256=original['profile_sha256'],
        original_bank=copy.deepcopy(bank_item), original_card=copy.deepcopy(card_item),
        original_validator=copy.deepcopy(validator_item), validator_compiled_from_verified_original_bytes=True,
        repository_pyc_used=False, archive=archive_receipt, physical_array_audit=copy.deepcopy(audit),
        array_field_count=16, arrays_decoded=True, physical_bank_array_audit_verified=True,
        immutable_array_snapshot=True, original_files_rechecked_before_return=True,
        complete_checkpoint_rehash_in_adapter=False, checkpoint_deserialized=False,
        encoder_current_verified=False, model_material_current_verified=False, model_imported=False,
        actual_authority=False, gpu_capability_issued=False, real_backend_admitted=False,
        real_reference_admitted=False, execution_ready=False, native_clock_observed=False,
        cuda_api_calls=0, process_launches=0, model_calls=0, optimizer_updates=0,
        training_authorized=False, sealed_holdout_read=False, target_evidence_renewed=False,
        original_owner_extended=False, automatic_retries=0, budget_extension=False)
    receipt['numpy_runtime_observation'] = dict(version=str(np.__version__),
        module_path=str(getattr(np, '__file__', '')), complete_binary_dependency_closure_verified=False,
        scope='Installed CPU NumPy version/path only; no full binary or native dependency closure assertion')
    check()
    token = VerifiedBank(_factory_key)
    _records[token] = dict(arrays=immutable, receipt=receipt)
    return token


def verified_arrays(token):
    """Immutable validated CPU snapshot, not proof of current files or authority."""
    record = _record(token)
    import numpy as np
    return {name: np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape)
            for name, (raw, dtype, shape) in record['arrays'].items()}


def require_real_capability(value):
    raise AdapterError('CPU physical bank snapshots cannot issue concrete native Job, model, GPU or reference authority')


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', physical_bank_array_audit_verified=False,
        fixed_bank_field_count=16, accepted_zip_methods=[0,8], max_bank_bytes=MAX_BANK_BYTES,
        max_card_bytes=MAX_CARD_BYTES, arrays_decoded=False, model_imported=False,
        actual_authority=False, gpu_capability_issued=False, execution_ready=False,
        checkpoint_deserialized=False, model_calls=0, cuda_api_calls=0, process_launches=0,
        optimizer_updates=0, training_authorized=False, sealed_holdout_read=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ['--describe']:
        print(json.dumps(describe(), sort_keys=True)); return 0
    print(json.dumps(dict(status='NOT_ADMITTED', reason='REGISTERED_EXPLICIT_CPU_BANK_LOADER_ONLY',
                         actual_authority=False, execution_ready=False, arrays_decoded=False), sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
