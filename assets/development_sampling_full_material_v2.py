"""Fixed E189 guarded CPU custody of raw full-sampling material files.

The explicit reader hashes bytes; it never decodes an archive/checkpoint/array,
imports inference code, samples a clock, launches a process or grants authority.
Every raw chunk and lifecycle boundary calls the explicit CPU budget observer.
The observer is not native/GPU authority. Raw input bytes have their own limits.
The unchanged 32 MiB output budget is
not an input-checkpoint limit. Import and every CLI path perform no file I/O.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import weakref

ROOT = Path(__file__).absolute().parents[1]
PROFILE_SCHEMA = 'development_sampling_full_material_profile_v2'
RECEIPT_SCHEMA = 'development_sampling_full_material_custody_v2'
CHUNK_BYTES = 1 << 20
CHECKPOINT_MAX_BYTES = 2 << 30
BANK_MAX_BYTES = 32 << 20
SMALL_FILE_MAX_BYTES = 1 << 20
NONCHECKPOINT_MAX_BYTES = 32 << 20
RAW_PASS_MAX_BYTES = CHECKPOINT_MAX_BYTES + NONCHECKPOINT_MAX_BYTES
OUTPUT_EXPORT_MAX_BYTES = 32 << 20
EXPECTED_ENCODER_SHA256 = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
EMPTY_SHA256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'

# These literals were cross-checked against preprobe_v7, admission_v7 and the
# E187 frozen source manifest. No imported module supplies caller authority.
_FIXED_ROWS = (
    ('config', 'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json',
     7033, '6e908f185973bf23be2fb21c8ed90970ef1c53be44fab7bcb2c9bdf8ce0e8011'),
    ('checkpoint', 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar',
     1878148394, '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'),
    ('bank', 'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz',
     16433451, '8878e5760399a9fafd7120bc8409054acf8171f9fe45ae5e75267cfc42703b67'),
    ('card', 'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json',
     201033, 'e52b719ff19a416d97af53565456f7553566c63d07a68ed6db16424cb15a5120'),
    ('legacy_protocol', 'bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/protocol.json',
     37837, 'de75665544ad885f71abc35b6162ff2d1fa7ba775695fdd99ce475083acf63bc'),
    ('e176_protocol', 'logs/e176_development_sampling_preparation_20261011/protocol_v2.json',
     36547, '59700ff6bf84a8cf31618c6c8632047dac2b99af9495cf2ccaff389d5e26c297'),
    ('e176_final', 'logs/e176_development_sampling_preparation_20261011/sampling_preparation_final_receipt_v1.json',
     30280, 'ebbae6dc20cd9b494e13061db1367e2077837fcdd75d72c83ae13cf7bc708bdf'),
    ('source_models_init', 'models/__init__.py',
     334, 'd99327b6d0c3a5ce697674a35635091e55bca18d8d4c5a8d4c3bc3a4e090e034'),
    ('source_models_transformer', 'models/transformer.py',
     34868, '71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df'),
    ('source_models_flow_matching', 'models/flow_matching.py',
     23400, '984d866307318913b2e319e5eb70c2544ba08f8e926ea342eaf11404c07bfe7e'),
    ('source_datasets_init', 'datasets/__init__.py',
     176, '155a3a32ecebd535fbb24bc28dcf9d072d8491706b1444e8c37150c4bd59b232'),
    ('source_datasets_rotation', 'datasets/rotation_converter.py',
     17059, '282b2e40f4895c318a15e9b66a2807485044b50d4e094748b4c18332683c072c'),
    ('source_utils_init', 'utils/__init__.py', 0, EMPTY_SHA256),
    ('source_utils_motion_metrics', 'utils/motion_metrics.py',
     4318, '4df7373312791f69589a65c8a0e624f856654e6121f7db12ce8c983e6536e74f'),
    ('source_utils_rotation_repair', 'utils/rotation_repair.py',
     5642, '3d9435c688b9834ecca4a2eacd8b77f8735e627bd0e65f49fbea2b1a78bfa9be'),
    ('source_utils_prefix', 'utils/prefix_conditioning.py',
     6396, '44bcc838bfba4ea8944141ae05a1989a5688e422cf36a071e8e3025123697d57'),
)
_FIXED_PATHS = {row[0]: row[1] for row in _FIXED_ROWS}
NARROW_ROLES = frozenset(role for role in _FIXED_PATHS
                        if role in ('bank', 'card') or role.startswith('source_'))


class MaterialError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise MaterialError(message)


def _keys(value, names, label):
    require(type(value) is dict and set(value) == set(names), 'Closed ' + label)


def _integer(value, low, high):
    require(type(value) is int and low <= value <= high, 'Exact bounded raw byte integer required')
    return value


def _relative(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
            and not value.startswith('/') and '\x00' not in value
            and all(part not in ('', '.', '..') for part in value.split('/')),
            'Canonical relative material path required')
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def trusted_profile():
    """Pure independent fixed real profile; historical encoder is metadata only."""
    return dict(schema=PROFILE_SCHEMA, fixture_only=False, materials=sorted(
        [dict(role=role, path=path, bytes=size, sha256=digest)
         for role, path, size, digest in _FIXED_ROWS], key=lambda row: row['path']))


def validate_profile(profile):
    """Pure typed closure/budget checks. Validation issues no read permission."""
    _keys(profile, ('schema', 'fixture_only', 'materials'), 'material profile')
    require(profile['schema'] == PROFILE_SCHEMA and type(profile['fixture_only']) is bool,
            'Distinct material profile and exact fixture provenance required')
    rows = profile['materials']
    require(type(rows) is list and len(rows) == 16, 'Exactly sixteen material roles required')
    roles = []
    for row in rows:
        _keys(row, ('role', 'path', 'bytes', 'sha256'), 'material row')
        require(type(row['role']) is str and row['role'] in _FIXED_PATHS,
                'Only fixed trusted material roles')
        role = row['role']; roles.append(role)
        require(_relative(row['path']) == _FIXED_PATHS[role], 'Fixed original role/path join required')
        maximum = CHECKPOINT_MAX_BYTES if role == 'checkpoint' else (
            BANK_MAX_BYTES if role == 'bank' else SMALL_FILE_MAX_BYTES)
        _integer(row['bytes'], 0 if role == 'source_utils_init' else 1, maximum)
        require(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}', row['sha256']),
                'Lowercase material SHA256 required')
        if row['bytes'] == 0:
            require(role == 'source_utils_init' and row['sha256'] == EMPTY_SHA256,
                    'Only the fixed empty source initializer is accepted')
    require(set(roles) == set(_FIXED_PATHS) and len(set(roles)) == 16,
            'Every fixed material role is required exactly once')
    paths = [row['path'] for row in rows]
    require(paths == sorted(set(paths)), 'Sorted complete unique material paths required')
    small = sum(row['bytes'] for row in rows if row['role'] != 'checkpoint')
    require(small <= NONCHECKPOINT_MAX_BYTES, 'All noncheckpoint raw inputs exceed their aggregate cap')
    require(sum(row['bytes'] for row in rows) <= RAW_PASS_MAX_BYTES, 'Raw input pass exceeds its separate cap')
    if profile['fixture_only'] is False:
        require(profile == trusted_profile(), 'Real material profile must equal the fixed independent trusted profile')
    return copy.deepcopy(profile)


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain_info(path, *, directory):
    info = path.lstat()
    require(not path.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Material custody rejects symlinks and reparse points')
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Plain material directory or regular file required')
    require(type(info.st_ino) is int and info.st_ino > 0, 'Original material inode required')
    return info


def _root_path(root):
    require(type(root) in (str, type(ROOT)) or isinstance(root, Path), 'Explicit local material root required')
    path = Path(root).absolute()
    # Also protect ancestors outside root: a plain tail under a redirected root
    # is not sufficient custody. No resolve() can hide an original reparse hop.
    for ancestor in (*reversed(path.parents), path):
        _plain_info(ancestor, directory=True)
    return path


def _material_path(root, relative):
    parts = _relative(relative).split('/')
    current = root
    _plain_info(current, directory=True)
    for part in parts[:-1]:
        current = current / part
        _plain_info(current, directory=True)
    return current / parts[-1]


def _check(check):
    require(callable(check), 'Explicit CPU budget observer required; it does not grant execution authority')
    # Preserve any original observer exception, including BaseException STOP.
    check()


def _stable_file(root, row, check):
    _check(check)
    path = _material_path(root, row['path'])
    before = _plain_info(path, directory=False)
    require(before.st_size == row['bytes'], 'Original material size differs before read')
    initial = _identity(before)
    hasher = hashlib.sha256(); read_bytes = 0
    _check(check)
    with path.open('rb') as stream:
        _check(check)
        opened = os.fstat(stream.fileno())
        require(stat.S_ISREG(opened.st_mode) and _identity(opened) == initial,
                'Material was replaced between path observation and open')
        remaining = row['bytes']
        while remaining:
            requested = min(CHUNK_BYTES, remaining)
            _check(check)
            block = stream.read(requested)
            require(type(block) is bytes and 0 < len(block) <= requested,
                    'Bounded material stream ended early or returned invalid bytes')
            hasher.update(block); remaining -= len(block); read_bytes += len(block)
            _check(check)
        _check(check)
        closed_observation = os.fstat(stream.fileno())
        require(_identity(closed_observation) == initial, 'Material changed during raw stream read')
        _check(check)
    _check(check)
    after = _plain_info(path, directory=False)
    require(_identity(after) == initial and read_bytes == row['bytes']
            and hasher.hexdigest() == row['sha256'], 'Material inode, bytes or hash changed during read')
    _check(check)
    return dict(binding=copy.deepcopy(row), identity=initial), read_bytes


def _final_identities(root, files, check):
    for item in files:
        _check(check)
        path = _material_path(root, item['binding']['path'])
        require(_identity(_plain_info(path, directory=False)) == item['identity'],
                'Earlier material changed before the complete raw pass returned')
        _check(check)


_factory_key = object()
_records = weakref.WeakKeyDictionary()


class MaterialCustody:
    """Opaque registered CPU byte/inode observation, never a real capability."""
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is MaterialCustody and key is _factory_key,
                'CPU material custody requires the concrete stable reader')
        return super().__new__(cls)

    def receipt(self):
        return _receipt(_registered(self))


def _registered(token):
    require(type(token) is MaterialCustody and token in _records and _records[token]['valid'],
            'Valid concrete original CPU material custody required; receipt reconstruction is refused')
    return _records[token]


def custody_root(token):
    """Pure lookup of the original root in this canonical module registry."""
    return _registered(token)['root']


def _receipt(record):
    return dict(schema=RECEIPT_SCHEMA, status='CPU_RAW_MATERIAL_CUSTODY_VERIFIED_NO_EXECUTION_AUTHORITY',
        fixture_only=record['profile']['fixture_only'], profile=copy.deepcopy(record['profile']),
        profile_sha256=hashlib.sha256(_canonical(record['profile'])).hexdigest(),
        original_files=copy.deepcopy(record['files']), complete_material_count=16,
        raw_bytes_read_this_pass=record['read_bytes'], raw_read_passes=1 + record['rechecks'],
        cumulative_raw_bytes_read=record['read_bytes'] * (1 + record['rechecks']) + record['narrow_bytes'],
        raw_narrow_verification_count=record['narrow_count'],
        narrow_raw_bytes_read=record['narrow_bytes'],
        raw_chunk_max_bytes=CHUNK_BYTES, explicit_cpu_budget_observation=True,
        budget_observer_is_execution_authority=False,
        raw_pass_max_bytes=RAW_PASS_MAX_BYTES, checkpoint_max_bytes=CHECKPOINT_MAX_BYTES,
        noncheckpoint_max_bytes=NONCHECKPOINT_MAX_BYTES, output_export_max_bytes=OUTPUT_EXPORT_MAX_BYTES,
        input_raw_byte_bound_separate_from_output_export_cap=True,
        original_inode_custody_verified=True, raw_checkpoint_bytes_verified=True,
        real_checkpoint_bytes_current_verified=record['profile']['fixture_only'] is False,
        checkpoint_deserialized=False, encoder_current_verified=False, model_material_current_verified=False,
        expected_encoder_sha256=EXPECTED_ENCODER_SHA256, physical_bank_array_audit_verified=False,
        eval_verified=False, no_grad_verified=False, model_imported=False, arrays_decoded=False,
        actual_authority=False, gpu_capability_issued=False, real_backend_admitted=False,
        real_reference_admitted=False, execution_ready=False, native_clock_observed=False,
        target_evidence_renewed=False, original_owner_extended=False, model_calls=0,
        cuda_api_calls=0, process_launches=0, optimizer_updates=0, training_authorized=False,
        sealed_holdout_read=False, automatic_retries=0, budget_extension=False)


def capture_material_files(root, profile, *, fixture_only, check):
    """Explicit one bounded raw pass. No model/checkpoint/archive decoding."""
    _check(check)
    frozen = validate_profile(profile)
    require(type(fixture_only) is bool and fixture_only is frozen['fixture_only'],
            'Explicit raw capture fixture provenance must join the exact profile')
    _check(check)
    original_root = _root_path(root)
    _check(check)
    files = []; total = 0
    for row in frozen['materials']:
        item, count = _stable_file(original_root, row, check); files.append(item); total += count
        require(total <= RAW_PASS_MAX_BYTES, 'Observed raw pass byte bound exceeded')
    _final_identities(original_root, files, check)
    _check(check)
    token = MaterialCustody(_factory_key)
    _records[token] = dict(root=original_root, profile=frozen, files=files,
                          read_bytes=total, rechecks=0, narrow_count=0, narrow_bytes=0, valid=True)
    return token


def recheck_material_files(token, *, expected_profile, check):
    """Rehash every original file; a failed recheck invalidates this CPU token."""
    record = _registered(token)
    # Consume validity before adaptive validation. A failed observation cannot
    # later revive the same token by putting old bytes or timestamps back.
    record['valid'] = False
    _check(check)
    frozen = validate_profile(expected_profile)
    require(frozen == record['profile'], 'Expected complete original material profile differs')
    require(_root_path(record['root']) == record['root'], 'Original material root differs')
    _check(check)
    observed = []; total = 0
    for row in frozen['materials']:
        item, count = _stable_file(record['root'], row, check); observed.append(item); total += count
        require(total <= RAW_PASS_MAX_BYTES, 'Observed raw recheck byte bound exceeded')
    require(observed == record['files'] and total == record['read_bytes'],
            'Original material custody changed; same-byte replacement is rejected')
    _final_identities(record['root'], observed, check)
    _check(check)
    record['rechecks'] += 1; record['valid'] = True
    return _receipt(record)


def verify_file(token, role, *, root, check):
    """Rehash one original role under its guards, never decode or grant authority.

    The whole original closure is stat-checked around this narrow read. A stop,
    bad role/root, source change or failed check permanently invalidates token.
    The returned original binding/identity is metadata only, not file authority.
    """
    record = _registered(token)
    record['valid'] = False
    _check(check)
    require(type(role) is str and role in NARROW_ROLES,
            'Narrow verification accepts only bank/card/nine model sources; full materials require a complete recheck')
    require(_root_path(root) == record['root'], 'Exact original material root required')
    _check(check)
    _final_identities(record['root'], record['files'], check)
    expected = next(item for item in record['files'] if item['binding']['role'] == role)
    observed, count = _stable_file(record['root'], expected['binding'], check)
    require(observed == expected, 'Original narrow material inode or bytes changed')
    _final_identities(record['root'], record['files'], check)
    _check(check)
    record['narrow_count'] += 1; record['narrow_bytes'] += count; record['valid'] = True
    return copy.deepcopy(expected)


def require_real_capability(value):
    """Unconditional rejection, including registered or object.__new__ tokens."""
    raise MaterialError('Raw CPU material custody is not concrete native Job or reference authority; '
                        'tokens, JSON, booleans and callbacks cannot admit execution or array decode')


def describe():
    return dict(schema=RECEIPT_SCHEMA, status='DESCRIBE_ONLY_NO_IO', fixed_material_count=16,
        checkpoint_max_bytes=CHECKPOINT_MAX_BYTES, noncheckpoint_max_bytes=NONCHECKPOINT_MAX_BYTES,
        raw_pass_max_bytes=RAW_PASS_MAX_BYTES, output_export_max_bytes=OUTPUT_EXPORT_MAX_BYTES,
        input_raw_byte_bound_separate_from_output_export_cap=True, raw_checkpoint_bytes_verified=False,
        raw_chunk_max_bytes=CHUNK_BYTES, explicit_cpu_budget_observation=True,
        budget_observer_is_execution_authority=False,
        narrow_verification_roles=sorted(NARROW_ROLES),
        encoder_current_verified=False, arrays_decoded=False, model_imported=False,
        actual_authority=False, gpu_capability_issued=False, real_backend_admitted=False,
        real_reference_admitted=False, execution_ready=False, native_clock_observed=False,
        model_calls=0, cuda_api_calls=0, process_launches=0, optimizer_updates=0,
        training_authorized=False, target_evidence_renewed=False, original_owner_extended=False,
        automatic_retries=0, budget_extension=False, sealed_holdout_read=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ['--describe']:
        print(json.dumps(describe(), sort_keys=True)); return 0
    print(json.dumps(dict(status='NOT_ADMITTED', reason='EXPLICIT_REVIEWED_CPU_RAW_READER_ONLY',
                         actual_authority=False, gpu_capability_issued=False,
                         arrays_decoded=False, execution_ready=False), sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
