"""E189 grouped CPU entry custody; no native or GPU authority is issued.

The fixed sixteen material files have their own raw-input limits.  The
source/proof/seal closure retains a separate 32 MiB read limit, and the new
output limit is still 32 MiB including the parent seal reservation.  Candidate
six-phase JSON describes a closure; it is not a trusted native proof issuer.

Explicit capture/consume functions accept a budget check, not an admission
callback.  The callback never grants model, array, process or GPU permission.
Import, pure validation and the default CLI perform no file or native I/O.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import weakref

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from assets import development_sampling_job_admission_v2 as previous

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e189_full_job_entry_material_20261011'
REQUEST_SCHEMA = 'development_sampling_full_job_entry_request_v3'
EVIDENCE_SCHEMA = 'development_sampling_full_job_candidate_evidence_v3'
SNAPSHOT_SCHEMA = 'development_sampling_original_inode_small_file_set_v3'
PREPARED_SCHEMA = 'development_sampling_prepared_cpu_job_entry_v3'
PHASES = tuple(previous.PHASES)
CAPS = copy.deepcopy(previous.CAPS)
MODE_FIELD_CALLS = copy.deepcopy(previous.MODE_FIELD_CALLS)
TARGET_TTL_SECONDS = previous.TARGET_TTL_SECONDS
JOB_WALL_SECONDS = previous.JOB_WALL_SECONDS
FINAL_SEAL_RESERVATION_BYTES = previous.FINAL_SEAL_RESERVATION_BYTES
MAX_FILES = 256
MAX_FILE_BYTES = 1 << 20
MAX_TOTAL_FILE_BYTES = 32 << 20
REAL_JOB_ADMISSION_IMPLEMENTED = False
SOURCE_DEPENDENCIES = (
    'assets/development_sampling_full_material_v2.py',
    'assets/development_sampling_job_admission_v2.py',
    'assets/development_sampling_job_admission_v3.py',
    'assets/development_sampling_qpc_contract_v1.py')
_snapshots = weakref.WeakKeyDictionary()
_prepared = weakref.WeakKeyDictionary()
_factory_key = object()


class AdmissionError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise AdmissionError(message)


def _keys(value, names, label):
    require(type(value) is dict and set(value) == set(names), 'Closed ' + label)


def canonical(value):
    """Canonical JSON distinguishes bool/int and int/float values."""
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=True, allow_nan=False).encode('ascii')
    except (TypeError, ValueError) as error:
        raise AdmissionError('Exact finite JSON required') from error


def _material():
    from assets import development_sampling_full_material_v2 as material
    return material


def _finite(value, low=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= low,
            'Finite exact typed time required')
    return value


def _path(value):
    require(type(value) is str and 0 < len(value) <= 1024 and ':' not in value and '\\' not in value
            and '\x00' not in value and not value.startswith('/')
            and all(part not in ('', '.', '..') for part in value.split('/')),
            'Canonical relative POSIX path required')
    return value


def validate_binding(row):
    _keys(row, ('path', 'bytes', 'sha256'), 'small-file binding')
    _path(row['path'])
    require(type(row['bytes']) is int and 0 <= row['bytes'] <= MAX_FILE_BYTES,
            'Small source/proof/seal file is bounded independently of checkpoint')
    require(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None,
            'Exact lowercase SHA256 required')
    if row['bytes'] == 0:
        require(row['path'] == 'utils/__init__.py'
                and row['sha256'] == hashlib.sha256(b'').hexdigest(),
                'Only the fixed empty model initializer is allowed')
    return row


def _bindings(rows):
    require(type(rows) is list and 0 < len(rows) <= MAX_FILES, 'Bounded nonempty binding list required')
    for row in rows:
        validate_binding(row)
    paths = [row['path'] for row in rows]
    require(paths == sorted(set(paths)), 'Sorted unique complete small-file paths required')
    require(sum(row['bytes'] for row in rows) <= MAX_TOTAL_FILE_BYTES, '32 MiB small closure bound')
    return copy.deepcopy(rows)


def _legacy(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (previous.AdmissionError, previous.qpc.QPCContractError) as error:
        raise AdmissionError(str(error)) from error


def validate_target_freshness(evidence, *, now_epoch):
    return _legacy(previous.validate_target_freshness, evidence, now_epoch=now_epoch)


def validate_job_lifetime(descriptor, sample, owner, caps, *, owner_nonce):
    return _legacy(previous.validate_job_lifetime, descriptor, sample, owner, caps,
                   owner_nonce=owner_nonce)


def _namespace(value, fixture_only):
    _path(value)
    if fixture_only:
        require(re.fullmatch(re.escape(NAMESPACE) + r'/private_fixture_[a-z0-9_]+', value) is not None,
                'Private CPU fixture namespace belongs to fixed E189 scope')
    else:
        require(value == NAMESPACE, 'Fixed fresh E189 candidate namespace required')
    return value


def validate_entry_metadata(request, evidence, descriptor, sample, owner, *, now_epoch):
    """Pure candidate closure; full checkpoint metadata does not use export cap."""
    _keys(request, ('schema', 'fixture_only', 'mode', 'context_nonce', 'owner_nonce',
        'proof_namespace', 'source_cluster', 'resource_caps', 'expected_field_calls',
        'source_file_bindings', 'material_profile', 'required_small_file_bindings'), 'v3 entry request')
    require(request['schema'] == REQUEST_SCHEMA and type(request['fixture_only']) is bool,
            'Distinct request schema and exact provenance required')
    require(type(request['mode']) is str and request['mode'] in MODE_FIELD_CALLS
            and type(request['expected_field_calls']) is int
            and request['expected_field_calls'] == MODE_FIELD_CALLS[request['mode']], 'Fixed job mode and calls')
    for key in ('context_nonce', 'owner_nonce'):
        require(type(request[key]) is str and re.fullmatch('[0-9a-f]{32}', request[key]) is not None,
                'Exact original nonce required')
    namespace = _namespace(request['proof_namespace'], request['fixture_only'])
    cluster = validate_binding(request['source_cluster'])
    require(cluster['path'] == namespace + '/source_cluster_manifest_v1.json', 'Exact candidate cluster path')
    material = _material()
    profile = material.validate_profile(request['material_profile'])
    require(profile['fixture_only'] is request['fixture_only'], 'Material and entry provenance differ')
    sources = _bindings(request['source_file_bindings'])
    source_map = {row['path']: row for row in sources}
    require(set(SOURCE_DEPENDENCIES) <= set(source_map), 'All concrete grouped-entry source dependencies declared')
    overlaps = [row for row in profile['materials'] if row['role'].startswith('source_')]
    require(len(overlaps) == 9, 'All nine material source roles required')
    for row in overlaps:
        require(canonical(source_map.get(row['path'])) == canonical(
            {key: row[key] for key in ('path', 'bytes', 'sha256')}),
            'Every material/source overlap has the exact same bytes and identity declaration')
    material_only = {row['path'] for row in profile['materials'] if not row['role'].startswith('source_')}
    require(not material_only.intersection(source_map), 'Raw input files cannot enter the small source closure')
    _keys(evidence, ('schema', 'fixture_only', 'context_nonce', 'issued_utc', 'expires_utc',
        'target_descriptor', 'target_final_sample', 'source_cluster', 'proof_bindings',
        'final_outcome_bindings'), 'v3 candidate evidence')
    require(evidence['schema'] == EVIDENCE_SCHEMA and type(evidence['fixture_only']) is bool
            and evidence['fixture_only'] is request['fixture_only'], 'Candidate evidence provenance differs')
    require(evidence['context_nonce'] == request['context_nonce']
            and canonical(evidence['source_cluster']) == canonical(cluster), 'Original candidate context/cluster differs')
    _keys(evidence['proof_bindings'], PHASES, 'all six candidate proofs')
    _keys(evidence['final_outcome_bindings'], PHASES, 'all six candidate seals')
    required = [cluster, *sources]
    for phase in PHASES:
        proof = validate_binding(evidence['proof_bindings'][phase])
        seal = validate_binding(evidence['final_outcome_bindings'][phase])
        require(proof['path'] == namespace + '/current_gpu_proofs/' + phase + '.json'
                and seal['path'] == namespace + '/administrative_' + phase + '/dispatch_postpublication_seal.json',
                'Exact private/fresh candidate proof and final-seal paths required')
        required.extend((proof, seal))
    paths = [row['path'] for row in required]
    require(len(paths) == len(set(paths)), 'Distinct complete source/cluster/proof/seal closure')
    rows = _bindings(request['required_small_file_bindings'])
    require(canonical(rows) == canonical(sorted(required, key=lambda row: row['path'])),
            'Exact candidate small closure required; raw material is separately captured')
    freshness = validate_target_freshness(evidence, now_epoch=now_epoch)
    target = _legacy(previous.qpc.validate_descriptor, evidence['target_descriptor'])
    target_tick = _legacy(previous.qpc.require_domain, target, evidence['target_final_sample'])
    _legacy(previous.qpc.require_domain, target, sample)
    require(target['wall_seconds'] == previous.TARGET_WALL_SECONDS
            and target_tick < target['owner_deadline_tick'], 'Original sixty-second target descriptor')
    lifetime = validate_job_lifetime(descriptor, sample, owner, request['resource_caps'],
                                    owner_nonce=request['owner_nonce'])
    require(descriptor['owner_start_tick'] >= target_tick
            and descriptor['owner_nonce'] != target['owner_nonce'], 'New original owner follows target with new nonce')
    return dict(schema=PREPARED_SCHEMA, status='CPU_GROUPED_ENTRY_CANDIDATE_NO_NATIVE_AUTHORITY',
        fixture_only=request['fixture_only'], cpu_preparation_only=True, mode=request['mode'],
        expected_field_calls=request['expected_field_calls'], original_target_freshness=freshness,
        original_job_lifetime=lifetime, candidate_small_closure_complete=True,
        material_count=16, material_profile_sha256=hashlib.sha256(canonical(profile)).hexdigest(),
        checkpoint_raw_max_bytes=material.CHECKPOINT_MAX_BYTES,
        noncheckpoint_raw_max_bytes=material.NONCHECKPOINT_MAX_BYTES,
        raw_material_pass_max_bytes=material.RAW_PASS_MAX_BYTES,
        small_closure_max_bytes=MAX_TOTAL_FILE_BYTES, output_export_max_bytes=CAPS['raw_export_bytes'],
        final_seal_reservation_bytes=FINAL_SEAL_RESERVATION_BYTES,
        input_raw_byte_bound_separate_from_output_export_cap=True,
        trusted_native_source_closure_verified=False, original_final_outcome_authority_verified=False,
        material_custody_verified=False, original_small_files_verified=False,
        encoder_current_verified=False, model_material_current_verified=False,
        physical_bank_array_audit_verified=False, native_clock_observed=False, native_job_verified=False,
        execution_ready=False, real_backend_admitted=False, gpu_capability_issued=False,
        real_reference_admitted=False, arrays_decoded=False, checkpoint_deserialized=False,
        model_calls=0, cuda_api_calls=0, process_launches=0, optimizer_updates=0,
        training_authorized=False, sealed_holdout_read=False, target_evidence_renewed=False,
        original_owner_extended=False, automatic_retries=0, budget_extension=False)


def _check(check, label):
    require(callable(check), 'Explicit budget check required; not an authority callback')
    check()


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, *, directory):
    info = path.lstat()
    require(not path.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400
            and (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
            and type(info.st_ino) is int and info.st_ino > 0, 'Plain original directory/file required')
    return info


def _root(root):
    require(isinstance(root, (str, Path)), 'Explicit local CPU root required')
    path = Path(root).absolute()
    require('..' not in path.parts, 'No root traversal')
    for ancestor in (*reversed(path.parents), path):
        _plain(ancestor, directory=True)
    return path


def _file(root, relative):
    parts = _path(relative).split('/')
    current = root
    _plain(current, directory=True)
    for part in parts[:-1]:
        current = current / part
        _plain(current, directory=True)
    return current / parts[-1]


def _stable_file(root, expected, check):
    validate_binding(expected)
    _check(check, 'small_file:before:' + expected['path'])
    path = _file(root, expected['path'])
    initial = _identity(_plain(path, directory=False))
    require(initial['size'] == expected['bytes'], 'Exact small-file size before bounded read')
    digest = hashlib.sha256()
    total = 0
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        require(stat.S_ISREG(opened.st_mode) and _identity(opened) == initial, 'Original small-file open handle')
        while total < expected['bytes']:
            _check(check, 'small_file:chunk:' + expected['path'])
            count = min(1 << 20, expected['bytes'] - total)
            chunk = stream.read(count)
            require(type(chunk) is bytes and 0 < len(chunk) <= count, 'Bounded exact small-file stream')
            total += len(chunk); digest.update(chunk)
            _check(check, 'small_file:chunk_returned:' + expected['path'])
        require(_identity(os.fstat(stream.fileno())) == initial, 'Original open small file unchanged')
    require(_identity(_plain(path, directory=False)) == initial
            and total == expected['bytes'] and digest.hexdigest() == expected['sha256'], 'Original small-file hash/identity')
    _check(check, 'small_file:after:' + expected['path'])
    return dict(binding=copy.deepcopy(expected), identity=initial)


def _final_identities(record, check):
    info = _plain(record['root'], directory=True)
    require((info.st_dev, info.st_ino) == record['root_identity'], 'Original captured small-file root inode')
    for item in record['files']:
        _check(check, 'small_file:final_identity:' + item['binding']['path'])
        require(_identity(_plain(_file(record['root'], item['binding']['path']), directory=False)) == item['identity'],
                'Earlier original small file changed before complete pass returned')


class OriginalFileSet:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is OriginalFileSet and key is _factory_key, 'Concrete small-file factory required')
        return super().__new__(cls)

    def receipt(self):
        record = _snapshot(self)
        return dict(schema=SNAPSHOT_SCHEMA, fixture_only=record['fixture_only'],
            files=copy.deepcopy(record['files']), root=str(record['root']),
            root_identity=list(record['root_identity']),
            raw_read_passes=1 + record['rechecks'], cpu_observation_only=True,
            arrays_decoded=False, native_clock_observed=False, gpu_capability_issued=False)


def _snapshot(token):
    require(type(token) is OriginalFileSet and token in _snapshots and _snapshots[token]['valid'],
            'Valid registered original small-file token required')
    return _snapshots[token]


def capture_file_set(required_bindings, *, root, fixture_only, check):
    require(type(fixture_only) is bool, 'Exact CPU file-capture provenance required')
    rows = _bindings(required_bindings)
    _check(check, 'small_closure:capture_before')
    original_root = _root(root)
    files = [_stable_file(original_root, row, check) for row in rows]
    root_info = _plain(original_root, directory=True)
    record = dict(root=original_root, root_identity=(root_info.st_dev, root_info.st_ino),
                  fixture_only=fixture_only, files=files, valid=True, rechecks=0)
    _final_identities(record, check)
    _check(check, 'small_closure:capture_after')
    token = OriginalFileSet(_factory_key); _snapshots[token] = record
    return token


def recheck_file_set(snapshot, *, expected_bindings, check):
    record = _snapshot(snapshot)
    record['valid'] = False
    rows = _bindings(expected_bindings)
    require(canonical(rows) == canonical([item['binding'] for item in record['files']]), 'Same complete small closure')
    _check(check, 'small_closure:recheck_before')
    require(_root(record['root']) == record['root'], 'Same original small-file root')
    files = [_stable_file(record['root'], row, check) for row in rows]
    require(canonical(files) == canonical(record['files']), 'Original small-file inode/time including same-byte replacement')
    _final_identities(record, check)
    _check(check, 'small_closure:recheck_after')
    record['rechecks'] += 1; record['valid'] = True
    return snapshot.receipt()


def _material_snapshot(token):
    module = _material()
    require(type(token) is module.MaterialCustody, 'Canonical material_v2 custody type required')
    root = module.custody_root(token)
    receipt = token.receipt()
    return root, {key: copy.deepcopy(receipt[key]) for key in
                  ('fixture_only', 'profile', 'profile_sha256', 'original_files')}, receipt


def _join_custody(request, small, material_snapshot, material_root):
    require(small['fixture_only'] is request['fixture_only']
            and material_snapshot['fixture_only'] is request['fixture_only'], 'Original grouped custody provenance')
    require(small['root'] == material_root, 'Small and material custody share exact original root')
    require(canonical(material_snapshot['profile']) == canonical(request['material_profile']), 'Original material profile')
    source_files = {item['binding']['path']: item for item in small['files']}
    for item in material_snapshot['original_files']:
        if item['binding']['role'].startswith('source_'):
            other = source_files.get(item['binding']['path'])
            require(other is not None and canonical(other['identity']) == canonical(item['identity'])
                    and canonical(other['binding']) == canonical({key: item['binding'][key]
                        for key in ('path', 'bytes', 'sha256')}), 'Overlapping sources share original physical file identity')


class PreparedJobEntry:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is PreparedJobEntry and key is _factory_key, 'Concrete grouped CPU preparation required')
        return super().__new__(cls)

    def receipt(self):
        require(type(self) is PreparedJobEntry and self in _prepared, 'Registered grouped CPU entry required')
        record = _prepared[self]
        return {**copy.deepcopy(record['receipt']), 'cpu_entry_consumed': record['consumed']}


def prepare_job_entry(request, evidence, job_descriptor, entry_sample, owner, *,
                      now_epoch, file_snapshot, material_custody, check):
    receipt = validate_entry_metadata(request, evidence, job_descriptor, entry_sample, owner, now_epoch=now_epoch)
    _check(check, 'grouped_entry:prepare_before')
    small = _snapshot(file_snapshot)
    material_root, material_snapshot, _ = _material_snapshot(material_custody)
    _join_custody(request, small, material_snapshot, material_root)
    recheck_file_set(file_snapshot, expected_bindings=request['required_small_file_bindings'], check=check)
    _join_custody(request, _snapshot(file_snapshot), material_snapshot, material_root)
    _check(check, 'grouped_entry:prepare_after')
    token = PreparedJobEntry(_factory_key)
    _prepared[token] = dict(request=copy.deepcopy(request), evidence=copy.deepcopy(evidence),
        descriptor=copy.deepcopy(job_descriptor), owner=copy.deepcopy(owner),
        file_snapshot=file_snapshot, material_custody=material_custody,
        material_snapshot=copy.deepcopy(material_snapshot), material_root=material_root,
        small_snapshot=copy.deepcopy(small['files']), receipt=receipt, consumed=False,
        first_entry_tick=entry_sample['tick'], first_entry_epoch=now_epoch)
    return token


def consume_prepared_entry(entry, sample, *, now_epoch, check):
    require(type(entry) is PreparedJobEntry and entry in _prepared, 'Concrete registered grouped CPU entry required')
    record = _prepared[entry]
    require(not record['consumed'], 'Original grouped CPU entry consumed; no retries')
    record['consumed'] = True  # Before every adaptive/budget/custody check.
    _check(check, 'grouped_entry:consume_before')
    require(type(sample) is dict and type(sample.get('tick')) is int
            and sample['tick'] >= record['first_entry_tick'], 'Original entry QPC floor cannot regress')
    _finite(now_epoch, 1)
    require(now_epoch >= record['first_entry_epoch'], 'Original entry UTC floor cannot regress')
    receipt = validate_entry_metadata(record['request'], record['evidence'], record['descriptor'],
        sample, record['owner'], now_epoch=now_epoch)
    root, captured, before = _material_snapshot(record['material_custody'])
    require(root == record['material_root'] and canonical(captured) == canonical(record['material_snapshot']),
            'Original canonical sixteen-file material token and snapshot')
    small = _snapshot(record['file_snapshot'])
    require(canonical(small['files']) == canonical(record['small_snapshot']), 'Original captured small snapshot')
    _join_custody(record['request'], small, captured, root)
    small_receipt = recheck_file_set(record['file_snapshot'],
        expected_bindings=record['request']['required_small_file_bindings'], check=check)
    material_receipt = _material().recheck_material_files(record['material_custody'],
        expected_profile=record['request']['material_profile'], check=check)
    root, captured, after = _material_snapshot(record['material_custody'])
    require(root == record['material_root'] and canonical(captured) == canonical(record['material_snapshot'])
            and after['raw_read_passes'] == before['raw_read_passes'] + 1,
            'Exactly one full original material recheck occurred without changing captured identity')
    _final_identities(_snapshot(record['file_snapshot']), check)
    _join_custody(record['request'], _snapshot(record['file_snapshot']), captured, root)
    _check(check, 'grouped_entry:consume_after')
    receipt.update(status='CPU_GROUPED_ENTRY_CONSUMED_NO_NATIVE_AUTHORITY', cpu_entry_consumed=True,
        material_custody_verified=True, original_small_files_verified=True,
        material_custody=material_receipt, small_file_custody=small_receipt,
        real_checkpoint_bytes_current_verified=record['request']['fixture_only'] is False)
    record['receipt'] = copy.deepcopy(receipt)
    return receipt


class JobAdmissionCapability:
    __slots__ = ()

    def __new__(cls, *unused, **kwargs):
        raise AdmissionError('Concrete native full Job capability issuing path remains unavailable')


def require_job_capability(value, **unused):
    raise AdmissionError('Concrete native full Job capability is unavailable; CPU grouped custody '
                         'and candidate JSON cannot admit GPU/model/array/process execution')


def describe():
    return dict(schema=PREPARED_SCHEMA, status='DESCRIBE_ONLY_NO_IO', cpu_preparation_only=True,
        fixed_candidate_namespace=NAMESPACE, native_capability_issuer_implemented=False,
        execution_ready=False, gpu_capability_issued=False, arrays_decoded=False,
        model_calls=0, cuda_api_calls=0, process_launches=0, optimizer_updates=0,
        target_evidence_renewed=False, automatic_retries=0, budget_extension=False,
        resource_caps=copy.deepcopy(CAPS), small_closure_max_bytes=MAX_TOTAL_FILE_BYTES,
        final_seal_reservation_bytes=FINAL_SEAL_RESERVATION_BYTES)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
