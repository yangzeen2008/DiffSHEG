"""CPU preparation of a fresh target admission and a separate full job lifetime.

The old 300-second target freshness test remains an entry prerequisite.  A
future 900-second full job must receive a NEW original QPC owner descriptor;
that descriptor neither renews target evidence nor extends an old owner.

This version deliberately issues no GPU capability.  The E183/v7 gate fixes
its namespace and returns evidence-only authority.  Its already consumed E184
proofs cannot authorize a new full job.  Fresh producer/outer-seal dispatch,
material/STOP rechecks and a concrete native lifetime handover are still
required.  Candidate JSON, fixture controls and boolean callbacks cannot
substitute for that integration.  Import performs no native/model/file I/O.

V2 makes every DECLARED source/material/input row part of the exact candidate
inode closure, and records first entry UTC/tick floors for one CPU consumption.
The declaration is not proof that the source set is complete or model material
and actual inputs were independently checked.  Those remain explicit blockers.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import sys
import weakref

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from assets import development_sampling_qpc_contract_v1 as qpc

REQUEST_SCHEMA = 'development_sampling_full_job_entry_request_v2'
EVIDENCE_SCHEMA = 'development_sampling_full_job_candidate_evidence_v2'
SNAPSHOT_SCHEMA = 'development_sampling_original_inode_file_set_v2'
PREPARED_SCHEMA = 'development_sampling_prepared_cpu_job_entry_v2'
TARGET_TTL_SECONDS = 300
TARGET_WALL_SECONDS = 60
JOB_WALL_SECONDS = 900
REAL_JOB_ADMISSION_IMPLEMENTED = False
CAPS = dict(wall_seconds=900, field_calls=10000,
    cuda_allocated_bytes=2 << 30, host_rss_bytes=8 << 30,
    raw_export_bytes=32 << 20)
FINAL_SEAL_RESERVATION_BYTES = 256 << 10
MODE_FIELD_CALLS = dict(reference=6600, timing=8500)
PHASES = ('target', 'owned_stop_wall', 'owned_stop_rss', 'source_cost',
    'preprobe_review', 'independent_review')
MAX_FILES = 256
MAX_FILE_BYTES = 32 << 20
MAX_TOTAL_FILE_BYTES = 32 << 20
BLOCKED_PROOF_NAMESPACES = (
    'logs/e183_final_outcome_admission_20261011',
    'logs/e184_bounded_actual_sampling_20261011')
PENDING_RECHECKS = (
    'fresh fixed-namespace producer dispatch and original final outcome seals',
    'concrete source-bound native gate before first model/material I/O',
    'current model encoder checkpoint and eval/no-grad material identities',
    'original typed STOP and suspended child / Windows Job custody',
    'new complete full-job source cluster and native owned supervisor accepting 10000 field calls',
    'continuous original 900-second QPC job owner and resource monitoring',
    'original inode / complete source cluster recheck at durable final seal')


class AdmissionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AdmissionError(message)


def _keys(value, names, label):
    require(type(value) is dict and set(value) == set(names), 'Closed ' + label)


def _integer(value, low=0, high=(1 << 127) - 1):
    require(type(value) is int and low <= value <= high, 'Exact bounded integer required')
    return value


def _finite(value, low=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= low,
        'Finite typed time required')
    return value


def _nonce(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{32}', value), 'Exact nonce required')
    return value


def _path(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
        and not value.startswith('/')
        and all(part not in ('', '.', '..') for part in value.split('/')),
        'Canonical relative POSIX path required')
    return value


def validate_binding(value):
    _keys(value, ('path', 'bytes', 'sha256'), 'file binding')
    _path(value['path'])
    _integer(value['bytes'], 0, MAX_FILE_BYTES)
    require(type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}', value['sha256']),
        'Lowercase SHA256 required')
    if value['bytes'] == 0:
        require(value['path'] == 'utils/__init__.py'
            and value['sha256'] == hashlib.sha256(b'').hexdigest(),
            'Only the known empty model initializer is allowed')
    return value


def _bindings(rows):
    require(type(rows) is list and 0 < len(rows) <= MAX_FILES, 'Bounded nonempty file bindings required')
    for row in rows:
        validate_binding(row)
    paths = [row['path'] for row in rows]
    require(paths == sorted(set(paths)), 'Sorted complete unique file paths required')
    require(sum(row['bytes'] for row in rows) <= MAX_TOTAL_FILE_BYTES, 'Total metadata byte bound')
    return rows


def _utc(value):
    require(type(value) is str and re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', value),
        'Canonical UTC required')
    try:
        return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()
    except ValueError as error:
        raise AdmissionError('Valid UTC required') from error


def validate_target_freshness(evidence, *, now_epoch):
    """Check the ORIGINAL 300-second window; never rewrite issued/expires UTC."""
    require(type(evidence) is dict and 'issued_utc' in evidence and 'expires_utc' in evidence,
        'Original target evidence timestamps required')
    _finite(now_epoch, 1)
    issued, expires = _utc(evidence['issued_utc']), _utc(evidence['expires_utc'])
    require(0 < expires - issued <= TARGET_TTL_SECONDS and issued <= now_epoch < expires,
        'Expired, future or widened target freshness interval')
    return dict(issued_epoch=issued, expires_epoch=expires, observed_epoch=now_epoch,
        freshness_seconds=expires-issued, renewed=False)


def validate_job_lifetime(descriptor, sample, owner, caps, *, owner_nonce):
    """Pure ORIGINAL owner/domain/cap join. This is not a native observation."""
    try:
        qpc.validate_descriptor(descriptor)
        tick = qpc.require_domain(descriptor, sample)
    except qpc.QPCContractError as error:
        raise AdmissionError(str(error)) from error
    _keys(owner, ('pid', 'create_time'), 'original job owner')
    _integer(owner['pid'], 1, (1 << 31) - 1)
    require(type(owner['create_time']) is float and math.isfinite(owner['create_time'])
        and owner['create_time'] > 0, 'Exact original process birth float required')
    _nonce(owner_nonce)
    require(descriptor['owner_nonce'] == owner_nonce and descriptor['owner_pid'] == owner['pid']
        and descriptor['owner_create_time'] == owner['create_time'], 'Original job owner differs')
    _keys(caps, CAPS, 'fixed full job caps')
    require(all(type(caps[key]) is int and caps[key] == value for key, value in CAPS.items()),
        'Exact fixed full job resource caps required')
    require(descriptor['wall_seconds'] == JOB_WALL_SECONDS
        and tick < descriptor['owner_deadline_tick'], 'Original 900-second job lifetime exhausted or differs')
    return dict(original_start_tick=descriptor['owner_start_tick'],
        original_deadline_tick=descriptor['owner_deadline_tick'], observed_tick=tick,
        wall_seconds=JOB_WALL_SECONDS, target_freshness_renewed=False,
        final_seal_reservation_bytes=FINAL_SEAL_RESERVATION_BYTES,
        final_seal_reservation_inside_raw_export_cap=True)


def validate_entry_metadata(request, evidence, descriptor, sample, owner, *, now_epoch):
    """Validate untrusted candidate metadata; neither booleans nor JSON admit GPU."""
    _keys(request, ('schema', 'fixture_only', 'mode', 'context_nonce', 'owner_nonce',
        'proof_namespace', 'source_cluster', 'resource_caps', 'expected_field_calls',
        'source_file_bindings', 'material_file_bindings', 'input_file_bindings',
        'required_file_bindings'), 'full job entry request')
    require(request['schema'] == REQUEST_SCHEMA and type(request['fixture_only']) is bool,
        'Distinct request schema and fixture provenance required')
    require(type(request['mode']) is str and request['mode'] in MODE_FIELD_CALLS, 'One fixed job mode required')
    require(type(request['expected_field_calls']) is int
        and request['expected_field_calls'] == MODE_FIELD_CALLS[request['mode']], 'Exact mode forward count required')
    _nonce(request['context_nonce']); _nonce(request['owner_nonce'])
    namespace = _path(request['proof_namespace'])
    require(namespace.startswith('logs/') and namespace not in BLOCKED_PROOF_NAMESPACES
        and not any(namespace.startswith(old + '/') for old in BLOCKED_PROOF_NAMESPACES),
        'A fresh proof namespace is required; consumed E183/E184 evidence cannot be reused')
    validate_binding(request['source_cluster'])
    require(request['source_cluster']['path'] == namespace + '/source_cluster_manifest_v1.json',
        'Fresh complete source cluster namespace required')
    rows = _bindings(request['required_file_bindings'])
    # This is a DECLARED candidate closure, not the trusted source set of a
    # native gate.  The concrete future gate still has to establish completeness
    # and current model material / actual input identities independently.
    declared = []
    for group in ('source_file_bindings', 'material_file_bindings', 'input_file_bindings'):
        declared.extend(_bindings(request[group]))
    _keys(evidence, ('schema', 'fixture_only', 'context_nonce', 'issued_utc', 'expires_utc',
        'target_descriptor', 'target_final_sample', 'source_cluster', 'proof_bindings',
        'final_outcome_bindings'), 'candidate evidence')
    require(evidence['schema'] == EVIDENCE_SCHEMA and type(evidence['fixture_only']) is bool,
        'Distinct candidate evidence and fixture provenance required')
    require(evidence['fixture_only'] is request['fixture_only'], 'Fixture cannot masquerade as real evidence')
    require(evidence['context_nonce'] == request['context_nonce'], 'Original target context nonce differs')
    require(evidence['source_cluster'] == request['source_cluster'], 'Complete source cluster differs')
    _keys(evidence['proof_bindings'], PHASES, 'all candidate proof bindings')
    _keys(evidence['final_outcome_bindings'], PHASES, 'all final outcome seals')
    required = [request['source_cluster'], *declared]
    for phase in PHASES:
        proof = validate_binding(evidence['proof_bindings'][phase])
        seal = validate_binding(evidence['final_outcome_bindings'][phase])
        require(proof['path'] == namespace + '/current_gpu_proofs/' + phase + '.json'
            and seal['path'] == namespace + '/administrative_' + phase + '/dispatch_postpublication_seal.json',
            'Exact fresh proof and final-seal phase paths required')
        required.extend((proof, seal))
    required_paths = [row['path'] for row in required]
    require(len(required_paths) == len(set(required_paths)), 'Distinct declared closure files required')
    require(rows == sorted(required, key=lambda row: row['path']),
        'Exact declared source/material/input/proof/seal/cluster closure requires original inode custody')
    freshness = validate_target_freshness(evidence, now_epoch=now_epoch)
    try:
        target = qpc.validate_descriptor(evidence['target_descriptor'])
        target_tick = qpc.require_domain(target, evidence['target_final_sample'])
        qpc.require_domain(target, sample)
    except qpc.QPCContractError as error:
        raise AdmissionError(str(error)) from error
    require(target['wall_seconds'] == TARGET_WALL_SECONDS
        and target_tick < target['owner_deadline_tick'], 'Original target 60-second interval required')
    lifetime = validate_job_lifetime(descriptor, sample, owner, request['resource_caps'],
        owner_nonce=request['owner_nonce'])
    require(descriptor['owner_start_tick'] >= target_tick
        and descriptor['owner_nonce'] != target['owner_nonce'],
        'A new job owner must start after the target final sample without reusing its nonce')
    return dict(schema=PREPARED_SCHEMA, status='PREPARED_FULL_JOB_ENTRY_NOT_CONNECTED',
        fixture_only=request['fixture_only'], cpu_preparation_only=True,
        mode=request['mode'], expected_field_calls=request['expected_field_calls'],
        original_target_freshness=freshness, original_job_lifetime=lifetime,
        real_backend_admitted=False, execution_ready=False, gpu_capability_issued=False,
        original_final_outcome_authority_verified=False, native_clock_observed=False,
        declared_file_closure_complete=True, trusted_source_closure_verified=False,
        trusted_material_and_inputs_verified=False,
        model_material_current_verified=False, pending_rechecks=list(PENDING_RECHECKS),
        model_calls=0, cuda_api_calls=0, process_launches=0, arrays_decoded=False,
        optimizer_updates=0, training_authorized=False, sealed_holdout_read=False,
        automatic_retries=0, budget_extension=False, target_evidence_renewed=False)


def _confined(root, rel):
    root = Path(root).absolute()
    path = root / _path(rel)
    require(path.resolve().is_relative_to(root.resolve()), 'File set path escape')
    for current in (root, *[root / part for part in Path(rel).parents], path):
        info = current.lstat()
        require(not current.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'No symlink or reparse file set custody')
    return path


def _stable_file(root, expected):
    validate_binding(expected)
    path = _confined(root, expected['path'])
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_size == expected['bytes'], 'Exact regular file size required')
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        remaining = expected['bytes'] + 1
        while remaining:
            read_size = min(1 << 20, remaining)
            block = stream.read(read_size)
            require(type(block) is bytes and len(block) <= read_size, 'Bounded exact byte stream read required')
            if not block:
                break
            hasher.update(block)
            remaining -= len(block)
    after = path.lstat()
    identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    require(identity(before) == identity(after) and before.st_ino > 0
        and hasher.hexdigest() == expected['sha256'], 'File changed while hashing or bytes differ')
    return dict(binding=copy.deepcopy(expected), original_device=after.st_dev,
        original_inode=after.st_ino, original_mtime_ns=after.st_mtime_ns,
        original_ctime_ns=after.st_ctime_ns)


_snapshots = weakref.WeakKeyDictionary()
_prepared = weakref.WeakKeyDictionary()
_factory_key = object()


class OriginalFileSet:
    """Opaque CPU byte/inode observation, explicitly not admission authority."""
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(key is _factory_key, 'File sets can only be captured by the concrete stable reader')
        return super().__new__(cls)

    def receipt(self):
        require(self in _snapshots, 'Registered original file set required')
        record = _snapshots[self]
        return dict(schema=SNAPSHOT_SCHEMA, fixture_only=record['fixture_only'],
            files=copy.deepcopy(record['files']), cpu_observation_only=True,
            gpu_capability_issued=False)


def capture_file_set(required_bindings, *, root, fixture_only):
    """Explicit bounded metadata/source byte read; no JSON/array/model decode."""
    require(type(fixture_only) is bool, 'Explicit fixture provenance required')
    rows = _bindings(required_bindings)
    files = [_stable_file(root, row) for row in rows]
    token = OriginalFileSet(_factory_key)
    _snapshots[token] = dict(root=Path(root).absolute(), files=files, fixture_only=fixture_only)
    return token


def recheck_file_set(snapshot, *, expected_bindings=None):
    require(type(snapshot) is OriginalFileSet and snapshot in _snapshots,
        'Concrete registered original file set required; callback/JSON/boolean cannot substitute')
    record = _snapshots[snapshot]
    if expected_bindings is not None:
        _bindings(expected_bindings)
        require(expected_bindings == [row['binding'] for row in record['files']], 'Complete file set differs')
    observed = [_stable_file(record['root'], row['binding']) for row in record['files']]
    require(observed == record['files'], 'Original inode custody changed; same-byte replacement is rejected')
    return snapshot.receipt()


class PreparedJobEntry:
    """Single-use CPU prepared entry. It cannot be converted into a GPU permit."""
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(key is _factory_key, 'Prepared entry requires concrete CPU validation')
        return super().__new__(cls)

    def receipt(self):
        require(self in _prepared, 'Registered prepared CPU entry required')
        record = _prepared[self]
        return {**copy.deepcopy(record['receipt']), 'cpu_entry_consumed': record['consumed']}


def prepare_job_entry(request, evidence, job_descriptor, entry_sample, owner, *, now_epoch, file_snapshot):
    receipt = validate_entry_metadata(request, evidence, job_descriptor, entry_sample, owner, now_epoch=now_epoch)
    require(type(file_snapshot) is OriginalFileSet and file_snapshot in _snapshots,
        'A concrete original file set observation is required')
    require(_snapshots[file_snapshot]['fixture_only'] is request['fixture_only'], 'File set fixture provenance differs')
    recheck_file_set(file_snapshot, expected_bindings=request['required_file_bindings'])
    token = PreparedJobEntry(_factory_key)
    _prepared[token] = dict(request=copy.deepcopy(request), evidence=copy.deepcopy(evidence),
        descriptor=copy.deepcopy(job_descriptor), owner=copy.deepcopy(owner),
        snapshot=file_snapshot, receipt=receipt, consumed=False,
        first_entry_tick=entry_sample['tick'], first_entry_epoch=now_epoch)
    return token


def consume_prepared_entry(entry, sample, *, now_epoch):
    """One CPU review consumption; never issues or returns model authority."""
    require(type(entry) is PreparedJobEntry and entry in _prepared, 'Concrete prepared CPU entry required')
    record = _prepared[entry]
    require(not record['consumed'], 'Prepared CPU entry already consumed; no retries')
    # Consume before any adaptive check: a rejected consumed entry cannot retry.
    record['consumed'] = True
    require(type(sample) is dict and type(sample.get('tick')) is int
        and sample['tick'] >= record['first_entry_tick'], 'Prepared CPU entry QPC tick cannot regress')
    _finite(now_epoch, 1)
    require(now_epoch >= record['first_entry_epoch'], 'Prepared CPU entry UTC cannot regress')
    receipt = validate_entry_metadata(record['request'], record['evidence'], record['descriptor'],
        sample, record['owner'], now_epoch=now_epoch)
    recheck_file_set(record['snapshot'], expected_bindings=record['request']['required_file_bindings'])
    receipt.update(status='PREPARED_CPU_ENTRY_CONSUMED_NO_GPU_AUTHORITY', cpu_entry_consumed=True)
    return receipt


class JobAdmissionCapability:
    """Reserved type with no issuing implementation in this CPU preparation."""
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        raise AdmissionError('Concrete native full-job admission is not connected; no GPU capability is issued')


def require_job_capability(value, *, descriptor=None, owner=None, caps=None, source_cluster=None):
    """Unconditional fail closed, including object.__new__ forged tokens."""
    raise AdmissionError('Concrete native full-job admission is not connected; candidate JSON, '
        'prepared CPU entries, booleans, callbacks and forged capability objects cannot admit GPU execution')


def main():
    print(json.dumps(dict(schema=PREPARED_SCHEMA,
        status='NOT_ADMITTED_FULL_JOB_NATIVE_INTEGRATION_PENDING',
        cpu_preparation_only=True, execution_ready=False, real_backend_admitted=False,
        gpu_capability_issued=False, target_ttl_seconds=TARGET_TTL_SECONDS,
        original_full_job_wall_seconds=JOB_WALL_SECONDS, target_evidence_renewed=False,
        resource_caps=CAPS, final_seal_reservation_bytes=FINAL_SEAL_RESERVATION_BYTES,
        pending_rechecks=list(PENDING_RECHECKS), model_calls=0, cuda_api_calls=0,
        process_launches=0, arrays_decoded=False, optimizer_updates=0,
        training_authorized=False, automatic_retries=0, budget_extension=False), sort_keys=True))


if __name__ == '__main__':
    main()
