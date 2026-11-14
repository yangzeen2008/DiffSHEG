"""One actual native initialization entry; no full Job or sampling authority.

An original process-local native entry and raw material custody are mandatory.
Target inspection precedes model construction. Metadata examples cannot issue
this token; repeated require calls return its original permission dictionary.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
import weakref

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_model_init_admission_v2'
_KEY = object()
_CAPABILITIES = weakref.WeakKeyDictionary()
_OPENED = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                    allow_nan=False).encode('utf8')).hexdigest()


class ModelInitCapability:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is ModelInitCapability and key is _KEY, 'Canonical actual native init factory only')
        return super().__new__(cls)

    def receipt(self):
        row = _record(self)
        return dict(schema=SCHEMA, status=row['stage'], entry_consumed=row['consumed'],
            entry_consumptions=row['consumptions'], target_attempts=int(row['target_spent']),
            target_verified=row['target_verified'], material_raw_current_verified=True,
            original_permission_sha256=row['permission_digest'],
            expires_from_original_owner_start_seconds=240, lifetime_renewed=False,
            full_job_authority=False, reference_authority=False, scientific_journal_authority=False,
            optimizer_updates=0, training_authorized=False, field_calls_authorized=0,
            material_custody=row['material'].receipt(),
            device_observation=None if row['target'] is None else row['target'].receipt())


def _record(token):
    require(type(token) is ModelInitCapability and token in _CAPABILITIES,
            'Original registered actual init capability required')
    return _CAPABILITIES[token]


def _validate_permission(row):
    require(_digest(row['permission']) == row['permission_digest'],
            'Original registered permission dictionary changed')


def open_model_init_entry():
    global _OPENED
    require(not _OPENED, 'One original initialization entry, including failed entry')
    _OPENED = True
    from assets import development_sampling_native_model_init_bootstrap_v23 as bootstrap
    native = bootstrap.require_current_worker()
    require(type(native) is bootstrap.NativeWorkerObservation,
            'Canonical registered current native worker required')
    native.phase('material_capture', stage='BEFORE')
    native.check('init_material_capture_before')
    from assets import development_sampling_full_material_v2 as material
    custody = material.capture_material_files(ROOT, material.trusted_profile(),
        fixture_only=False, check=lambda: native.budget_check('init_material_capture'))
    native.phase('material_capture', stage='AFTER')
    from assets import development_sampling_preprobe_v7 as historical
    from assets import development_sampling_admission_v7 as metadata
    context = metadata.load_context(ROOT)
    descriptor = native.descriptor
    target = native.protocol['target_gpu']
    identity = dict(host_id=descriptor['host_id'], boot_id=descriptor['boot_id'],
        session_id=str(uuid.UUID(descriptor['owner_nonce'])), gpu_uuid=target['gpu_uuid'],
        gpu_name=target['gpu_name'], device_index=0, software=None, deterministic_flags=None)
    permission = dict(schema=SCHEMA, kind='NATIVE_MODEL_INIT_ONLY', fixture_only=False,
        material=historical.material_template(), context=context, identity=identity,
        original_owner=copy.deepcopy(native.context['owner']),
        original_worker=copy.deepcopy(native.context['worker']),
        descriptor=descriptor, expires_from_original_owner_start_seconds=240,
        field_calls=0, full_job_authority=False, reference_authority=False,
        scientific_journal_authority=False, training_authorized=False, optimizer_updates=0,
        sealed_holdout_read=False, automatic_retries=0, budget_extension=False)
    native.check('init_material_capture_after')
    token = ModelInitCapability(_KEY)
    _CAPABILITIES[token] = dict(native=native, material=custody, permission=permission,
        permission_digest=_digest(permission), stage='TARGET_QUERY_ONLY', consumed=False,
        consumptions=0, target_spent=False, target=None, target_verified=False)
    return token


def consume_model_init_entry(token):
    row = _record(token)
    require(not row['consumed'] and row['stage'] == 'TARGET_QUERY_ONLY', 'One init entry consumption')
    row['consumed'] = True
    row['consumptions'] += 1
    _validate_permission(row)
    row['native'].phase('material_recheck_before_init', stage='BEFORE')
    row['native'].check('init_entry_consume_before')
    from assets import development_sampling_full_material_v2 as material
    material.recheck_material_files(row['material'], expected_profile=material.trusted_profile(),
        check=lambda: row['native'].budget_check('init_entry_raw_material_recheck'))
    row['native'].phase('material_recheck_before_init', stage='AFTER')
    row['native'].check('init_entry_consume_after')
    return row['permission']


def require_model_init_capability(token, *, stage=None):
    row = _record(token)
    require(row['consumed'] and row['consumptions'] == 1
            and row['stage'] in ('TARGET_QUERY_ONLY','MODEL_INIT_ONLY'), 'Consumed live initialization entry')
    if stage is not None:
        require(type(stage) is str and row['stage'] == stage, 'Exact current initialization stage')
    _validate_permission(row)
    row['native'].check('init_capability_live_original')
    require(row['native'].context['worker']['pid'] == os.getpid(), 'Original same current worker')
    # Each live gate also preserves original physical material identity.
    receipt = row['material'].receipt()
    for item in receipt['original_files']:
        info = (ROOT / item['binding']['path']).lstat()
        expected = item['identity']
        require((info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns) ==
                (expected['device'],expected['inode'],expected['size'],expected['mtime_ns'],expected['ctime_ns']),
                'Original material inode/time cannot change')
    return row['permission']


def native_entry(token):
    require_model_init_capability(token)
    return _record(token)['native']


def material_custody(token):
    require_model_init_capability(token)
    return _record(token)['material']


def target_observation(token):
    require_model_init_capability(token, stage='TARGET_QUERY_ONLY')
    return _record(token)['target']


def spend_target_attempt(token):
    require_model_init_capability(token, stage='TARGET_QUERY_ONLY')
    row = _record(token)
    require(not row['target_spent'], 'One original target inspection attempt')
    row['target_spent'] = True


def register_target_observation(token, observation):
    require_model_init_capability(token, stage='TARGET_QUERY_ONLY')
    row = _record(token)
    require(row['target_spent'] and row['target'] is None, 'Original single target observation')
    from assets import development_sampling_native_gpu_target_v23 as target
    chosen = target.require_target_observation(observation, token)
    require(chosen['uuid'] == row['permission']['identity']['gpu_uuid']
            and chosen['name'] == row['permission']['identity']['gpu_name'], 'Current actual target identity')
    row['target'] = observation


def verify_current_target(token, torch, chosen, software, flags):
    permission = require_model_init_capability(token, stage='TARGET_QUERY_ONLY')
    row = _record(token)
    from assets import development_sampling_native_gpu_target_v23 as target
    require(row['target'] is not None and target.require_target_observation(row['target'],token) == chosen,
            'Original actual NVML target observation required')
    require(sys.modules.get('torch') is torch
            and Path(torch.__file__).absolute().is_relative_to(ROOT/'.venv/Lib/site-packages/torch'),
            'Actual current canonical Torch runtime')
    expected_flags = dict(deterministic_algorithms=True, cudnn_deterministic=True,
        cudnn_benchmark=False, allow_tf32=False, training=False, grad_enabled=False)
    actual_flags = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        allow_tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        training=False, grad_enabled=torch.is_grad_enabled())
    actual_software = dict(python='.'.join(map(str,sys.version_info[:3])),
        torch=str(torch.__version__),cuda=str(torch.version.cuda),
        cudnn=str(torch.backends.cudnn.version()),driver=chosen['driver'])
    require(actual_flags == expected_flags and flags == actual_flags and software == actual_software
            and torch.version.cuda is not None and torch.backends.cudnn.version() is not None,
            'Current deterministic no-grad software observations')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == chosen['uuid']
            and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.cuda.current_device() == 0 and torch.cuda.get_device_name(0) == chosen['name'],
            'Current CUDA device through original physical UUID mask')
    row['native'].check('current_target_verified')
    permission['identity']['software'] = actual_software
    permission['identity']['deterministic_flags'] = actual_flags
    row['permission_digest'] = _digest(permission)
    row['stage'] = 'MODEL_INIT_ONLY'
    row['target_verified'] = True
    return require_model_init_capability(token, stage='MODEL_INIT_ONLY')


def recheck_model_material(token):
    row = _record(token)
    require_model_init_capability(token, stage='MODEL_INIT_ONLY')
    row['native'].phase('material_recheck_after_init', stage='BEFORE')
    from assets import development_sampling_full_material_v2 as material
    result = material.recheck_material_files(row['material'], expected_profile=material.trusted_profile(),
        check=lambda: row['native'].budget_check('init_terminal_original_material_recheck'))
    row['native'].phase('material_recheck_after_init', stage='AFTER')
    return result


def retire_model_init_entry(token):
    row = _record(token)
    require(row['stage'] in ('TARGET_QUERY_ONLY','MODEL_INIT_ONLY'), 'Original entry retires once')
    _validate_permission(row)
    row['native'].phase('entry_retire', stage='BEFORE')
    row['stage'] = 'CLOSED'
    row['native'].phase('entry_retire', stage='AFTER')
    return token.receipt()


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',stage='UNISSUED',
        field_calls=0,full_job_authority=False,reference_authority=False,
        native_calls=0,model_calls=0,arrays_decoded=False,training_authorized=False)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))
