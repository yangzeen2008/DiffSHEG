"""Concrete E191 CPU worker-entry adapter, never a GPU/model admission gate.

The live path consumes one original canonical native-custody token. Its metadata
joins are independently testable but their pure results cannot issue authority.
Import/default/unknown CLI paths perform no I/O or native/framework work.
"""
from __future__ import annotations

import copy
import json
import sys

SCHEMA = 'development_sampling_native_entry_support_v2'
WORKER_SCHEMA = 'development_sampling_native_worker_entry_v2'
WORKER_STATUS = 'CPU_NATIVE_WORKER_ENTRY_CONSUMED_NO_GPU_AUTHORITY'
ENTRY_KEYS = ('schema','status','cpu_only','worker_native_consumption','context_join',
              'actual_authority','gpu_capability_issued','model_authority','reference_authority',
              'model_calls','arrays_decoded','material_files_current_verified',
              'current_gpu_target_verified','native_gpu_proofs_issued','training_authorized')


class EntryError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EntryError(message)


def _native():
    # Explicit CPU entry paths use exactly this canonical module registry. An
    # imported copy, receipt reconstruction or caller callback is not authority.
    from assets import development_sampling_native_custody_v2 as native
    return native


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False)


def _context_join(receipt, expected_context, *, role):
    native = _native()
    native.validate_envelope(expected_context)
    native.validate_receipt(receipt)
    require(type(role) is str and role in ('PARENT','WORKER') and receipt['role'] == role,
            'Original CPU entry role must match its exact parent or worker path')
    for field in native.CONTEXT_KEYS:
        require(_canonical(receipt[field]) == _canonical(expected_context[field]),
                'Original CPU entry context differs: ' + field)
    require(receipt['cpu_only'] is True and receipt['native_observation_verified'] is True
            and receipt['cpu_entry_consumed'] is True, 'Concrete consumed CPU native observation required')
    for field in ('actual_authority','gpu_capability_issued','model_authority','reference_authority',
                  'material_files_current_verified','arrays_decoded'):
        require(receipt[field] is False, 'CPU entry cannot claim GPU/model/reference/current array authority: ' + field)
    require(type(receipt['model_calls']) is int and receipt['model_calls'] == 0,
            'CPU entry contains zero model calls')
    require(receipt['job_handle_access'] == ('QUERY_ONLY_WORKER' if role == 'WORKER' else 'ORIGINAL_PARENT'),
            'Original parent handle or query-only worker duplicate required')
    from assets import development_sampling_qpc_contract_v1 as qpc
    tick = qpc.require_domain(receipt['descriptor'],receipt['native_clock_sample'])
    require(receipt['descriptor']['owner_start_tick'] <= tick < receipt['descriptor']['owner_deadline_tick'],
            'CPU entry must remain inside the original QPC owner interval')
    return dict(schema=SCHEMA,status='CPU_NATIVE_CONTEXT_STRUCTURE_JOINED_NOT_ADMISSION',
        role=role, validation_only=True, cpu_only=True,
        original_owner=copy.deepcopy(receipt['owner']), original_worker=copy.deepcopy(receipt['worker']),
        original_descriptor=copy.deepcopy(receipt['descriptor']), observed_tick=tick,
        source_bindings=copy.deepcopy(receipt['source_bindings']),
        runtime_profile=copy.deepcopy(receipt['runtime_profile']),
        material_profile_sha256=receipt['material_profile_sha256'],
        context_field_count=len(native.CONTEXT_KEYS), original_context_exactly_joined=True,
        actual_admission=False, actual_authority=False, gpu_capability_issued=False,
        model_authority=False, reference_authority=False, model_calls=0, arrays_decoded=False,
        material_files_current_verified=False, current_gpu_target_verified=False,
        native_gpu_proofs_issued=False, training_authorized=False)


def validate_worker_entry_receipt(receipt, expected_context):
    """Pure structural CPU observation review; handwritten JSON grants nothing."""
    return _context_join(receipt,expected_context,role='WORKER')


def consume_worker_entry(capability, *, expected_context):
    """Consume one canonical live CPU worker token before adaptive validation.

    This cannot call old actual model/backend factories. The actual native
    issuer/consumer checks the original Job, process birth, QPC and source/runtime
    byte custody. No callback or JSON token can replace that concrete front door.
    """
    receipt = _native().consume_cpu_custody(capability)
    joined = validate_worker_entry_receipt(receipt,expected_context)
    return dict(schema=WORKER_SCHEMA,status=WORKER_STATUS,cpu_only=True,
        worker_native_consumption=copy.deepcopy(receipt),context_join=joined,
        actual_authority=False,gpu_capability_issued=False,model_authority=False,
        reference_authority=False,model_calls=0,arrays_decoded=False,
        material_files_current_verified=False,current_gpu_target_verified=False,
        native_gpu_proofs_issued=False,training_authorized=False)


def _worker_entry(value, expected_context):
    require(type(value) is dict and set(value) == set(ENTRY_KEYS), 'Closed CPU worker entry result required')
    require(value['schema'] == WORKER_SCHEMA and value['status'] == WORKER_STATUS
            and value['cpu_only'] is True, 'Concrete CPU worker entry result schema and scope required')
    for field in ('actual_authority','gpu_capability_issued','model_authority','reference_authority',
                  'arrays_decoded','material_files_current_verified','current_gpu_target_verified',
                  'native_gpu_proofs_issued','training_authorized'):
        require(value[field] is False,'CPU worker result cannot escalate scope: ' + field)
    require(type(value['model_calls']) is int and value['model_calls'] == 0,'CPU worker result contains zero model calls')
    joined = validate_worker_entry_receipt(value['worker_native_consumption'],expected_context)
    require(_canonical(joined) == _canonical(value['context_join']),
            'Worker context result must equal the complete original pure join')
    return value['worker_native_consumption'],joined


def validate_entry_pair(parent_receipt, worker_entry, *, expected_context):
    """Pure post-consumption parent/worker join; it never issues live authority."""
    parent_join = _context_join(parent_receipt,expected_context,role='PARENT')
    worker_receipt,worker_join = _worker_entry(worker_entry,expected_context)
    require(worker_join['observed_tick'] <= parent_join['observed_tick'],
            'Worker consumption must precede parent acceptance in the same original QPC domain')
    return dict(schema=SCHEMA,status='CPU_NATIVE_PARENT_WORKER_ENTRY_PAIR_JOINED_NOT_ADMISSION',
        validation_only=True,cpu_only=True,original_context_exactly_joined=True,
        worker_observed_tick=worker_join['observed_tick'],parent_observed_tick=parent_join['observed_tick'],
        original_descriptor=copy.deepcopy(parent_receipt['descriptor']),
        original_owner=copy.deepcopy(parent_receipt['owner']),original_worker=copy.deepcopy(worker_receipt['worker']),
        material_profile_sha256=parent_receipt['material_profile_sha256'],
        actual_admission=False,actual_authority=False,gpu_capability_issued=False,
        model_authority=False,reference_authority=False,model_calls=0,arrays_decoded=False,
        material_files_current_verified=False,current_gpu_target_verified=False,
        native_gpu_proofs_issued=False,training_authorized=False)


def require_real_backend_capability(value):
    """Canonical unconditional CPU-token refusal before model/file/device work."""
    return _native().require_real_gpu_capability(value)


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',live_cpu_worker_consumer_implemented=True,
        default_native_calls=0,default_file_reads=0,model_calls=0,arrays_decoded=False,
        material_binding_metadata_only=True,material_files_current_verified=False,
        original_material_profile_sha256='fc7bdb01da838dcc09a61daa07292f736b2f2f9abf26d974b13592670e8d5db1',
        actual_authority=False,gpu_capability_issued=False,model_authority=False,
        reference_authority=False,current_gpu_target_verified=False,native_gpu_proofs_issued=False,
        training_authorized=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ['--describe']:
        print(json.dumps(describe(),sort_keys=True));return 0
    print(json.dumps(dict(status='NOT_ADMITTED',reason='ORIGINAL_CANONICAL_NATIVE_CPU_TOKEN_REQUIRED',
        actual_authority=False,gpu_capability_issued=False,model_calls=0,arrays_decoded=False),sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
