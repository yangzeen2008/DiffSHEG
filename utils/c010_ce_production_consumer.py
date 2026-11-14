"""Strict terminal consumer: reconcile every producer-derived runtime field.

Extends the frozen owner bridge's readback without changing its tested bytes.
Neither a hash nor this audit authenticates an external scientific producer.
"""
from pathlib import Path

from utils.c010_ce_production_owner import read_completion,attestations
from utils.c010_ce_sealed_attempt import read_binding
from utils.c010_original_endpoint_driver import require
from utils.c010_es_owned_process import output_sizes


def audit_completion(root,plan,origin):
    complete,decision=read_completion(root,plan,origin);root=Path(root).resolve(strict=True)
    token=read_binding(complete['bindings']['token'],root)
    life=read_binding(complete['bindings']['lifecycle'],root)
    seal=read_binding(complete['bindings']['worker'],root)
    worker=read_binding(seal['outputs']['worker'],root)
    payload=read_binding(complete['bindings']['evidence'],root);r=payload['runtime']
    mapping=dict(counter_kind='counters_kind',real_model_calls='actual_model_calls',real_optimizer_updates='actual_optimizer_updates',
        pending_optimizer_update='pending_optimizer_update',phase_seconds='phase_seconds',tasks='tasks',
        optimizer_updates='optimizer_updates',update_attempts='update_attempts',initializations='initializations',monitors='monitors',
        actual_full_field_calls_including_recompute='field_ledger_total',peak_GPU_allocated_bytes='peak_GPU_allocated_bytes',
        peak_GPU_reserved_bytes='peak_GPU_reserved_bytes')
    for runtime_key,worker_key in mapping.items():
        require(r[runtime_key]==worker[worker_key],'Terminal runtime differs from accepted worker: '+runtime_key)
    for key in ('CPU_scoring_seconds','peak_tree_RSS_bytes'):
        require(r[key]==life[key],'Terminal runtime differs from measured owner: '+key)
    require(r['worker_seconds']==life['worker_completed_elapsed'] and r['owned_stages_completed_seconds']==life['completed_elapsed'],
            'Terminal owner clock mapping mismatch')
    for key,value in attestations(root,plan,token,worker).items():
        require(r[key] is value,'Terminal producer attestation differs: '+key)
    total,logs=output_sizes(root)
    require(total<=plan['limits']['output_bytes'] and logs<=plan['limits']['log_bytes'],'Archived production output caps')
    return complete,decision
