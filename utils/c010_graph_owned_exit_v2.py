"""Retain graph resources until a validated owned worker process exits.

This contains a native-release failure using the existing process boundary;
it does not repair or certify a CUDA/PyTorch destructor implementation.
"""
import os
import sys
from pathlib import Path
from utils.c010_es_owned_process import Identity,WindowsJob,require

_LEASES=[]


def retain_until_owned_exit(manager):
    require(manager.active and manager not in _LEASES,'One live decoder manager release boundary')
    _LEASES.append(manager)  # before any graph-owning Python reference can disappear
    for b in manager.blocks:
        if b.had_forward:b.module.forward=b.old_forward_attribute
        else:delattr(b.module,'forward')
    manager.active=False
    r=manager.receipt();require(r['all_forward_methods_restored'],'Restore all original decoder methods')
    r.update(graphs_retained_until_process_exit=True,explicit_graph_reset_attempted=False,release_kind='owned_process_exit_after_synchronization')
    return r


def exit_owned(token,root,code,*,read):
    require(type(code) is int and code in (0,2),'Explicit success/failure owned exit')
    release=read(Path(root)/'worker_release_v1.json')
    require(release['nonce']==token['nonce'] and release['stage']=='worker' and Identity.observe(os.getpid())==Identity(**release['child'])
        and Identity(**token['owner']).alive(),'Exact released worker and live original owner')
    job=WindowsJob(token['job_name'],open_existing=True)
    try:require(os.getpid() in job.members(),'Only exit this owned worker process')
    finally:job.close()
    receipt=read(Path(root)/('worker_exit_ready_v2.json' if code==0 else 'worker_exit_failure_v2.json'))
    require(receipt['protocol_sha256']==token['protocol_sha256'] and receipt['attempt_nonce']==token['nonce'],'Exact durable pre-exit receipt')
    if code==0:require(receipt['status']=='OWNED_GRAPH_WORKER_READY_TO_EXIT_NO_DESTRUCTOR_RELEASE' and _LEASES,'Success requires held graph leases and durable complete capture')
    sys.stdout.flush();sys.stderr.flush()
    # Windows reclaims this process' CUDA context and handles. The owner still
    # requires the exact child exit code, empty Job, and independent CPU reader.
    os._exit(code)
