"""Disabled independent U/W32 learning runtime. Import/preparation never train.

This entry needs a new explicit64-update start scope; a zero-update admission
cannot enter it. Future motion-quality work is neither executed nor queued.
"""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_learning_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,await_release,WindowsJob,python_command,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWN

FILES=('utils/c010_split_learning_contract_v1.py','utils/c010_split_V_optimizer_v1.py',
    'utils/c010_split_learning_ports_v1.py','assets/run_c010_split_learning_v1.py','assets/verify_c010_split_learning_v1.py')


def prepare():
    design=C.read(C.DESIGN);handoff=C.read(ROOT/'logs/c010_whitened_finite_design_20261025/final_handoff_v1.json')
    gpu=C.read(ROOT/'logs/c010_whitened_zero_runtime_v2_20261025/fixed_GPU_result_handoff_v1.json')
    old=C.read(next(b['path'] for b in gpu['bindings'] if Path(b['path']).name=='enabled_protocol_v1.json'))
    limits=copy.deepcopy(design['training_limits']);limits['CPU_scoring_seconds']=limits.pop('CPU_readback_seconds')
    sources=handoff['source_and_input_bindings']+handoff['bindings']+gpu['source_bindings']+gpu['bindings']
    sources += [file_binding(ROOT/f) for f in FILES]+[file_binding(C.DESIGN),file_binding(ROOT/'logs/c010_whitened_finite_design_20261025/implementation_requirements_v1.json')]
    p=dict(schema='c010_split_learning_runtime_v1',protocol_file=str(C.DEFAULT),design_binding=file_binding(C.DESIGN),design=design,tasks=design['tasks'],
        execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,
        limits=limits,source_bindings=list({b['path']:b for b in sources}.values()),
        original_candidate_binding=old['original_candidate_binding'],parent=old['parent'],parent_loader_source_bindings=old['parent_loader_source_bindings'],
        factory_handoff_binding=old['factory_handoff_binding'],quality_execution_implemented=False,automatic_quality_start=False,queued_actions=[])
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,p);C.sources(C.load())
    print(dict(status='SPLIT_LEARNING_RUNTIME_IMPLEMENTED_DISABLED',planned_fields=736,planned_updates=64,actual_updates=0))


def worker(p,token,root,check):
    ports=None
    try:
        import psutil
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Host RAM floor before tensor/model load')
        require(psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Output disk floor')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'GPU floor before parent load')
        torch.cuda.reset_peak_memory_stats()
        from utils.c010_split_learning_ports_v1 import RealPorts
        ports=RealPorts(p,token,root,check);C.drive(p,ports,check)
    except BaseException as exc:
        if not (root/'worker_result_v1.json').exists():
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_split_learning_worker_v1',protocol_sha256=token['protocol_sha256'],
                attempt_nonce=token['nonce'],fields=0,VJPs=0,updates=0,optimizer_instances=0,
                failure=dict(type=type(exc).__name__,message=str(exc)),quality_evaluated=False,queued_actions=[]))
        raise


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils.c010_split_learning_ports_v1 import audit_worker
    worker=C.read(root/'worker_result_v1.json')
    require(worker['origin']=='prospective_learning' and worker['protocol_sha256']==C.digest(p) and worker['attempt_nonce']==token['nonce'],'Actual worker identity; synthetic artifacts cannot enter real scorer')
    result=audit_worker(p,root,worker,check);C.sources(p);check()
    result.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'))
    bounded_json(root/'CPU_readback_v1.json',result)


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact learning stage identity')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);start=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Learning deadline/STOP')
        if kind=='scorer':require(now-start<p['limits']['CPU_scoring_seconds'],'CPU learning readback deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes']
                and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Learning GPU peak budget')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


def run(p,output,scope):
    C.admit(p,scope);C.sources(p)
    path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    def command(mode,token_path,sha):
        return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(token_path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir'])
    w=C.read(root/'worker_result_v1.json');r=C.read(root/'CPU_readback_v1.json')
    require(r['status']=='NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY' and r['protocol_sha256']==C.digest(p)
        and r['attempt_nonce']==token['nonce'],'Complete new Adam snapshot audit')
    for b in [s['binding'] for s in w['snapshots']]+[s['binding'] for s in w['traces']]+[w['observations_binding']]:
        require(file_binding(b['path'])==b,'Worker artifacts unchanged by scorer')
    C.sources(p)
    complete=dict(schema='c010_split_learning_completion_v1',status='FIXED_U_W32_LEARNING_COMPLETE_NOT_QUALITY',
        protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],fields=w['fields'],VJPs=w['VJPs'],updates=w['updates'],
        operation_decision=w['operation_decision'],resources_closed=True,quality_evaluated=False,
        automatic_quality_start=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root);reserve=len(__import__('json').dumps(complete,indent=2).encode('utf-8'))
    require(time.monotonic()<token['owner_deadline'] and total+reserve<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'Final learning publication budget')
    bounded_json(root/'completion_v1.json',complete);print(complete)


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--scope',type=Path);q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(a.protocol)
        require(all(p[k] is True for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'Learning disabled before token/output/data/model/optimizer')
        if a.run:run(p,a.out,None if a.scope is None else file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
