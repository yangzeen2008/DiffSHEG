"""Disabled exact x2 U/W32 learning with a controlled U gate stop. Import/preparation never train.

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
from utils import c010_x2_learning_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,await_release,WindowsJob,python_command,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWN

DEFAULT=C.DEFAULT

FILES=('utils/c010_split_learning_contract_v1.py','utils/c010_split_V_optimizer_v1.py',
    'utils/c010_split_learning_ports_v1.py','assets/run_c010_split_learning_v1.py','assets/verify_c010_split_learning_v1.py')


def prepare():
    base=C.OLD.load(C.BASE);C.OLD.sources(base);p=copy.deepcopy(base);d=C.read(C.DESIGN)
    p.update(schema='c010_x2_learning_runtime_v1',protocol_file=str(DEFAULT),design_binding=file_binding(C.DESIGN),
        base_runtime_binding=file_binding(C.BASE),design=d,tasks=d['tasks'],automatic_retry=False,automatic_extension=False)
    limits=copy.deepcopy(d['training_limits']);limits['CPU_scoring_seconds']=limits.pop('CPU_readback_seconds');p['limits']=limits
    for key in C.FLAGS:p[key]=False
    files=('utils/c010_x2_learning_contract_v1.py','utils/c010_x2_learning_readback_v1.py',
        'assets/run_c010_x2_learning_v1.py','assets/verify_c010_x2_control_v1.py')
    inputs=[file_binding(C.DESIGN),file_binding(C.BASE),file_binding(ROOT/'logs/c010_common_initial_effect_x2_design_20261025/final_handoff_v1.json')]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+inputs+[file_binding(ROOT/f) for f in files]}.values())
    DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,p);C.sources(C.load())
    print(dict(status='X2_LEARNING_CONTROLLER_IMPLEMENTED_DISABLED',actual_updates=0))




def worker(p,token,root,check):
    ports=None
    try:
        import psutil
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Host RAM floor before tensor/model load')
        require(psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Output disk floor')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'GPU floor before parent load')
        torch.cuda.reset_peak_memory_stats()
        from utils.c010_split_learning_ports_v2 import RealPorts
        ports=RealPorts(p,token,root,check);C.drive(p,ports,check)
    except BaseException as exc:
        if not (root/'worker_result_v1.json').exists():
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_split_learning_worker_v1',protocol_sha256=token['protocol_sha256'],
                attempt_nonce=token['nonce'],fields=0,VJPs=0,updates=0,optimizer_instances=0,
                failure=dict(type=type(exc).__name__,message=str(exc)),quality_evaluated=False,queued_actions=[]))
        raise


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    w=C.read(root/'worker_result_v1.json')
    require(w['origin']=='prospective_learning' and w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'],'Actual x2 worker; synthetic/old results cannot enter real scorer')
    view=C.classify(p,w)
    from utils.c010_x2_learning_readback_v1 import audit_worker
    result=audit_worker(p,root,w,check);C.sources(p);check()
    result.update(terminal_kind=view['kind'],protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'))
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
    w=C.read(root/'worker_result_v1.json');reader=C.read(root/'CPU_readback_v1.json')
    require(reader['protocol_sha256']==C.digest(p) and reader['attempt_nonce']==token['nonce']
        and reader['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact x2 CPU readback identity and worker bytes')
    filename,header=C.publication(p,w,reader)
    for b in [s['binding'] for s in w['snapshots']]+[s['binding'] for s in w['traces']]+[w['observations_binding']]:
        require(file_binding(b['path'])==b,'X2 artifacts unchanged by readback')
    C.sources(p)
    require(not (root/('operation_stop_v1.json' if filename=='completion_v1.json' else 'completion_v1.json')).exists(),'No simultaneous stop and complete publication')
    result=dict(**header,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],terminal_kind=w['terminal_kind'],
        fields=w['fields'],VJPs=w['VJPs'],updates=w['updates'],scheme_updates=w['scheme_updates'],operation_decision=w['operation_decision'],controlled_stop=w['controlled_stop'],
        resources_closed=True,quality_evaluated=False,automatic_quality_start=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root);reserve=len(__import__('json').dumps(result,indent=2).encode('utf-8'))
    require(time.monotonic()<token['owner_deadline'] and total+reserve<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'X2 terminal publication budget')
    bounded_json(root/filename,result);print(dict(status=result['status'],fields=result['fields'],updates=result['updates'],quality_eligible=result['quality_eligible']))



if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--scope',type=Path);q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(DEFAULT if a.protocol is None else a.protocol)
        require(all(p[k] is True for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'X2 learning disabled before token/output/data/model/optimizer')
        if a.run:run(p,a.out,None if a.scope is None else file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
