"""One owned two-parent-load probe, with neural calls/AD/optimizers blocked.

This entry cannot run learning, loss graphs or motion sampling. Passing the
probe never admits the consumed U/W learning attempt or its quality stage.
"""
import argparse
import copy
import datetime
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_learning_contract_v1 as L
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,await_release,WindowsJob,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWN

LEARNING=ROOT/'logs/c010_split_learning_runtime_v2_20261025/disabled_protocol_v2.json'
REPAIR=ROOT/'logs/c010_repeat_loader_repair_20261025/final_handoff_v1.json'


def load(path):
    path=Path(path).resolve();p=L.read(path)
    require(p['schema']=='c010_two_parent_load_probe_v1' and p['protocol_file']==str(path),'Explicit parent-load-only protocol')
    require(p['execution_enabled'] is True and p['training_authorized'] is False and p['parent_loads']==2
        and p['fields']==p['AD']==p['optimizer_instances']==p['updates']==p['sampling']==0,'Two loads, no model calls or learning')
    require(p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'One immutable probe')
    require(p['learning_template_binding']==file_binding(LEARNING) and p['repair_handoff_binding']==file_binding(REPAIR),'Actual repaired source lineage')
    original=L.load(LEARNING)
    limits=copy.deepcopy(original['limits']);limits.update(owner_seconds=120,worker_seconds=90,watchdog_seconds=105,CPU_scoring_seconds=20,output_bytes=8<<20,log_bytes=4<<20)
    require(p['limits']==limits and p['parent']==original['parent'] and p['parent_loader_source_bindings']==original['parent_loader_source_bindings'],'Original resource floors/model convention, smaller bounded probe')
    return p


def sources(p):
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Probe source/input bytes unchanged')


def admit(p,binding):
    require(binding['bytes']<=65536 and file_binding(binding['path'])==binding,'One bounded read-only probe scope')
    a=L.read(binding['path'])
    require(a['schema']=='c010_two_parent_load_start_v1' and a['source']=='direct_user_message' and a['user_instruction']=='继续推进'
        and a['intent']=='one_two_parent_load_probe_no_fields_AD_optimizers_updates_or_sampling'
        and a['protocol_sha256']==L.digest(p) and a['limits']==p['limits'] and a['allow_retry'] is False,'Exact continuation scope')


def prepare():
    import psutil
    import subprocess
    base=L.load(LEARNING);L.sources(base);h=L.read(REPAIR)
    for b in h['bindings']+h['source_bindings']:require(file_binding(b['path'])==b,'Repair/evidence unchanged')
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10).stdout.strip())*(1<<20)
    require(free>=base['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=base['limits']['minimum_available_host_bytes']
        and psutil.disk_usage(str(ROOT)).free>=base['limits']['minimum_free_output_disk_bytes'],'Fixed startup floors before reserving attempt')
    root=ROOT/'logs'/('c010_repeat_parent_GPU_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    limits=copy.deepcopy(base['limits']);limits.update(owner_seconds=120,worker_seconds=90,watchdog_seconds=105,CPU_scoring_seconds=20,output_bytes=8<<20,log_bytes=4<<20)
    path=root/'enabled_probe_protocol_v1.json'
    p=dict(schema='c010_two_parent_load_probe_v1',protocol_file=str(path),execution_enabled=True,training_authorized=False,parent_loads=2,fields=0,AD=0,optimizer_instances=0,updates=0,sampling=0,
        parent=base['parent'],parent_loader_source_bindings=base['parent_loader_source_bindings'],limits=limits,learning_template_binding=file_binding(LEARNING),repair_handoff_binding=file_binding(REPAIR),
        source_bindings=list({b['path']:b for b in base['source_bindings']+[file_binding(LEARNING),file_binding(REPAIR),file_binding(__file__)]}.values()),
        automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(path,p);load(path);sources(p)
    scope=dict(schema='c010_two_parent_load_start_v1',source='direct_user_message',user_instruction='继续推进',intent='one_two_parent_load_probe_no_fields_AD_optimizers_updates_or_sampling',
        protocol_sha256=L.digest(p),limits=limits,allow_retry=False,accepted_context_binding=file_binding(REPAIR))
    bounded_json(root/'single_probe_scope_v1.json',scope)
    print(dict(root=str(root),status='ONE_ZERO_UPDATE_TWO_LOAD_PROBE_PREPARED'))


def worker(p,token,root,check):
    attempts=0;pairs=[];blocked=dict(neural_forward=0,AD=0,optimizer=0);failure=None;details={}
    import psutil
    require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Worker host/disk floors')
    import torch
    from unittest.mock import patch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Worker GPU floor before parent constructors')
    torch.cuda.reset_peak_memory_stats()
    def deny(kind):
        def blocked_call(*a,**kw):blocked[kind]+=1;raise ValueError('Forbidden operation during parent-load-only probe: '+kind)
        return blocked_call
    try:
        with patch.object(torch.nn.Module,'_call_impl',deny('neural_forward')),patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')):
            from utils import c010_repeat_parent_loader_v1 as loader
            plan=dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings'])
            for stage in range(2):
                check();attempts+=1;pairs.append(loader.load_original_parents(plan,check_budget=check))
                if stage==0:
                    package=loader._ROUTE.package;leaf_objects={name:row[0] for name,row in loader._ROUTE.leaves.items()}
                    # Import the real between-load dependencies, without entering a graph or reading banks.
                    from utils import c010_split_learning_ports_v2,c010_whitened_original_objective_v2,c010_original_source_adapter
            models=[m for pair in pairs for m in (pair.reference,pair.candidate)]
            require(len({id(m) for m in models})==4,'Four distinct actual parent objects')
            storages=[{(str(q.device),q.untyped_storage().data_ptr()) for q in m.parameters() if q.numel()} for m in models]
            require(all(not (storages[i]&storages[j]) for i in range(4) for j in range(i)),'No parent parameter storage aliases across either pair')
            from assets.measure_c010_e095_fixed_risk_v1 import model_hash
            hashes=[model_hash(m) for m in models]
            require(all(x==p['parent']['expected_model_state_sha256_from_archive'] for x in hashes),'Both actual parent pairs exact E9 state after second load')
            for pair in pairs:pair._unchanged_parents()
            require(loader._ROUTE.package is package and all(loader._ROUTE.leaves[name][0] is obj for name,obj in leaf_objects.items()) and not loader._ROUTE.poisoned,'Same actual owned route survives between-load imports')
            require(not any(n.split('.')[0] in ('trainers','runner') for n in sys.modules),'No trainer or runner lifecycle imported')
            details=dict(model_state_sha256=hashes,four_actual_parent_objects=True,no_parent_parameter_storage_aliases=True,
                original_parent_guards_pass=True,same_owned_package_object=True,between_load_real_dependency_imports=True,
                dataset_leaves={name:row[1] for name,row in loader._ROUTE.leaves.items()})
            check();require(not any(blocked.values()),'No forbidden operation attempted')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_two_parent_load_worker_v1',origin='actual_GPU_parent_loading_only',protocol_sha256=L.digest(p),attempt_nonce=token['nonce'],
            failure=failure,parent_load_attempts=attempts,parent_pairs_loaded=len(pairs),fields=0,AD=0,optimizer_instances=0,updates=0,sampling=0,label_payload_loads=0,
            forbidden_operation_attempts=blocked,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            details=details,queued_actions=[]))


def scorer(p,token,root,check):
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Separate metadata-only CPU reader')
    w=L.read(root/'worker_result_v1.json');check()
    require(w['schema']=='c010_two_parent_load_worker_v1' and w['origin']=='actual_GPU_parent_loading_only' and w['failure'] is None
        and w['protocol_sha256']==L.digest(p) and w['attempt_nonce']==token['nonce'] and w['parent_load_attempts']==w['parent_pairs_loaded']==2,'Actual complete two-load worker')
    require(all(w[k]==0 for k in ('fields','AD','optimizer_instances','updates','sampling','label_payload_loads')) and not any(w['forbidden_operation_attempts'].values()),'Zero actual and attempted forbidden operations')
    d=w['details'];require(all(d[k] is True for k in ('four_actual_parent_objects','no_parent_parameter_storage_aliases','original_parent_guards_pass','same_owned_package_object','between_load_real_dependency_imports')),'Actual loader isolation metadata')
    require(len(d['model_state_sha256'])==4 and all(x==p['parent']['expected_model_state_sha256_from_archive'] for x in d['model_state_sha256']),'Four E9 state hashes')
    for b in d['dataset_leaves'].values():require(file_binding(b['path'])==b,'Dataset leaf bytes unchanged')
    sources(p);check()
    bounded_json(root/'CPU_readback_v1.json',dict(status='ACTUAL_TWO_PARENT_LOAD_METADATA_READBACK_PASS_NOT_LEARNING_OR_QUALITY',protocol_sha256=L.digest(p),attempt_nonce=token['nonce'],
        worker_binding=file_binding(root/'worker_result_v1.json'),CPU_neural_forwards=0,CPU_AD=0,CPU_updates=0,quality_evaluated=False))


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);sources(p)
    require(token['protocol_sha256']==L.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact owned probe identity')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);started=time.monotonic();last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Probe deadline/STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Probe CPU deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Probe GPU peaks')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    except BaseException as exc:
        if kind=='worker' and not (root/'worker_result_v1.json').exists():bounded_json(root/'worker_result_v1.json',dict(schema='c010_two_parent_load_startup_failure_v1',failure=dict(type=type(exc).__name__,message=str(exc)),parent_pairs_loaded=0,fields=0,AD=0,updates=0))
        raise
    finally:job.close()


def run(p,output,scope):
    admit(p,scope);sources(p);path=Path(scope['path'])
    bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=L.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);sources(p)
    r=L.read(root/'CPU_readback_v1.json');require(r['protocol_sha256']==L.digest(p) and r['attempt_nonce']==token['nonce'],'Exact metadata readback')
    result=dict(status='ACTUAL_GPU_TWO_PARENT_LOADS_PASS_ZERO_FIELDS_AD_OPTIMIZERS_UPDATES',protocol_sha256=L.digest(p),attempt_nonce=token['nonce'],
        parent_pairs_loaded=2,fields=0,AD=0,optimizer_instances=0,updates=0,sampling=0,resources_closed=True,quality_evaluated=False,training_admitted=False,
        bindings=[file_binding(root/f) for f in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'Probe completion budget')
    bounded_json(root/'completion_v1.json',result);print(dict(status=result['status'],updates=0,output=str(root)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):group.add_argument('--'+name,action='store_true')
    parser.add_argument('--protocol',type=Path);parser.add_argument('--scope',type=Path);parser.add_argument('--out',type=Path);parser.add_argument('--token',type=Path);parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
