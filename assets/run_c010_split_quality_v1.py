"""Independent U/W32 zero-update quality workflow, disabled by default.

No training/optimizer/AD API. Templates cannot run or bind synthetic learned
snapshots. All32 raw captures must complete before the CPU label role starts.
"""
import argparse
import copy
import gc
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_quality_contract_v1 as Q
from utils import c010_split_learning_contract_v1 as L
from utils.c010_es_owned_process import bounded_json,file_binding,require,await_release,WindowsJob,python_command,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWN


def prepare():
    learning=L.load();L.sources(learning);old=Q.read(Q.OLD/'enabled_protocol_v1.json');d=Q.read(L.DESIGN)
    cases=[dict(index=16*i+c['index'],scheme=s,case_index=c['index'],identity=c['identity']) for i,s in enumerate(Q.SCHEMES) for c in old['cases']]
    limits=copy.deepcopy(old['limits']);limits.update({k:d['physical_assessment'][k] for k in ('owner_seconds','worker_seconds','watchdog_seconds','CPU_scoring_seconds')});limits['output_bytes']=128<<20
    files=['utils/c010_split_quality_contract_v1.py','utils/c010_split_quality_capture_v1.py','assets/run_c010_split_quality_v1.py','assets/verify_c010_split_quality_v1.py','tests/regression/c010_arm_screen_metrics_checks.py']
    bindings=learning['source_bindings']+old['source_bindings']+[file_binding(ROOT/f) for f in files]
    bindings += [file_binding(L.DEFAULT),file_binding(L.DESIGN),file_binding(Q.OLD/'enabled_protocol_v1.json'),file_binding(Q.OLD/'actual_run/paired_metrics_v1.json'),
        file_binding(ROOT/'logs/c010_split_learning_runtime_20261025/implementation_handoff_v1.json')]
    p=dict(schema='c010_split_quality_protocol_v1',protocol_file=str(Q.DEFAULT),execution_enabled=False,execution_ready=False,training_authorized=False,
        learning_protocol_binding=file_binding(L.DEFAULT),design_binding=file_binding(L.DESIGN),old_quality_protocol_binding=file_binding(Q.OLD/'enabled_protocol_v1.json'),
        cases=cases,data=old['data'],parent=old['parent'],parent_loader_source_bindings=old['parent_loader_source_bindings'],
        factory_handoff_binding=learning['factory_handoff_binding'],cached_C32_metrics_binding=file_binding(Q.OLD/'actual_run/paired_metrics_v1.json'),
        field_cap=51200,updates=0,AD=0,optimizer_instances=0,limits=limits,learning_completion_binding=None,learning_proof_bindings=[],endpoints={},
        source_bindings=list({b['path']:b for b in bindings}.values()),automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    Q.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(Q.DEFAULT,p);Q.sources(Q.load())
    print(dict(status='NEW_QUALITY_TEMPLATE_IMPLEMENTED_DISABLED_NO_LEARNED_ENDPOINTS',cases=32,actual_fields=0,updates=0))


def generate(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Generation startup host RAM')
    require(psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Generation disk floor')
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Generation GPU floor')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_split_quality_capture_v1 import restore_real_endpoint,capture
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    e=None;cases=[];fields=0;scheme=None;state_hash=None;failure=None;unchanged=[]
    inputs=BoundInputs(p,check_budget=check,read_receipt=lambda r:(_ for _ in ()).throw(ValueError('No labels in generation')))
    def tick():
        nonlocal fields
        check();require(fields<51200,'Absolute quality field cap');fields+=1
    def frozen():
        require(_tree_hash(e.adapter.state_dict())==state_hash and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
            and all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()),'Frozen inference state and no gradient buffers')
    try:
        for task in p['cases']:
            check()
            if scheme!=task['scheme']:
                if e is not None:frozen();unchanged.append(scheme);e=None;gc.collect();torch.cuda.empty_cache()
                scheme=task['scheme'];e,_=restore_real_endpoint(p,scheme,check);state_hash=_tree_hash(e.adapter.state_dict())
            row=p['data']['development'][task['case_index']//2]
            features,_=inputs.conditions(row,device=e._engine.device)
            m=capture(e,features,make_noise_schedule(1,task['identity']['seed'],device=e._engine.device),task,p,root/f'case_{task["index"]:02d}',token['worker_deadline'],check,on_field=tick)
            cases.append(m)
            require(fields==1600*len(cases) and fields<=51200 and inputs.payload_reads==0,'Strict complete-case accounting and label-free input')
        frozen();unchanged.append(scheme)
        index=dict(schema='c010_split_quality_index_v1',origin='prospective_quality',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],cases=cases)
        generation=dict(protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],failure=None,completed_cases=32,fields=51200,updates=0,AD=0,label_payload_reads=0,all_states_unchanged=True)
        Q.index_check(p,index,generation,root,token['nonce']);bounded_json(root/'capture_index_v1.json',index)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_split_quality_generation_v1',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],
            failure=failure,completed_cases=len(cases),fields=fields,updates=0,AD=0,label_payload_reads=inputs.payload_reads,
            all_states_unchanged=unchanged==list(Q.SCHEMES),unchanged_schemes=unchanged,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))


def score(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    require(not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Separate CPU scorer')
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_split_quality_capture_v1 import measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    import numpy as np
    index=Q.read(root/'capture_index_v1.json');generation=Q.read(root/'worker_result_v1.json')
    Q.index_check(p,index,generation,root,token['nonce'])  # before constructing a label reader
    require(file_binding(p['cached_C32_metrics_binding']['path'])==p['cached_C32_metrics_binding'],'Original C32/E9 comparison bytes')
    old={(r['clip'],r['seed']):r for r in Q.read(p['cached_C32_metrics_binding']['path'])['cases']}
    labels={};receipts=[];inputs=BoundInputs(p,check_budget=check,read_receipt=receipts.append);rows=[]
    for m in index['cases']:
        check();key=m['identity']['clip'],m['identity']['seed'];arrays=_read_capture_arrays(m['arrays_binding']['path'],np)
        if key not in labels:labels[key]=inputs.development_label(m['identity'])
        metrics=measure_capture(m,arrays,labels[key]);require(metrics['baseline']==old[key]['baseline'],'Exact existing E9 metric parity')
        rows.append(dict(**m['identity'],scheme=m['scheme'],endpoint_update=32,protected_values_equal=True,**metrics))
    require(inputs.payload_reads==len(labels)==16 and len(rows)==32,'All32 captures before16 unique opened label reads')
    decision=Q.evaluate(rows,p['data']['development'],{key:value['candidate'] for key,value in old.items()},origin='prospective_quality')
    decision.update(protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'])
    bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_split_quality_metrics_v1',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],
        cases=rows,unique_opened_label_reads=16,label_receipts=receipts,actual_model_calls=0,updates=0,AD=0))
    bounded_json(root/'quality_decision_v1.json',decision);check()


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);Q.admit(p,token['launch_scope']);Q.sources(p)
    require(token['protocol_sha256']==Q.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact quality stage scope')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);start=time.monotonic();last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Quality deadline/STOP')
        if kind=='scorer':require(now-start<p['limits']['CPU_scoring_seconds'],'Independent CPU score deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Quality GPU peak budget')
    try:
        if kind=='worker':generate(p,token,root,check)
        else:score(p,token,root,check)
    except BaseException as exc:
        if kind=='worker' and not (root/'worker_result_v1.json').exists():
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_split_quality_generation_v1',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],
                failure=dict(type=type(exc).__name__,message=str(exc)),completed_cases=0,fields=0,updates=0,AD=0,label_payload_reads=0,all_states_unchanged=False,queued_actions=[]))
        raise
    finally:job.close()


def run(p,output,scope):
    Q.admit(p,scope);Q.sources(p)
    path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,token,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(token),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir'])
    index=Q.read(root/'capture_index_v1.json');generation=Q.read(root/'worker_result_v1.json');Q.index_check(p,index,generation,root,token['nonce']);Q.sources(p)
    decision=Q.read(root/'quality_decision_v1.json');metrics=Q.read(root/'paired_metrics_v1.json')
    require(decision['origin']=='prospective_quality' and metrics['unique_opened_label_reads']==16 and len(metrics['cases'])==32,'Complete actual quality scoring')
    require(all(r['protocol_sha256']==Q.digest(p) and r['attempt_nonce']==token['nonce'] for r in (decision,metrics)),'Exact score identity')
    complete=dict(schema='c010_split_quality_completion_v1',status='U_W32_ZERO_UPDATE_QUALITY_COMPLETE',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],
        fields=51200,updates=0,AD=0,resources_closed=True,decision=decision['decision'],default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','capture_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json','lifecycle_v1.json')])
    total,logs=output_sizes(root);reserve=len(__import__('json').dumps(complete,indent=2).encode())
    require(time.monotonic()<token['owner_deadline'] and total+reserve<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'Quality completion publication budget')
    bounded_json(root/'completion_v1.json',complete);print(complete)


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','bind-learning','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--learning-completion',type=Path);q.add_argument('--out',type=Path);q.add_argument('--scope',type=Path);q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    elif a.bind_learning:
        p=Q.load(a.protocol);Q.bind_learning(p,file_binding(a.learning_completion),a.out)
    else:
        p=Q.load(a.protocol)
        require(all(p[k] is True for k in Q.FLAGS),'Quality disabled before token/output/model/labels')
        if a.run:run(p,a.out,None if a.scope is None else file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
