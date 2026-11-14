"""One explicitly scoped 2400-field inference, no training; disabled default."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard

RUN=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
OUT=ROOT/'logs/c010_E32_history_base_quality_20261026'
DEFAULT=OUT/'disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
LIMITS=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_scoring_seconds=120,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=128<<20,log_bytes=8<<20)


def read(path):
    path=Path(path);require(path.stat().st_size<8<<20,'Bounded metadata')
    return json.loads(path.read_text('utf8'))


def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def build(path):
    q=read(RUN/'enabled_quality_protocol_v2.json');case=read(RUN/'quality_actual/capture_index_v1.json')['cases'][0]
    require(case['identity']==q['cases'][0]['identity'],'Original fixed first case')
    require(read(RUN/'quality_actual/completion_v1.json')['resources_closed'],'Original quality complete')
    from utils.c010_arm_screen_metrics import FROZEN_MATH
    paths=[Path(__file__),ROOT/'utils/c010_reference_history_base_v1.py',ROOT/'utils/c010_reference_history_base_quality_v1.py',
        ROOT/'utils/c010_arm_zero_update_pipeline.py',ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_es_control_evaluation.py',
        ROOT/'logs/c010_E32_history_base_feasibility_CPU_20261026/feasibility_v1.json',
        ROOT/'paper-workbench/records/2026-10-26-c010-E32-reference-history-base-feasibility.md',
        ROOT/'assets/run_c010_E32_quality_v2.py',RUN/'enabled_quality_protocol_v2.json',RUN/'quality_actual/capture_index_v1.json',
        RUN/'quality_actual/completion_v1.json',RUN/'quality_actual/paired_metrics_v1.json']+[ROOT/x for x in FROZEN_MATH]
    bindings=[file_binding(x) for x in paths]+q['local_bindings']+q['source_bindings']
    bindings += [case['arrays_binding'],case['component_manifest_binding'],q['endpoint']['snapshot']['binding'],q['endpoint']['completion_binding']]
    bindings=list({b['path']:b for b in bindings}.values())
    return dict(schema='c010_E32_reference_history_base_quality_protocol_v1',protocol_file=str(Path(path).resolve()),
        execution_enabled=False,execution_ready=False,training_authorized=False,AD=0,updates=0,field_cap=2400,expected_label_reads=1,
        limits=LIMITS,parent=q['parent'],source_bindings=q['parent_loader_source_bindings'],data=q['data'],arm_coordinates=q['arm_coordinates'],
        endpoint=q['endpoint'],case=case,old_metrics_binding=file_binding(RUN/'quality_actual/paired_metrics_v1.json'),input_bindings=bindings,
        automatic_retry=False,automatic_extension=False,queued_actions=[],independent_confirmation=False,
        gate='Unchanged _core five-percent and _costs exact 289 costs against E9 and E32. Single-case only.')


def load(path):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit run flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed flags');return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact frozen plan')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Bound source changed: '+b['path'])


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Default disabled before model/output')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'One bound scope')
    a=read(scope['path'])
    require(a['schema']=='c010_E32_reference_history_base_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_fixed_2400_field_quality_test' and a['user_instruction'] and a['protocol_sha256']==digest(p)
        and a['limits']==LIMITS and a['fields']==2400 and a['AD']==a['updates']==0 and a['labels']==1
        and a['allow_retry'] is a['allow_extension'] is False,'Exact once-only scope')


def journal_accounting(path):return dict(status='MISSING_RUNTIME_JOURNAL_NO_PRECISE_PARTIAL_COUNTS',automatic_retry=False)


C=SimpleNamespace(digest=digest,read=read,journal_accounting=journal_accounting)
_owner_path=ROOT/'assets/run_c010_E32_quality_v2.py'
_node=next(x for x in ast.parse(_owner_path.read_text('utf8')).body if isinstance(x,ast.FunctionDef) and x.name=='owned')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_node],type_ignores=[])),str(_owner_path),'exec'),globals())


def worker(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes'] and psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Host/disk floors')
    import numpy as np
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'GPU floor')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import load_original_parents,BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_reference_history_base_v1 import ReferenceHistoryBaseExecutor
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    e=adapter=None;failure=None;binding=None;ref_equal=noise_equal=0;first=False;unchanged=False;label_reads=0
    attempts=dict(reference=0,candidate_own=0,auxiliary=0);handles=[]
    try:
        e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['source_bindings']),check_budget=check)
        snapshot=p['endpoint']['snapshot'];bundle=torch.load(snapshot['binding']['path'],map_location='cpu',weights_only=True)
        require(bundle['step']==32 and _tree_hash(bundle['head'])==snapshot['head_sha256'],'Exact frozen E32 head')
        e.residual.load_state_dict(bundle['head'],strict=True);del bundle
        reader=BoundInputs(p,check_budget=check,read_receipt=lambda x:None)
        identity=p['case']['identity'];features,observed=reader.conditions(dict(p['data']['development'][0],noise_seed=identity['seed']),device=e.device)
        require(identity==observed,'Only frozen one-case conditions')
        noises=make_noise_schedule(1,identity['seed'],device=e.device)
        before_features=_tree_hash(features);before_noise=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])
        query=copy.deepcopy(e.reference);adapter=ReferenceHistoryBaseExecutor(e,query)
        for name,model in [('reference',e.reference),('candidate_own',e.candidate),('auxiliary',query)]:
            def count(module,args,name=name):
                check();require(sum(attempts.values())<2400,'Global 2400 attempted root field cap');attempts[name]+=1
            handles.append(model.register_forward_pre_hook(count))
        result=adapter.run(features,noises,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists(),build_graph=False)
        for handle in handles:handle.remove()
        handles.clear();require(attempts==dict(reference=800,candidate_own=800,auxiliary=800),'Exact independent root attempt count')
        require(_tree_hash(features)==before_features and _tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])==before_noise,'Features/noises unchanged')
        arrays={k:result[k].detach().cpu().numpy().copy() for k in ('reference_committed','candidate_committed')}
        for w in range(4):
            for track in ('reference','candidate'):
                arrays[f'{track}_window_{w}']=result[track+'_windows'][w].detach().cpu().numpy().copy()
                for kind,key in [('prefix','gt'),('mask','outpainting_mask')]:arrays[f'{track}_{kind}_{w}']=result[track+'_prefix_history'][w][key].detach().cpu().numpy().copy()
            arrays[f'noise_initial_{w}']=noises[w].initial.detach().cpu().numpy().copy();arrays[f'noise_prefix_{w}']=noises[w].prefix.detach().cpu().numpy().copy()
        protection=_verify_arrays(arrays,np)
        require(result['counts']['stage_protected_values']==4569600 and result['counts']['history_protected_values']==protection['history_values_recomputed']
                and result['counts']['committed_protected_values']==protection['committed_values_recomputed'],'Original live and archived protection gates')
        def byte_equal(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
        with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as old:
            require(set(old.files)==set(arrays) and len(arrays)==34,'Exact 34-array layout')
            for name,value in arrays.items():
                if name.startswith('reference_'):require(byte_equal(value,old[name]),'Reference byte equality: '+name);ref_equal+=1
                if name.startswith('noise_'):require(byte_equal(value,old[name]),'Noise byte equality: '+name);noise_equal+=1
                if name.startswith('candidate_mask_'):require(byte_equal(value,old[name]),'Same original whole-frame candidate mask')
            first=byte_equal(arrays['candidate_window_0'],old['candidate_window_0']) and byte_equal(arrays['candidate_committed'][:,:30],old['candidate_committed'][:,:30])
            require(first and ref_equal==13 and noise_equal==8,'First-window and reference invariance')
        old_manifest=read(p['case']['component_manifest_binding']['path'])
        require(before_features==old_manifest['conditions_sha256'] and before_noise==old_manifest['noise_sha256'],'Original conditions/noise provenance')
        label_reads=reader.payload_reads;require(label_reads==0,'Worker has no label reads')
        unchanged=_tree_hash(e.residual.state_dict())==snapshot['head_sha256'] and all(model_hash(m)==p['parent']['expected_model_state_sha256_from_archive'] for m in (e.reference,e.candidate,query))
        require(unchanged and all(x.grad is None for m in (e.reference,e.candidate,query,e.residual) for x in m.parameters()),'No weight/state/gradient changes')
        with (root/'capture_arrays_v1.npz').open('xb') as f:np.savez(f,**arrays)
        binding=file_binding(root/'capture_arrays_v1.npz')
        bounded_json(root/'capture_manifest_v1.json',dict(schema='c010_reference_history_base_capture_v1',identity=identity,
            original_capture_type_not_impersonated=True,array_layout='original34',binding=binding,protection=protection,
            original_executor_counts=result['counts'],new_field_accounting=result['history_base_intervention'],
            conditions_sha256=before_features,noise_sha256=before_noise,head_sha256=snapshot['head_sha256']))
        check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for handle in handles:handle.remove()
        if adapter is not None:adapter._remove()
        bounded_json(root/'generation_result_v1.json',dict(schema='c010_reference_history_base_generation_v1',status='NEW_FIELD_CAPTURE_COMPLETE_NOT_QUALITY' if failure is None else 'NEW_FIELD_CAPTURE_STOP',
            failure=failure,protocol_sha256=digest(p),attempt_nonce=token['nonce'],fields=sum(attempts.values()),root_attempts=attempts,
            adapter_returned_counts=None if adapter is None else adapter.counts,capture_binding=binding,
            reference_capture_arrays_byte_equal=ref_equal,noise_arrays_byte_equal=noise_equal,first_window_byte_equal=first,
            states_unchanged=unchanged,AD=0,updates=0,label_payload_reads=label_reads,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved()))


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);sources(p)
    require(token['protocol_sha256']==digest(p) and token['limits']==LIMITS,'Own stage token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=FastLiveResourceGuard(token,job);last=[-math.inf];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Shared deadline/STOP')
        if kind=='scorer':require(now-start<LIMITS['CPU_scoring_seconds'],'CPU scorer deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=LIMITS['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=LIMITS['GPU_reserved_bytes'],'GPU caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']='-1'
            receipt=read(root/'worker_owner_receipt_v1.json');require(receipt['return_code']==0 and not receipt['kernel_job_remaining'] and not Identity(**receipt['child']).alive(),'Worker fully exited before any scoring')
            from utils.c010_reference_history_base_quality_v1 import score
            result=score(p,root,check);check();sources(p)
            bounded_json(root/'CPU_analysis_receipt_v1.json',dict(status=result['status'],protocol_sha256=digest(p),attempt_nonce=token['nonce'],label_reads=1,
                decision=result['decision'],AD=0,updates=0,bindings=[file_binding(root/'metrics_v1.json'),file_binding(root/'quality_result_v1.json')]))
    finally:job.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):mode.add_argument('--'+name,action='store_true')
    for name in ('protocol','out','scope','token'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:
        require(not OUT.exists(),'Exclusive new once-only experiment');OUT.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));sources(load(DEFAULT));print('FIXED_2400_FIELD_PLAN_PREPARED_DISABLED');return
    p=load(a.protocol or DEFAULT);require(all(p[k] is True for k in FLAGS),'Disabled before scope/output/model')
    if a.run:
        scope=file_binding(a.scope);admit(p,scope);sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'),dict(scope=scope,protocol_sha256=digest(p),automatic_retry=False))
        token=owned(p,a.out,scope);root=Path(token['output_dir']);sources(p)
        g=read(root/'generation_result_v1.json');r=read(root/'CPU_analysis_receipt_v1.json')
        require(g['failure'] is None and g['fields']==2400 and g['states_unchanged'] and g['first_window_byte_equal'] and g['reference_capture_arrays_byte_equal']==13
            and g['label_payload_reads']==0 and r['label_reads']==1 and r['protocol_sha256']==g['protocol_sha256']==digest(p)
            and r['attempt_nonce']==g['attempt_nonce']==token['nonce'],'Complete single new-field trial')
        total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<LIMITS['output_bytes'] and logs<LIMITS['log_bytes'],'Completion within original bound')
        bounded_json(root/'completion_v1.json',dict(status='SINGLE_REFERENCE_HISTORY_BASE_QUALITY_COMPLETE',resources_closed=True,fields=2400,AD=0,updates=0,
            label_reads=1,decision=r['decision'],independent_confirmation=False,default_promotion=False,queued_actions=[],
            bindings=[file_binding(root/n) for n in ('generation_result_v1.json','capture_manifest_v1.json','CPU_analysis_receipt_v1.json','quality_result_v1.json','metrics_v1.json','lifecycle_v1.json')]))
        print('SINGLE_REFERENCE_HISTORY_BASE_QUALITY_COMPLETE '+r['decision'])
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=read(a.token);admit(p,t['launch_scope']);require(t['protocol_sha256']==digest(p),'Own watchdog')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
