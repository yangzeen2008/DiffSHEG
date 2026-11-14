"""One fixed E64 same-hidden shadow-head observation; no training or labels."""
import argparse
import ast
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
from utils import c010_ce64_e59_resume_v1 as R

DESIGN=ROOT/'logs/c010_CE64_matched_monitor_alignment_CPU_r2_20261027/next_observation_design_v1.json'
RUN=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT=ROOT/'logs/c010_E64_shadow_trace_CPU_20261027';DEFAULT=OUT/'disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
LIMITS=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_scoring_seconds=120,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=8<<20)
read=R.read;digest=R.digest


def build(path=DEFAULT):
    original=R.load(RUN/'enabled_protocol_v1.json');R.sources(original);d=read(DESIGN)
    accepted=read(RUN/'saved_metrics_quality_recovery_v1/acceptance_v1.json')
    require(accepted['summary_binding']==file_binding(RUN/'saved_metrics_quality_recovery_v1/summary_v1.json')
        and accepted['all_rows_preserved'],'Actual64 saved-metric acceptance')
    w=read(RUN/'actual_run/generation_result_v1.json');case=w['branches']['E']['quality_cases'][0]
    require(w['failure'] is None and w['absolute_steps']==dict(C=64,E=64)
        and w['branches']['E']['snapshots'][-1]==d['E64_snapshot']
        and case==d['original_E64_case'] and case['identity']==d['fixed_identity'],
        'Original first case and actual64 endpoint, not a new quality selection')
    identities=read(RUN/'closed_quality_recovery_handoff_v1.json')['identities']
    require(all(not Identity(**v).alive() for v in identities.values()),'Previous compute processes ended')
    files=[DESIGN,RUN/'enabled_protocol_v1.json',RUN/'actual_run/generation_result_v1.json',
        RUN/'saved_metrics_quality_recovery_v1/acceptance_v1.json',RUN/'closed_quality_recovery_handoff_v1.json',
        Path(__file__),ROOT/'utils/c010_E64_shadow_observer_v1.py',ROOT/'utils/c010_E32_stage_observer_v1.py',
        ROOT/'assets/run_c010_E32_stage_trace_v1.py',ROOT/'assets/run_c010_E32_quality_v2.py',
        ROOT/'assets/verify_c010_E64_shadow_observer_v1.py',OUT/'CPU_shadow_observer_v1.json']
    bindings=original['input_bindings']+[file_binding(p) for p in files]
    bindings += [d['E32_snapshot']['binding'],d['E64_snapshot']['binding']]
    for row in (case,d['original_E32_case']):
        bindings += [row['arrays_binding'],row['component_manifest_binding']]
    return dict(schema='c010_E64_same_hidden_shadow_protocol_v1',protocol_file=str(Path(path).resolve()),
        execution_enabled=False,execution_ready=False,training_authorized=False,AD=0,updates=0,
        optimizer_instances=0,label_payload_reads=0,field_cap=1600,shadow_head_call_cap=800,
        limits=LIMITS,parent=original['parent'],source_bindings=original['parent_loader_source_bindings'],
        data=original['data'],arm_coordinates=original['arm_coordinates'],optimizer_metadata=original['optimizer'],
        endpoint64=d['E64_snapshot'],endpoint32=d['E32_snapshot'],case=case,case32=d['original_E32_case'],
        input_bindings=list({b['path']:b for b in bindings}.values()),automatic_retry=False,automatic_extension=False,
        quality_evaluated=False,independent_confirmation=False,queued_actions=[])


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),
        'Only explicit zero-update execution flags can differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact fixed same-hidden plan')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Observation input/source changed')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Shadow observation disabled before scope/output/model')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'New bounded observation scope')
    a=read(scope['path'])
    require(a['schema']=='c010_E64_same_hidden_shadow_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_fixed_E64_same_hidden_E32_shadow_observation' and a['user_instruction']
        and a['protocol_sha256']==digest(p) and a['limits']==LIMITS and a['fields']==1600
        and a['shadow_head_calls']==800 and a['AD']==a['updates']==0
        and a['allow_retry'] is a['allow_extension'] is False,'One named zero-update observation only')


def journal_accounting(path):
    return dict(status='NO_FORWARD_COMPLETION_INFERRED_FROM_MISSING_WORKER_RETURN',automatic_retry=False)


# Reuse the accepted native ownership/lifecycle function exactly; no old globals
# are patched, and no lifecycle suite is repeated.
C=SimpleNamespace(digest=digest,read=read,journal_accounting=journal_accounting)
_owner_path=ROOT/'assets/run_c010_E32_quality_v2.py'
_owned=next(n for n in ast.parse(_owner_path.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='owned')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_owned],type_ignores=[])),str(_owner_path),'exec'),globals())


def worker(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes']
        and psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Host and disk floors')
    import numpy as np
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'GPU floor')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import load_original_parents,BoundInputs,checked_bytes
    from utils.c010_arm_dual_executor import make_noise_schedule,ArmVelocityResidual
    from utils.c010_arm_zero_update_pipeline import capture_zero_update_case,_tree_hash
    from utils.c010_E64_shadow_observer_v1 import Observer
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    e=observer=shadow=None;failure=None;equal=0;trace=None;labels=0;unchanged=False
    try:
        e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['source_bindings']),check_budget=check)
        for step,key in [(64,'endpoint64'),(32,'endpoint32')]:
            snap=p[key];raw=checked_bytes(snap['binding'],cap=2<<20,check_budget=check)
            import io
            bundle=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            R.validate_bundle(bundle,snap,p['optimizer_metadata'],step=step)
            if step==64:e.residual.load_state_dict(bundle['head'],strict=True)
            else:
                shadow=ArmVelocityResidual(512)
                shadow.load_state_dict(bundle['head'],strict=True)
                shadow.to(device=e.device,dtype=torch.float32).eval().requires_grad_(False)
            del bundle,raw
        inputs=BoundInputs(p,check_budget=check,read_receipt=lambda row:None)
        identity=p['case']['identity'];row=p['data']['development'][0]
        features,observed=inputs.conditions(dict(row,noise_seed=identity['seed']),device=e.device)
        require(observed==identity,'Original first fixed case')
        observer=Observer(e,shadow,check);observer.attach()
        raw=capture_zero_update_case(e,features,make_noise_schedule(1,identity['seed'],device=e.device),
            identity=identity,origin='prospective_capture',output_dir=root/'capture',
            deadline_monotonic=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists())
        observer.remove()
        require(observer.count==[800,800] and observer.shadow_calls==observer.same_hidden_checks==800,
            'No extra parent field; exactly one shadow per candidate head')
        trace=observer.export(root/'trace_arrays_v1.npz',torch.linspace(1.,0.,51,device=e.device,dtype=torch.float32).cpu().numpy())
        with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as old,np.load(root/'capture/capture_arrays_v1.npz',allow_pickle=False) as new:
            require(set(old.files)==set(new.files) and len(old.files)==34,'All original capture arrays')
            for name in old.files:
                a,b=old[name],new[name]
                require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'Shadow changed original E64 capture: '+name)
                equal+=1
        original=read(p['case']['component_manifest_binding']['path'])
        require(all(raw[k]==original[k] for k in ('conditions_sha256','noise_sha256','residual_sha256')),'Exact E64 replay provenance')
        labels=inputs.payload_reads;require(labels==0,'No observation labels')
        unchanged=(_tree_hash(e.residual.state_dict())==p['endpoint64']['head_sha256']
            and _tree_hash(shadow.state_dict())==p['endpoint32']['head_sha256']
            and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive'])
        require(unchanged and all(q.grad is None for m in (e.reference,e.candidate,e.residual,shadow) for q in m.parameters()),
            'Both frozen parents and both heads unchanged, no gradients')
        check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if observer is not None:observer.remove()
        bounded_json(root/'generation_result_v1.json',dict(status='ACTUAL_E64_SAME_HIDDEN_SHADOW_COMPLETE_NOT_QUALITY' if failure is None else 'SHADOW_OBSERVATION_STOP',
            failure=failure,protocol_sha256=digest(p),attempt_nonce=token['nonce'],fields=0 if observer is None else sum(observer.count),
            shadow_head32_calls=0 if observer is None else observer.shadow_calls,same_hidden_checks=0 if observer is None else observer.same_hidden_checks,
            arrays_equal_to_original=equal,trace_binding=trace,AD=0,updates=0,optimizer_instances=0,label_payload_reads=labels,
            states_unchanged=unchanged,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved()))


# Reuse the accepted stage guard. The sole AST change selects the new analysis
# module; worker, bindings, limits and ownership resolve to this new entrypoint.
_stage_tree=ast.parse((ROOT/'assets/run_c010_E32_stage_trace_v1.py').read_text('utf8'))
_stage=next(n for n in _stage_tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage')
_changed=0
for _node in ast.walk(_stage):
    if isinstance(_node,ast.ImportFrom) and _node.module=='utils.c010_E32_stage_observer_v1':
        _node.module='utils.c010_E64_shadow_observer_v1';_changed+=1
require(_changed==1,'Only CPU analysis import changes in native stage guard')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_stage],type_ignores=[])),'<native_guard_new_shadow_analysis>','exec'),globals())


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker','scorer','watchdog'):mode.add_argument('--'+name,action='store_true')
    for name in ('protocol','out','scope','token'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:
        from assets.verify_c010_E64_shadow_observer_v1 import prepare
        prepare();return
    p=load(a.protocol or DEFAULT)
    require(all(p[k] is True for k in FLAGS),'Default observation disabled before scope/output/model')
    if a.run:
        scope=file_binding(a.scope);admit(p,scope);sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'),dict(scope=scope,protocol_sha256=digest(p),automatic_retry=False))
        token=owned(p,a.out,scope);root=Path(token['output_dir']);sources(p)
        g=read(root/'generation_result_v1.json');r=read(root/'CPU_analysis_receipt_v1.json')
        require(g['failure'] is None and g['fields']==1600 and g['shadow_head32_calls']==g['same_hidden_checks']==800
            and g['arrays_equal_to_original']==34 and g['states_unchanged']
            and r['protocol_sha256']==g['protocol_sha256']==digest(p) and r['attempt_nonce']==g['attempt_nonce']==token['nonce'],
            'Complete original64 replay and identical-hidden observation chain')
        total,logs=output_sizes(root)
        require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<LIMITS['output_bytes'] and logs<LIMITS['log_bytes'],'Original total cap through publication')
        bounded_json(root/'completion_v1.json',dict(status='ONE_FIXED_E64_SAME_HIDDEN_SHADOW_AND_CPU_ANALYSIS_COMPLETE',
            fields=1600,shadow_head_calls=800,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,resources_closed=True,
            protocol_sha256=digest(p),attempt_nonce=token['nonce'],quality_evaluated=False,automatic_extension=False,queued_actions=[],
            bindings=[file_binding(root/n) for n in ('generation_result_v1.json','CPU_analysis_receipt_v1.json','stage_analysis_v1.json','lifecycle_v1.json')]))
        print('ONE_FIXED_E64_SAME_HIDDEN_OBSERVATION_COMPLETE')
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=read(a.token);admit(p,t['launch_scope']);require(t['protocol_sha256']==digest(p),'Own observation watchdog')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
