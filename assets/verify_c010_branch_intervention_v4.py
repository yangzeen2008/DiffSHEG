"""Only new32-case identities, restoration and shared-label/factorial routes.

No real labels, model parents, native children or GPU work. Old process and
geometry primitives are reused, not retested. Case-exit join uses explicit mocks.
"""
import copy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_branch_intervention_contract_v2 as C
from utils import c010_branch_intervention_score_v2 as S
from assets import run_c010_branch_intervention_v2 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding

OUT=ROOT/'logs/c010_branch_intervention_CPU_v2_20261026/attempt03'
def main():
    started=time.monotonic();OUT.mkdir(exist_ok=False);p=C.load();checks=[]
    def ok(name,fn):fn();checks.append(name)
    def reject(fn):
        try:fn()
        except (ValueError,FileNotFoundError):return
        raise AssertionError('Expected dedicated routing rejection')
    ok('fixed32_separate_identity_and_frozen_budget',lambda:require(len(p['cases'])==32 and p['field_cap']==51200 and p['limits']==C.read(C.PREP/'disabled_plan_v1.json')['limits'],'Fixed scope'))
    ok('disabled_run_before_resources_or_children',lambda:reject(lambda:R.run(p,OUT/'forbidden_run',{})))
    ok('disabled_stage_before_handshake',lambda:reject(lambda:R.child_stage(p,OUT/'absent_token','0'*64,'case')))
    require(not (OUT/'forbidden_run').exists(),'Disabled route leaves no owned root')
    import numpy as np
    import torch
    from utils.c010_branch_intervention_capture_v2 import load_into_adapter
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    calls=dict(optimizer=0,AD=0)
    def deny(k):
        def f(*a,**kw):calls[k]+=1;raise AssertionError('No optimizer/AD during restoration')
        return f
    with patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')):
        for v in C.VARIANTS:
            adapter=SimpleNamespace(V_DC=torch.zeros(24,65),V_AC=torch.zeros(24,64))
            descriptor=load_into_adapter(p,v,adapter,lambda:None)
            ok('exact_CPU_restore_'+v,lambda v=v,adapter=adapter:require(_tree_hash(dict(V_DC=adapter.V_DC,V_AC=adapter.V_AC))==p['variants'][v]['parameter_sha256'],'Exact restored component'))
            require(descriptor==C.component_identity(p,v),'Dedicated restored source identity')
    ok('restore_no_optimizer_AD_or_CUDA',lambda:require(not any(calls.values()) and not torch.cuda.is_initialized(),'No executed model/AD/optimizer'))
    def manifest(task):
        m=copy.deepcopy(p['historical_cases'][task['case_index']]['W']['manifest'])
        for key in C.FORBIDDEN_STEP_FIELDS|{'scheme'}:m.pop(key,None)
        m.update(schema='c010_branch_intervention_capture_v2',origin=C.ORIGIN,index=task['index'],case_index=task['case_index'],variant=task['variant'],identity=task['identity'],component_identity=C.component_identity(p,task['variant']))
        return m
    base=manifest(p['cases'][0]);ok('new_component_capture_identity',lambda:C.case_check(p,base))
    for key in ('endpoint_absolute_step','endpoint_update','absolute_step','endpoint_snapshot'):
        x=copy.deepcopy(base);x[key]=544;ok('reject_old_trained_alias_'+key,lambda x=x:reject(lambda:C.case_check(p,x)))
    x=copy.deepcopy(base);x['component_identity']=C.component_identity(p,C.VARIANTS[1]);ok('reject_other_component_manifest',lambda:reject(lambda:C.case_check(p,x)))
    x=copy.deepcopy(base);x['case_index']=1;ok('reject_other_fixed_support_index',lambda:reject(lambda:C.case_check(p,x)))
    # Synthetic metadata32 join, not32 actual GPU captures or native process tests.
    root=OUT/'metadata32';root.mkdir();rows=[]
    for task in p['cases']:
        folder=root/f'case_{task["index"]:02d}';folder.mkdir();raw=folder/'capture_arrays_v1.npz'
        with raw.open('xb') as f:np.savez(f,synthetic_not_real_capture=np.zeros(1))
        m=manifest(task);m['arrays_binding']=file_binding(raw);bounded_json(folder/'capture_manifest_v1.json',m)
        rows.append(dict(**m,manifest=m,manifest_binding=file_binding(folder/'capture_manifest_v1.json')))
    token=dict(nonce='a'*48,output_dir=str(root),launch_scope={});digest=C.digest(p)
    index=dict(schema='c010_branch_intervention_index_v1',origin=C.ORIGIN,protocol_sha256=digest,attempt_nonce=token['nonce'],cases=rows)
    gen=dict(schema='c010_branch_intervention_generation_v1',protocol_sha256=digest,attempt_nonce=token['nonce'],failure=None,completed_cases=32,fields=51200,updates=0,AD=0,label_payload_reads=0,all_states_unchanged=True,graph_captures=1088,warmup_block_forwards=3264,graph_replay_requests=870400)
    ok('metadata32_index_and_global_graph_counts',lambda:C.index_check(p,index,gen,root,token['nonce']))
    x=copy.deepcopy(gen);x['warmup_block_forwards']=1632;ok('reject_old16_graph_total',lambda:reject(lambda:C.index_check(p,index,x,root,token['nonce'])))
    x=copy.deepcopy(index);x['cases']=x['cases'][:-1];ok('reject_missing32_capture',lambda:reject(lambda:C.index_check(p,x,gen,root,token['nonce'])))
    bounded_json(root/'owner_token_v1.json',token);bounded_json(root/'capture_index_v1.json',index);bounded_json(root/'worker_result_v1.json',gen)
    proofs=[dict(index=i,case_nonce=f'{i+1:048x}',child=dict(pid=1000+i,created=i+1),bindings=[]) for i in range(32)]
    exits=dict(schema='c010_branch_intervention_exit_index_v1',protocol_sha256=digest,attempt_nonce=token['nonce'],cases=proofs);bounded_json(root/'case_exit_index_v1.json',exits)
    with patch.object(C,'check_case_exit',lambda p,t,i:(rows[i],proofs[i],{})):
        ok('metadata_all32_exits_before_shared_labels',lambda:C.label_barrier(p,token,root))
        bad=copy.deepcopy(exits);bad['cases'][31]['case_nonce']=bad['cases'][0]['case_nonce'];(root/'case_exit_index_v1.json').write_text(json.dumps(bad),encoding='utf-8')
        ok('reject_reused32_case_nonce',lambda:reject(lambda:C.label_barrier(p,token,root)))
    (root/'case_exit_index_v1.json').write_text(json.dumps(exits),encoding='utf-8')
    ok('unmocked_native_barrier_rejects_metadata_fixture',lambda:reject(lambda:C.label_barrier(p,token,root)))
    old={(x['clip'],x['seed']):x for x in C.read(p['saved_W32_metrics_binding']['path'])['cases'] if x['scheme']=='fresh_symmetric_whitened'}
    label_calls=[];metric_calls=[]
    def label(identity):label_calls.append(identity);return {'explicit_synthetic_label_not_GT':True}
    def measure(m,a,label):
        metric_calls.append(m['index']);r=old[(m['identity']['clip'],m['identity']['seed'])];return copy.deepcopy(dict(baseline=r['baseline'],candidate=r['candidate']))
    def strength(p,t,a,np):
        r=old[(t['identity']['clip'],t['identity']['seed'])];arms={}
        for side in ('left_arm','right_arm'):
            field='gesture_jerk/interior/'+side;A=r['baseline']['self_motion'][field]['prediction_energy'];B=r['candidate']['self_motion'][field]['prediction_energy']
            arms[side]=dict(E9_energy=A,W32_energy=B,component_energy=B,correction_energy=(math.sqrt(B)-math.sqrt(A))**2,incremental_energy=0.)
        return dict(identity=t['identity'],arms=arms)
    scorer=OUT/'synthetic_shared_score';scorer.mkdir()
    S.score_body(p,token,scorer,index,lambda:None,origin='synthetic_fixture',load_label=label,measure=measure,read_arrays=lambda path,np:None,strength_measure=strength,np=np)
    ok('one_synthetic_label_shared_by_two_components',lambda:require(len(label_calls)==len({(x['clip'],x['seed']) for x in label_calls})==16 and len(metric_calls)==32,'Exactly16 synthetic returns for32 metrics'))
    result=C.read(scorer/'quality_decision_v1.json');ok('synthetic_comparison_never_quality_admission',lambda:require(result['decision']=='SYNTHETIC_NO_ADMISSION' and all(x['decision']=='SYNTHETIC_NO_ADMISSION' for x in result['variants'].values()),'No fixture quality'))
    oldcore=C.read(p['saved_W544_decision_binding']['path'])['versus_W32']['core']
    maximum=0.
    for x,a in zip(result['core_interactions'],oldcore):maximum=max(maximum,abs(x['interaction']-math.fsum((a['candidate'],-a['baseline']))))
    ok('nonlinear_four_corner_known_fixture',lambda:require(maximum<1e-12 and S.factorial(1.,2.,3.,5.)['interaction']==1.,'Known interaction, no forced additivity'))
    # The fixture is explicitly scored twice with shared placeholder labels only.
    failed=OUT/'synthetic_second_label_failure';failed.mkdir();counter=[0]
    def fail_label(identity):
        counter[0]+=1
        if counter[0]==2:raise ValueError('Explicit synthetic second-label failure')
        return {'synthetic':True}
    reject(lambda:S.score_body(p,token,failed,index,lambda:None,origin='synthetic_fixture',load_label=fail_label,measure=measure,read_arrays=lambda path,np:None,strength_measure=strength,np=np))
    status=C.read(failed/'scorer_status_v1.json')
    ok('shared_label_failure_unknown_payload_not_zero',lambda:require(status['development_label_read_attempts']==2 and status['completed_label_payload_reads']==1 and status['development_label_payload_reads'] is None and status['completed_metric_cases']==2,'Honest failed paired scoring accounting'))
    bounded_json(scorer/'lifecycle_v1.json',dict(origin='synthetic_fixture'))
    with patch.object(C,'admit',lambda *a:None),patch.object(C,'sources',lambda *a:None):
        ok('actual_finalizer_rejects_synthetic_score_before_native_barrier',lambda:reject(lambda:S.finalize(p,token,scorer)))
    # Concrete regression for the reserve typo, without running the owner.
    import ast
    module=ast.parse((ROOT/'assets/run_c010_branch_intervention_v2.py').read_text(encoding='utf-8'))
    shifts=[n for n in ast.walk(module) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.LShift) and isinstance(n.left,ast.Constant) and n.left.value==1 and isinstance(n.right,ast.Constant)]
    ok('publication_reserve_is64KiB_not4GiB',lambda:require(any(n.right.value==16 for n in shifts) and not any(n.right.value==32 for n in shifts),'Correct finite publication budget'))
    ok('actual_complete_accounting_is51200',lambda:require(R.failed_field_accounting(OUT,32)['attempted_fields_exact']==51200,'Exact32-case whole field count'))
    require(not any(n.split('.')[0] in ('models','trainers') for n in sys.modules) and not torch.cuda.is_initialized(),'No model/trainer or GPU execution')
    C.sources(p);require(time.monotonic()-started<90,'Small new-route verification budget')
    bounded_json(OUT/'CPU_check_v2.json',dict(status='NEW_COMPONENT_INTERVENTION_ROUTES_CPU_PASS_NOT_GPU_OR_QUALITY',check_count=len(checks),checks=checks,
        actual_model_calls=0,AD=0,optimizer_instances=0,updates=0,label_payload_reads=0,synthetic_label_success_returns=17,synthetic_metric_records=34,
        case_exit_join_was_metadata_mock=True,native_process_primitive_retested=False,physical_metric_producer_retested=False,
        known_factorial_maximum_error=maximum,CPU_seconds=time.monotonic()-started,
        bindings=[file_binding(C.DEFAULT),file_binding(__file__),file_binding(ROOT/'logs/c010_branch_intervention_runtime_20261026/static_publication_reserve_finding_v1.json')],queued_actions=[]))
    print(dict(status='NEW_COMPONENT_INTERVENTION_ROUTES_CPU_PASS_NOT_GPU_OR_QUALITY',checks=len(checks),seconds=time.monotonic()-started))

if __name__=='__main__':main()
