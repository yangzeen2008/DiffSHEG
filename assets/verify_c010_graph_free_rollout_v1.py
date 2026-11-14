"""New regression for graph-free history; synthetic CPU tensors, no sampling."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_graph_free_rollout_v1 import arrays_from_rollout,verify_inference_rollout
from utils.c010_conditional_endpoint_pair import _verify_rollout as training_verifier
from utils.c010_arm_dual_executor import arm_coordinates

OUT=ROOT/'logs/c010_range_graph_free_CPU_20261026'


def fixture():
    arm=list(arm_coordinates());result=dict(origin='synthetic_fixture',build_graph=False)
    for track in ('reference','candidate'):
        windows=[];histories=[]
        for i in range(4):
            prefix=torch.zeros(1,34,192);mask=torch.zeros(1,34,192,dtype=torch.bool)
            if i:prefix[:,:20]=windows[-1][:,10:30];mask[:,:20]=True
            window=torch.arange(34*192,dtype=torch.float32).reshape(1,34,192)*1e-6+(i+1)*.01
            window=torch.where(mask,prefix,window)
            if track=='candidate':window[:,(0 if i==0 else 20):,arm]+=.001
            windows.append(window);histories.append(dict(gt=prefix,outpainting_mask=mask))
        result[track+'_windows']=windows;result[track+'_prefix_history']=histories
        result[track+'_committed']=torch.cat([q[:,(0 if i==0 else 20):30] for i,q in enumerate(windows)],1)
    noise=[SimpleNamespace(initial=torch.zeros(1,34,192),prefix=torch.ones(1,34,192)*.001) for _ in range(4)]
    return result,noise


def main():
    OUT.mkdir(exist_ok=False);checks=[];require(not torch.cuda.is_initialized(),'CPU-only graph-free regression')
    result,noise=fixture();arrays=arrays_from_rollout(result,noise)
    protection=verify_inference_rollout(result,arrays)
    require(protection['protected_values_equal'] and len(arrays)==34,'Valid graph-free histories and full observations')
    checks.append('valid_graph_free_own_history_is_accepted')
    arm=torch.tensor(arm_coordinates());protected=torch.tensor([i for i in range(192) if i not in set(arm_coordinates())])
    try:training_verifier(result,arm,protected)
    except ValueError as exc:require('Candidate history graph was detached' in str(exc),'Exact old training-mode mismatch reproduced');checks.append('old_training_validator_rejects_same_valid_inference_fixture')
    else:raise ValueError('Old training mismatch not reproduced')
    def rejected(name,value,raw=None):
        observed=arrays_from_rollout(value,noise) if raw is None else raw
        try:verify_inference_rollout(value,observed)
        except ValueError:checks.append(name)
        else:raise ValueError('Invalid inference observation accepted: '+name)
    bad=copy.deepcopy(result);bad['build_graph']=True;rejected('training_graph_mode_rejected',bad)
    bad=copy.deepcopy(result);bad['candidate_committed'].requires_grad_(True);rejected('live_committed_graph_not_hidden_by_archive_detach',bad)
    bad=copy.deepcopy(result);bad['candidate_prefix_history'][1]['gt'].requires_grad_(True);rejected('live_history_graph_not_hidden_by_archive_detach',bad)
    bad=copy.deepcopy(result);bad['candidate_prefix_history'][1]['gt'][0,0,int(arm[0])]+=1;rejected('wrong_own_branch_history_rejected',bad)
    bad=copy.deepcopy(result);bad['candidate_prefix_history'][1]['gt'][0,20,int(arm[0])]+=1;rejected('unknown_future_prefix_data_rejected',bad)
    bad=copy.deepcopy(result);bad['candidate_windows'][0][0,0,int(protected[0])]+=1
    bad['candidate_committed']=torch.cat([q[:,(0 if i==0 else 20):30] for i,q in enumerate(bad['candidate_windows'])],1)
    rejected('protected_coordinate_regression_rejected',bad)
    bad=copy.deepcopy(result);bad['candidate_committed'][0,-1,int(arm[0])]+=1;rejected('wrong_unique_commit_stitch_rejected',bad)
    raw={k:a.copy() for k,a in arrays.items()};raw['candidate_committed'][0,0,int(arm[0])]+=1
    rejected('raw_archive_must_equal_live_observations',result,raw)
    def clone_ast(path):
        return ast.dump(next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='clone_point_adapter'),include_attributes=False)
    require(clone_ast(ROOT/'utils/c010_range_finite_capture_v1.py')==clone_ast(ROOT/'utils/c010_range_finite_capture_v2.py'),'Original CPU12-tested clone implementation unchanged')
    checks.append('exact_prior_clone_logic_reused_without_old_suite_rerun')
    require(len(checks)==11 and not torch.cuda.is_initialized(),'Exactly11 new graph-free CPU checks')
    paths=[Path(__file__),ROOT/'utils/c010_graph_free_rollout_v1.py',ROOT/'utils/c010_range_finite_capture_v2.py',ROOT/'assets/run_c010_range_finite_inference_v2.py',
        ROOT/'utils/c010_range_finite_capture_v1.py',ROOT/'utils/c010_conditional_endpoint_pair.py',ROOT/'utils/c010_arm_zero_update_pipeline.py',
        ROOT/'logs/c010_range_finite_runtime_CPU_v2_20261026/CPU_result_v1.json']
    for path in paths:
        if path.suffix=='.py':compile(path.read_text(encoding='utf-8'),str(path),'exec')
    bounded_json(OUT/'CPU_result_v1.json',dict(status='GRAPH_FREE_INFERENCE_HISTORY_CPU11_PASS_NOT_REAL_FINITE_RUN',check_count=11,checks=checks,
        old_training_verifier_mismatch_reproduced=True,old_training_verifier_unchanged=True,old_CPU12_and_numeric7_reused_not_rerun=True,
        synthetic_arrays=34,new_model_fields=0,AD=0,optimizer_instances=0,committed_updates=0,label_payload_reads=0,cached_train_target_archive_reads=0,CUDA_initialized=False,
        raw_before_semantic_validation_implemented=True,real_repaired_capture_not_executed=True,source_bindings=[file_binding(x) for x in paths]))
    print(dict(status='NEW_GRAPH_FREE_CPU11_PASS',model_fields=0,label_reads=0))


if __name__=='__main__':main()
