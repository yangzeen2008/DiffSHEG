"""Bounded CPU compatibility fixtures, never real64 quality or Adam evidence.

Only the quality part of score() is exercised with saved C32/E32 captures.
Worker completion, endpoint64 wrappers and Adam audits are explicitly synthetic
in-memory substitutes. None of those substituted receipts is published.
"""
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_runtime_v2 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_CE64_scoring_compatibility_r3_20261026'


class LabelBoundaryReached(RuntimeError):pass


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    require(not OUT.exists(),'Exclusive scoring compatibility fixture')
    p=R.load();R.sources(p);require(not any(p[k] for k in R.FLAGS),'Training remains disabled')
    import numpy as np
    import psutil
    import torch
    from utils import c010_ce64_score_v1 as V1,c010_ce64_score_v2 as V2
    from utils import c010_es_bound_inputs as inputs
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_arm_dual_executor import arm_coordinates
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    peak=[0];label_reads=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<120 and peak[0]<2<<30,'CPU fixture120s/2GiB bound')
    originals={f:p['C32_cases' if f=='C' else 'E32_cases'] for f in ('C','E')}
    old_metrics={f:R.read(p['old_metrics'][f]['path'])['cases'] for f in ('C','E')}
    old_ES_path=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026/result_v1.json'
    old_ES=R.read(old_ES_path)
    bindings=[file_binding(Path(__file__)),file_binding(R.DEFAULT),file_binding(old_ES_path)]
    bindings += [p['old_metrics'][f] for f in ('C','E')]
    bindings += [m[k] for rows in originals.values() for m in rows for k in ('arrays_binding','component_manifest_binding')]
    bindings += [b for row in p['data']['development'] for b in row['label_bindings_copied_from_manifest']]
    for b in bindings:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Original fixture source bindings')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'fixture_plan_v2.json',dict(status='CPU_QUALITY_COMPATIBILITY_ONLY',inputs=bindings,
        substituted=['worker_completion_and_liveness','endpoint64_wrapper_lineage','all_Adam_audits'],
        actual_input_endpoints=dict(C=32,E=32),new_models=0,AD=0,optimizer_steps=0,CPU_seconds=120,RSS_bytes=2<<30,
        quality_of_64='NOT_EVALUATED',execution_enabled=False,queued_actions=[]))
    def worker_fixture():
        branches={}
        for f in ('C','E'):
            cases=[dict(m,family=f,endpoint_update=64) for m in originals[f]]
            branches[f]=dict(quality_cases=cases,ES_training_label_reads=8 if f=='C' else 36,
                snapshots=[dict(head_sha256=p['start_snapshots'][f]['head_sha256'])])
        return dict(failure=None,fields=243520,AD_completed=64,updates=64,pending_AD=None,pending_update=None,
            absolute_steps=dict(C=64,E=64),development_label_reads=0,protocol_sha256=R.digest(p),
            attempt_nonce='CPU_FIXTURE_NOT_A_REAL_ATTEMPT',branches=branches)
    class SyntheticDeadIdentity:
        def __init__(self,**unused):pass
        def alive(self):return False
    class NeverReadLabels:
        def __init__(self,*args,**kwargs):
            label_reads[0]+=1
            raise LabelBoundaryReached('Fixture reached label-reader construction')
    def forbidden(*args,**kwargs):raise AssertionError('No AD or optimizer steps in CPU compatibility')
    def run_fixture(module,worker,stop_before_labels):
        root=OUT/'IN_MEMORY_ONLY_NO_REAL_RUN';captured={}
        synthetic={str(root/'generation_result_v1.json'):worker,
            str(root/'worker_owner_receipt_v1.json'):dict(return_code=0,failure=None,kernel_job_remaining=[],child={})}
        def read(path):return synthetic[str(path)] if str(path) in synthetic else R.read(path)
        def bind(path):
            if str(path)==str(root/'generation_result_v1.json'):
                return dict(path=str(path),bytes=0,sha256=R.digest(worker))
            return file_binding(path)
        proxy=SimpleNamespace(ROOT=ROOT,read=read,digest=R.digest)
        def save(path,value):captured[Path(path).name]=value
        def bypass(*args):return dict(status='BYPASSED_ONLY_IN_CPU_FIXTURE_NOT_ADAM_EVIDENCE')
        with patch.object(module,'R',proxy),patch.object(module,'Identity',SyntheticDeadIdentity),\
            patch.object(module,'audit_family',bypass),patch.object(module,'bounded_json',save),patch.object(module,'file_binding',bind),\
            patch.object(torch.optim.Adam,'step',forbidden),patch.object(torch.autograd,'grad',forbidden),\
            patch.object(torch.autograd,'backward',forbidden):
            if stop_before_labels:
                with patch.object(inputs,'BoundInputs',NeverReadLabels):
                    module.score(p,dict(nonce=worker['attempt_nonce']),root,check)
            else:module.score(p,dict(nonce=worker['attempt_nonce']),root,check)
        return captured
    # Corrupt only local copies. Rebind container/manifest hashes to demonstrate
    # semantic protection independently of mere file consistency.
    mutated=[]
    for mode in ('protected_commit','own_history','nonfinite','noise','support_counter','condition_linkage'):
        worker=worker_fixture();case=worker['branches']['E']['quality_cases'][-1]
        arrays=_read_capture_arrays(case['arrays_binding']['path'],np)
        raw=R.read(case['component_manifest_binding']['path'])
        arm=arm_coordinates()[0];protected=next(i for i in range(192) if i not in arm_coordinates())
        if mode=='protected_commit':
            arrays['candidate_window_0'][0,0,protected]+=.125
            arrays['candidate_committed'][0,0,protected]=arrays['candidate_window_0'][0,0,protected]
        elif mode=='own_history':arrays['candidate_prefix_1'][0,0,arm]+=.125
        elif mode=='nonfinite':arrays['candidate_committed'][0,0,arm]=np.nan
        elif mode=='noise':arrays['noise_initial_0'].flat[0]+=.125
        elif mode=='support_counter':raw['executor_counts']['history_protected_values']-=1
        else:raw['conditions_sha256']='0'*64
        folder=OUT/mode;folder.mkdir()
        np.savez_compressed(folder/'capture_arrays_v1.npz',**arrays)
        case['arrays_binding']=file_binding(folder/'capture_arrays_v1.npz')
        raw['arrays_binding']={k:case['arrays_binding'][k] for k in ('bytes','sha256')}
        bounded_json(folder/'capture_manifest_v1.json',raw);case['component_manifest_binding']=file_binding(folder/'capture_manifest_v1.json')
        mutated.append((mode,worker))
    try:run_fixture(V1,mutated[0][1],True)
    except LabelBoundaryReached:v1_gap_reproduced=True
    else:raise AssertionError('Expected old scorer to reach label boundary on protected corruption')
    require(label_reads[0]==1,'One synthetic label boundary, zero actual label parses')
    rejected=[]
    for mode,worker in mutated:
        try:run_fixture(V2,worker,True)
        except ValueError as exc:rejected.append(dict(case=mode,reason=str(exc)))
        else:raise AssertionError('Raw corruption accepted: '+mode)
    require(label_reads[0]==1,'All six v2 rejections precede label-reader construction, including last capture')
    captured=run_fixture(V2,worker_fixture(),False)
    metrics=captured['metrics_v1.json']['recipes'];barrier=captured['all32_prelabel_barrier_v1.json']
    require(len(barrier['protection'])==32 and barrier['development_label_reads']==0,'All32 independent raw verifications precede labels')
    for family in ('C','E'):
        require(len(metrics[family])==16,'Every fixed input scored')
        for actual,old in zip(metrics[family],old_metrics[family]):
            require(actual['baseline']==old['baseline'] and actual['candidate']==old['candidate'],'Full original E9 and candidate metric parity')
            require(actual['protected_values_equal'],'Recomputed protection')
    result=captured['quality_result_v1.json']
    require(result['development_label_reads']==32 and all(v['gate']=='JOINT_QUALITY_STOP' for v in result['recipes'].values()),'Saved32 STOP preserved')
    for family in ('C','E'):
        own=result['recipes'][family]['versus_own32']
        require(not own['regressions'] and all(x['delta']==0 for x in own['all_cost_differences']),'Against identical own32 all costs exactly zero')
    old_map={(f,row['identity']['clip']):row['values'][f+'32']['FP64'] for row in old_ES['rows'] for f in ('C','E')}
    errors=[]
    for row in captured['strength_and_ES_v1.json']['development_pair_ES']:
        prior=old_map[row['family'],row['clip']]
        for key,value in row['values'].items():
            errors.append(abs(value-prior[key]));require(abs(value-prior[key])<=1e-12,'Original fixed pair ES parity')
    require(not torch.cuda.is_initialized() and not torch.is_grad_enabled()
        and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model/trainer/CUDA/AD')
    for b in bindings:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'All originals retained')
    R.sources(p);check()
    report=dict(status='CE64_V2_CPU_SAVED32_QUALITY_COMPATIBILITY_PASS_NOT_REAL64',v1_missing_raw_protection_reproduced=v1_gap_reproduced,
        rejected_before_label_reader=rejected,all32_raw_verified=True,exact_full_metric_records=64,
        actual_saved_development_label_parses=32,synthetic_label_reader_boundaries=1,ES_pair_records=16,maximum_ES_error=max(errors),
        saved32_quality_STOP_preserved=True,own32_cost_deltas_exact_zero=True,real_64_quality='NOT_EVALUATED',
        real_GPU_restore='NOT_EVALUATED',Adam_numeric_readback='NOT_EXERCISED_IN_THIS_FIXTURE',
        actual_E9_fields=0,actual_AD=0,actual_optimizer_steps=0,new_sampling=0,CUDA_initialized=False,
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak[0],execution_enabled=False,queued_actions=[],
        original_bindings_preserved=True,bindings=[file_binding(Path(__file__)),file_binding(R.DEFAULT),file_binding(OUT/'fixture_plan_v2.json')])
    bounded_json(OUT/'result_v2.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('bindings','rejected_before_label_reader')},ensure_ascii=False))


if __name__=='__main__':main()
