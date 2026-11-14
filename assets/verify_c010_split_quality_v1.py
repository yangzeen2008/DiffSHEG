"""New quality wiring checks with explicit metadata/raw/metric fixtures only.

No neural forward, optimizer, AD, real training, development label payload or
sampling. Numeric fixture success never becomes real quality admission.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_quality_contract_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command


def main():
    start=time.monotonic();p=Q.load();Q.sources(p);out=Q.DEFAULT.parent/'offline_checks_v1';out.mkdir(exist_ok=False)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    import numpy as np
    import psutil
    import torch
    from utils import c010_arm_screen_gate as fields
    from utils.c010_arm_dual_executor import arm_coordinates
    from utils.c010_arm_zero_update_pipeline import _verify_arrays,_numpy_hash,_read_capture_arrays
    from utils.c010_split_quality_capture_v1 import validate_snapshot,measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    from assets import run_c010_split_quality_v1 as run
    torch.set_num_threads(1);peak=[0];tests=[]
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<180 and peak[0]<1536<<20,'Quality wiring CPU budget')
    def passed(name,**kw):budget();tests.append(dict(name=name,passed=True,**kw))
    def reject(fn):
        try:fn()
        except (ValueError,KeyError):return
        raise AssertionError('Expected new quality connection rejection')
    for file in ('utils/c010_split_quality_capture_v1.py','assets/run_c010_split_quality_v1.py'):
        tree=ast.parse((ROOT/file).read_text('utf-8'))
        require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('Adam','AdamW','SGD','step','backward','grad') for n in ast.walk(tree)),'No optimizer/AD call in quality path')
    reject(lambda:Q.admit(p,None));reject(lambda:Q.admit(dict(p,execution_enabled=True,execution_ready=True),None))
    denied=out/'disabled_CLI_must_not_exist'
    result=subprocess.run(python_command(run.__file__,['--run','--out',str(denied)],venv_root=ROOT/'.venv'),cwd=ROOT,
        capture_output=True,text=True,timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    require(result.returncode!=0 and 'Quality disabled before token/output/model/labels' in result.stderr and not denied.exists(),'Actual CLI cannot start empty template')
    passed('disabled_empty_template_and_actual_CLI_prevent_model_and_label_access')

    modeled=dict(origin='prospective_learning',failure=None,fields=736,updates=64,VJPs=64,pending_update=None,
        scheme_updates={s:32 for s in Q.SCHEMES},optimizer_step_outcome_unknown=False,
        operation_decision='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY',snapshots=[dict(scheme=s,step=i) for s in Q.SCHEMES for i in range(33)],
        monitors=[dict(scheme='shared_zero',step=0,source_index=i,values=dict(final_loss=100.)) for i in range(4)]
            +[dict(scheme=s,step=32,source_index=i,values=dict(final_loss=90.)) for s in Q.SCHEMES for i in range(4)])
    Q.learning_gate(modeled)
    for change in (dict(origin='synthetic_fixture'),dict(updates=63),dict(optimizer_step_outcome_unknown=True)):
        reject(lambda change=change:Q.learning_gate(dict(modeled,**change)))
    bad=copy.deepcopy(modeled);bad['monitors'][-1]['values']['final_loss']=99.999999
    reject(lambda:Q.learning_gate(bad))
    passed('learning_gate_checks_real_origin_complete32_steps_and_both_operation_gates',positive_records_are_modeled_not_provenance=True)

    fixture_path=ROOT/'logs/c010_split_learning_runtime_20261025/offline_checks_v1/complete_pair'/Q.SCHEMES[0]/'step_032.pt'
    bundle=torch.load(fixture_path,map_location='cpu',weights_only=True)
    sha=validate_snapshot(bundle,Q.SCHEMES[0],bundle['lineage'],'synthetic_fixture')
    require(len(sha)==64,'Only explicit fixture payload accepts fixture origin')
    reject(lambda:validate_snapshot(bundle,Q.SCHEMES[0],bundle['lineage'],'prospective_learning'))
    reject(lambda:validate_snapshot(bundle,Q.SCHEMES[1],bundle['lineage'],'synthetic_fixture'))
    reject(lambda:validate_snapshot(dict(bundle,step=8),Q.SCHEMES[0],bundle['lineage'],'synthetic_fixture'))
    bad=copy.deepcopy(bundle);bad['new_parameters']['V_AC']=torch.zeros(24,65)
    reject(lambda:validate_snapshot(bad,Q.SCHEMES[0],bundle['lineage'],'synthetic_fixture'))
    passed('step32_snapshot_origin_scheme_and_shape_prevent_old_or_synthetic_endpoint_relabeling')

    arms=np.asarray(arm_coordinates());arrays={}
    time64=np.arange(64,dtype=np.float32)
    raw={}
    for track,noise in (('reference',.02),('candidate',.01)):
        full=np.zeros((1,64,192),np.float32);full[...,arms]=(.05*np.sin(time64*.17)+noise*((-1.)**time64))[None,:,None]
        raw[track]=full
        pieces=[]
        for i,startframe in enumerate((0,10,20,30)):
            window=full[:,startframe:startframe+34].copy();prefix=np.zeros_like(window);mask=np.zeros_like(window,dtype=bool)
            if i:prefix[:,:20]=arrays[f'{track}_window_{i-1}'][:,10:30];mask[:,:20]=True
            arrays[f'{track}_window_{i}']=window;arrays[f'{track}_prefix_{i}']=prefix;arrays[f'{track}_mask_{i}']=mask
            pieces.append(window[:,0:30] if not i else window[:,20:30])
        arrays[track+'_committed']=np.concatenate(pieces,1)
    for i in range(4):
        arrays[f'noise_initial_{i}']=np.zeros((1,34,192),np.float32);arrays[f'noise_prefix_{i}']=np.zeros((1,34,192),np.float32)
    protection=_verify_arrays(arrays,np)
    noise=[{key:_numpy_hash(arrays[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
    noise_sha=hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    fixture_p=copy.deepcopy(p);fixture_p['endpoints']={s:dict(snapshot=dict(scheme=s,step=32,new_parameter_sha256=str(i+1)*64)) for i,s in enumerate(Q.SCHEMES)}
    root=out/'modeled_capture_index';root.mkdir(exist_ok=False);cases=[]
    for task in p['cases']:
        folder=root/f'case_{task["index"]:02d}';folder.mkdir(exist_ok=False);path=folder/'capture_arrays_v1.npz'
        with path.open('xb') as f:np.savez_compressed(f,**arrays)
        m=dict(schema='c010_split_quality_capture_v1',index=task['index'],scheme=task['scheme'],identity=task['identity'],endpoint_update=32,
            endpoint_snapshot=fixture_p['endpoints'][task['scheme']]['snapshot'],fields=1600,updates=0,AD=0,label_payload_reads=0,
            counts=dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080),
            protection=protection,build_graph=False,conditions_sha256='a'*64,noise_sha256=noise_sha,arrays_binding=file_binding(path))
        Q.case_check(fixture_p,m);bounded_json(folder/'capture_manifest_v1.json',m)
        cases.append(dict(**m,manifest=m,manifest_binding=file_binding(folder/'capture_manifest_v1.json')))
    nonce='f'*48;index=dict(schema='c010_split_quality_index_v1',origin='prospective_quality',protocol_sha256=Q.digest(fixture_p),attempt_nonce=nonce,cases=cases)
    generation=dict(protocol_sha256=Q.digest(fixture_p),attempt_nonce=nonce,failure=None,completed_cases=32,fields=51200,updates=0,AD=0,label_payload_reads=0,all_states_unchanged=True)
    Q.index_check(fixture_p,index,generation,root,nonce)
    partial=copy.deepcopy(index);partial['cases'].pop()
    bounded_json(root/'capture_index_v1.json',partial);bounded_json(root/'worker_result_v1.json',generation)
    with patch.object(BoundInputs,'__init__',side_effect=AssertionError('No label reader before complete captures')):
        reject(lambda:run.score(fixture_p,dict(nonce=nonce),root,budget))
    for key,value in (('AD',1),('fields',1599),('label_payload_reads',1),('endpoint_update',8)):
        reject(lambda key=key,value=value:Q.case_check(fixture_p,dict(cases[0],**{key:value})))
    duplicate=copy.deepcopy(index);duplicate['cases'][-1]=duplicate['cases'][0]
    reject(lambda:Q.index_check(fixture_p,duplicate,generation,root,nonce))
    passed('all32_capture_barrier_identity_and_zero_counters_precede_even_label_reader_construction',modeled_counts_are_not_neural_calls=True)

    # Reuse only the old synthetic skeleton builder; no old tests are run.
    spec=importlib.util.spec_from_file_location('_quality_skeleton_fixture',ROOT/'tests/regression/c010_arm_screen_metrics_checks.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    _,_,stats,source=helper.synthetic()
    target=np.zeros((60,192),np.float32);target[:,arms]=(.05*np.sin(time64[:60]*.17))[:,None]
    label=dict(target=target,statistics=stats,source=source)
    loaded=_read_capture_arrays(cases[0]['arrays_binding']['path'],np)
    with patch.object(torch.optim,'Adam',side_effect=AssertionError('No optimizer')),patch.object(torch.autograd,'grad',side_effect=AssertionError('No AD')):
        metrics=measure_capture(cases[0],loaded,label)
    require(set(metrics['candidate']['native173'])==fields.native_fields() and set(metrics['candidate']['world_hand_errors'])==fields.world_fields(),'Original complete producer reused')
    bad=copy.deepcopy(loaded);bad['candidate_prefix_1'][0,0,arms[0]]+=.1
    reject(lambda:measure_capture(cases[0],bad,label))
    passed('new_raw_capture_to_unchanged_metric_producer_and_protection_recheck',synthetic_array_metric_productions=2)

    def metric(value):
        return dict(native173={k:value for k in fields.native_fields()},segment_errors={k:value for k in fields.segment_fields()},
            world_hand_errors={k:value for k in fields.world_fields()},self_motion={k:dict(prediction_energy=value*value,target_energy=1.) for k in fields.self_fields()},
            target_sha256='1'*64,conditions_sha256='2'*64,noise_sha256='3'*64,capture_sha256='4'*64)
    rows=[];cached={}
    for t in p['cases']:
        rows.append(dict(**t['identity'],scheme=t['scheme'],endpoint_update=32,protected_values_equal=True,baseline=metric(1.),candidate=metric(.97 if t['scheme']==Q.SCHEMES[0] else .8)))
        cached[t['identity']['clip'],t['identity']['seed']]=metric(.99)
    decision=Q.evaluate(rows,p['data']['development'],cached,origin='synthetic_fixture')
    require(decision['decision']=='SYNTHETIC_NO_QUALITY_ADMISSION' and decision['individual'][Q.SCHEMES[1]]['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY'
        and decision['W_vs_U']['dominates'] and not decision['default_promotion'],'Numeric fixture supports rule testing only')
    passed('E9_U_W_and_cached_C32_comparison_rules_keep_synthetic_outcome_nonadmitting')
    bad=copy.deepcopy(rows);coordinate=next(iter(fields.world_fields()));bad[16]['candidate']['world_hand_errors'][coordinate]=.98
    decision=Q.evaluate(bad,p['data']['development'],cached,origin='synthetic_fixture')
    require(decision['individual'][Q.SCHEMES[1]]['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY' and not decision['W_vs_U']['dominates'],'An incremental cost can block W despite E9 core benefits')
    bad[16]['candidate']['world_hand_errors'][coordinate]=1.000001
    decision=Q.evaluate(bad,p['data']['development'],cached,origin='synthetic_fixture')
    require(decision['individual'][Q.SCHEMES[1]]['numerical_gate']=='REGRESSION_STOP','One local cost regression not averaged away')
    passed('local_cost_and_W_vs_U_regressions_block_apparent_jerk_benefit')
    reject(lambda:Q.evaluate(rows[:-1],p['data']['development'],cached,origin='synthetic_fixture'))
    bad=copy.deepcopy(rows);bad[16]['candidate']['target_sha256']='0'*64
    reject(lambda:Q.evaluate(bad,p['data']['development'],cached,origin='synthetic_fixture'))
    bad=copy.deepcopy(rows);bad[16]['candidate']['self_motion'][next(iter(fields.self_fields()))]['target_energy']=2.
    reject(lambda:Q.evaluate(bad,p['data']['development'],cached,origin='synthetic_fixture'))
    bad=copy.deepcopy(cached);bad[next(iter(bad))]['self_motion'][next(iter(fields.self_fields()))]['target_energy']=2.
    reject(lambda:Q.evaluate(rows,p['data']['development'],bad,origin='synthetic_fixture'))
    passed('missing_support_or_mismatched_target_identity_and_energy_rejected')
    Q.sources(p);budget();require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU only, no parent/model imports')
    report=dict(status='NEW_SPLIT_QUALITY_CONNECTION_OFFLINE_PASS',passed=len(tests),tests=tests,
        actual_neural_forwards=0,actual_AD=0,actual_optimizer_instances=0,actual_training_updates=0,actual_sampling=0,
        real_development_label_payload_reads=0,real_learning_result_bound=False,quality_evaluated=False,
        modeled_metadata_does_not_authenticate_training_or_capture=True,synthetic_fixture_snapshots_not_real_endpoints=True,
        original_metric_functions_unchanged=True,old_test_suites_rerun=False,actual_GPU_quality_workflow_validated=False,
        elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],template_binding=file_binding(Q.DEFAULT),queued_actions=[])
    bounded_json(out/'offline_result_v1.json',report)
    print({k:report[k] for k in ('status','passed','actual_neural_forwards','actual_training_updates','elapsed_seconds')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true',required=True);p.parse_args();main()
