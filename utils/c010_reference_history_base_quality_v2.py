"""CPU recovery v2: correct _costs call only; original math/gates unchanged."""
import json
import math
from pathlib import Path

from utils.c010_es_owned_process import bounded_json,file_binding,require


def score(plan,root,check):
    import numpy as np
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_es_control_evaluation import _core,_costs
    root=Path(root);g=json.loads((root/'generation_result_v1.json').read_text('utf8'))
    require(g['failure'] is None and g['fields']==2400 and g['reference_capture_arrays_byte_equal']==13 and g['noise_arrays_byte_equal']==8 and g['first_window_byte_equal'],'Complete protected worker before labels')
    require(file_binding(g['capture_binding']['path'])==g['capture_binding'],'Exact new capture')
    with np.load(g['capture_binding']['path'],allow_pickle=False) as f:new={k:f[k] for k in f.files}
    with np.load(plan['case']['arrays_binding']['path'],allow_pickle=False) as f:old={k:f[k] for k in f.files}
    protection=_verify_arrays(new,np);_verify_arrays(old,np)
    require(np.array_equal(new['reference_committed'],old['reference_committed']),'Original reference remains exact')
    # Only this CPU stage parses the one already exposed label, after raw gates.
    reader=BoundInputs(plan,check_budget=check,read_receipt=lambda x:None)
    label=reader.development_label(plan['case']['identity']);require(reader.payload_reads==1,'One exposed label')
    bounded_json(root/'label_read_v1.json',dict(identity=plan['case']['identity'],payload_reads=1,after_worker_exit=True))
    original=json.loads(Path(plan['old_metrics_binding']['path']).read_text('utf8'))['cases'][0]
    require(all(original[k]==v for k,v in plan['case']['identity'].items()),'Exact old metric identity')
    metrics={}
    for name,x in [('E9',old['reference_committed'][0]),('E32',old['candidate_committed'][0]),('new',new['candidate_committed'][0])]:
        check();m=produce(x.astype(np.float64),np.asarray(label['target']),{k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
            conditions_sha256=original['candidate']['conditions_sha256'],noise_sha256=original['candidate']['noise_sha256'])
        if name in ('E9','E32'):require(m==original['baseline' if name=='E9' else 'candidate'],'Exact old score reproduction: '+name)
        metrics[name]=m
    identity=plan['case']['identity'];key=identity['clip'],identity['seed'];comparisons={}
    for name in ('E9','E32'):
        rows={key:dict(baseline=metrics[name],candidate=metrics['new'],protected_values_equal=protection['protected_values_equal'])}
        core=_core(rows,[key[0]],{key[0]:[key[1]]});reg,diff=_costs(rows,'baseline','candidate')
        require(len(core)==5 and len(diff)==289,'Unchanged full per-case core/cost domain')
        own=[]
        for side in ('left_arm','right_arm'):
            for region in ('full','interior','seam'):
                k='gesture_jerk/'+region+'/'+side
                a,b=[math.sqrt(metrics[n]['self_motion'][k]['prediction_energy']) for n in (name,'new')]
                own.append(dict(metric=k,baseline=a,candidate=b,delta=b-a,relative_change=None if a==0 else b/a-1))
        counts={kind:sum((x['delta']>0 if kind=='increase' else x['delta']<0 if kind=='decrease' else x['delta']==0) for x in diff)
                for kind in ('increase','decrease','equal')}
        comparisons[name]=dict(core=core,cost_regressions=reg,all_289_cost_differences=diff,cost_counts=counts,own_jerk=own,
            joint_five_percent_core=all(x['passed'] for x in core),strict_all_costs_no_regression=not reg)
    support=all(x['joint_five_percent_core'] and x['strict_all_costs_no_regression'] for x in comparisons.values())
    result=dict(status='SINGLE_EXPOSED_CASE_ORIGINAL_METRICS_COMPLETE',identity=identity,
        decision='SINGLE_CASE_SUPPORT_ONLY_NOT_PROMOTION' if support else 'REFERENCE_HISTORY_BASE_SINGLE_CASE_STOP',
        comparisons=comparisons,actual_fields=2400,AD=0,updates=0,label_payload_reads=1,
        E9_and_E32_original_scores_exact=True,quality_evaluated=True,independent_confirmation=False,default_promotion=False,
        gate='Original _core five-percent criteria and exact _costs 289 nonregressions; no tolerance relaxation.',queued_actions=[])
    bounded_json(root/'metrics_v1.json',dict(origin='ONE_REAL_NEW_FIELD_TRAJECTORY_AND_TWO_SAVED_ANCHORS',identity=identity,metrics=metrics))
    bounded_json(root/'quality_result_v1.json',result)
    return result
