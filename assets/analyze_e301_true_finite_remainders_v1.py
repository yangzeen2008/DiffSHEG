"""Full-file physical first-order decomposition of existing finite failures.

No parameter proposal, threshold/scale fit, model invocation or curvature bound.
"""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e301_multigroup_physical_v1 as p
def read(path):return json.loads((ROOT/path).read_bytes())

def main():
    started=time.monotonic()
    actual=read('logs/e300_physical_reference_20261014/author_review_r2.json');p.require(actual['status']=='PASS_COMPLETE_FORWARD_PHYSICAL_DERIVATIVE_CONTRACT','Bound calibrated full forward physical derivative')
    original=read('logs/e296_original_cfm_B1_20261014/worker_result_v1.json');proposal=read('logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json');strip=read('logs/e298_single_activity_strip_20261014/proposal_review_v1.json')
    finite=read('logs/e296_finite_points_20261014/author_review_v1.json');finite_strip=read('logs/e298_single_strip_finite_20261014/author_review_v1.json')
    physical=next(x['binding'] for x in actual['full_maps'] if x['model']=='complete_condition');stop=next(x['binding'] for x in original['gradient_maps'] if x['label']=='B1_right_fingers_energy')
    displacements=[next(b for b in proposal['proposal_bindings'] if b['path'].endswith('/CFM_only_displacement.bin')),next(b for b in proposal['proposal_bindings'] if b['path'].endswith('/joint_B1_displacement.bin')),strip['proposal_binding']]
    labels=['CFM','joint','single_strip'];material=[physical,stop]+displacements
    references=['logs/e300_physical_reference_20261014/author_review_r2.json','logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json','logs/e298_single_activity_strip_20261014/proposal_review_v1.json','logs/e296_finite_points_20261014/author_review_v1.json','logs/e298_single_strip_finite_20261014/author_review_v1.json']
    bindings=material+[p.snapshot(path)['binding'] for path in references]
    for b in bindings:p.require(p.snapshot(b['path'])['binding']==b,'All existing gradient/displacement/finite contents unchanged')
    source=p.snapshot('assets/analyze_e301_true_finite_remainders_v1.py')['binding']
    p.save('finite_remainder_plan_v1.json',dict(status='FROZEN_FULL_FILE_TRUE_PHYSICAL_DECOMPOSITION',source_binding=source,material_bindings=bindings,rule='actual_delta = original_stop_gradient_pairing + (complete_physical-original_stop_gradient).dot(saved_displacement) + complete_physical_remainder',coordinates_per_displacement=156042224,no_new_candidate=True,no_step_scale_or_weight_fitting=True,no_segment_curvature_bound_claim=True,CPU_seconds=180,CPU_RSS_bytes=1<<30))
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import psutil
    process=psutil.Process();peak=0;N=156042224;terms={label:{k:[] for k in ('true','stop','difference','squared_norm')} for label in labels};checked=0
    files=[(ROOT/b['path']).open('rb') for b in material]
    try:
        for start in range(0,N,65536):
            peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-started<180 and peak<1<<30,'Bounded CPU full-file analysis')
            values=[np.fromfile(f,dtype=np.float64,count=min(65536,N-start)) for f in files]
            p.require(all(v.size==min(65536,N-start) and np.isfinite(v).all() for v in values),'Every input coordinate finite')
            a,sg=values[:2]
            for label,v in zip(labels,values[2:]):
                for k,x,y in [('true',a,v),('stop',sg,v),('difference',a-sg,v),('squared_norm',v,v)]:terms[label][k].append(float(np.sum(x*y)))
                checked+=v.size
        p.require(all(f.read(1)==b'' for f in files),'All complete gradient/displacement EOF')
    finally:
        for f in files:f.close()
    scalars={label:{k:math.fsum(v) for k,v in terms[label].items()} for label in labels};rows=[]
    allowed=finite_strip['finite_right_finger_constraint']['energy_upper']-finite_strip['finite_right_finger_constraint']['energy_lower']
    for label in labels:
        s=scalars[label]
        if label=='single_strip':
            old=finite_strip['finite_right_finger_constraint'];change=old['actual_energy_change'];oldpair=old['first_order_energy_change'];oldnorm=strip['final_products']['squared_norm']
        else:
            old=finite['right_fingers_actual_vs_linear'][label+'_proposed_point'];change=old['actual_difference'];oldpair=old['first_order_prediction'];oldnorm=proposal['proposal_products'][label]['squared_norm']
        p.require(math.isclose(s['stop'],oldpair,abs_tol=1e-12,rel_tol=1e-10) and math.isclose(s['squared_norm'],oldnorm,abs_tol=1e-12,rel_tol=1e-10),'Exact previous full displacement products')
        oldres=change-s['stop'];trueres=change-s['true'];identity=oldres-s['difference']-trueres
        p.require(abs(identity)<1e-12 and abs(s['true']-s['stop']-s['difference'])<1e-12,'True first-order mismatch plus remainder identity')
        rows.append(dict(displacement=label,actual_energy_change=change,old_stop_gradient_pairing=s['stop'],complete_physical_pairing=s['true'],first_order_mismatch=s['difference'],old_remaining=oldres,complete_physical_remaining=trueres,identity_error=identity,squared_displacement_norm=s['squared_norm'],allowed_energy_increase=allowed,complete_first_order_upper_pass=bool(0<=s['true']<=allowed),actual_finite_upper_pass=bool(0<=change<=allowed),candidate_STOP_preserved=True,remainder_NOT_segment_curvature_bound=True))
    p.require(checked==468126672,'Every coordinate of all three existing displacements')
    for b in bindings:p.require(p.snapshot(b['path'])['binding']==b,'All material contents preserved')
    p.require('torch' not in sys.modules and 'models' not in sys.modules,'No model or Torch invocation')
    report=dict(status='EXACT_PHYSICAL_REMAINDER_DECOMPOSITION_FINITE_STOP_PRESERVED',source_binding=source,material_bindings=bindings,rows=rows,coordinates_reviewed=checked,all_saved_coordinate_products_preserved=True,no_new_candidate=True,no_scale_or_weight_fitting=True,no_new_model_calls=True,no_GPU=True,optimizer_updates=0,committed_model_updates=0,cumulative_prior_actual_updates=6,quality='NOT_EVALUATED',training_admitted=False,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak,independent_researcher=False)
    print(json.dumps(dict(status=report['status'],rows=rows,binding=p.save('finite_remainder_review_v1.json',report))))

if __name__=='__main__':main()
