# -*- coding: utf-8 -*-
"""CPU-only local interaction of measured right-finger pose and amplitude rows."""
from pathlib import Path
import decimal,itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e355_right_pose_amplitude_v1.py'
NS='logs/e355_right_pose_amplitude_20261018';OUT=ROOT/NS
PRE='logs/e354_right_pose_preparation_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<2<<20,'Small CPU metadata result')
    with (OUT/name).open('xb') as f:f.write(raw)
    return c.snapshot(NS+'/'+name)['binding']

def main():
    c.framework_free();began=time.monotonic();os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    def check(ok,message):c.require(time.monotonic()-began<30,'CPU30sec small-matrix bound');c.require(ok,message)
    check(not OUT.exists(),'Fresh real-information analysis');OUT.mkdir()
    req=read(PRE+'next_CPU_right_pose_interaction_requirements_v1.json');execution=read(PRE+'execution_result_20261018_v1.json');protocol=read(PRE+'protocol_v1.json');m=read(req['parameter_information_manifest_binding']['path']);author=read(req['CPU_review_binding']['path']);mats={r['role']:r['binding']['path'] for r in protocol['materials']}
    amp_path='logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json';support_path=mats['support_plan']
    inputs=[PRE+'next_CPU_right_pose_interaction_requirements_v1.json',PRE+'execution_result_20261018_v1.json',PRE+'execution_result_post_delivery_checks_v1.json',PRE+'protocol_v1.json',req['parameter_information_manifest_binding']['path'],req['CPU_review_binding']['path'],mats['current_coverage'],mats['quality_requirements'],mats['protection_strategy'],mats['protection_real_replay'],support_path,amp_path]
    snapshots=[c.snapshot(path) for path in inputs]
    for b in (req['parameter_information_manifest_binding'],req['CPU_review_binding']):check(c.snapshot(b['path'])['binding']==b,'Accepted measured parameter information binding')
    for row in protocol['protected']:c.verify(row)
    check(execution['status']=='PASS_E354_TWO_REAL_RIGHT_POSE_VJPS_AND_FULL_CPU_REVIEW' and execution['original_resources_closed'] and author['all55_full_input_SHAs_verified'],'Use actual fully reviewed maps and closed original resources')
    check(m['current_gradient_anchor_hash']==req['current_anchor_hash']==protocol['temporary_anchor_hash'] and m['fixed_reference_anchor_hash']!=req['current_anchor_hash'] and m['old48_not_relinearized_or_relabelled'],'One current E346 anchor, old48 only separate reference vectors')
    metrics=m['current10_metrics'];H=np.array(m['current7_Gram']);W=np.array(m['recovery10_from_current7']);J=W@H@W.T
    check(H.shape==(7,7) and W.shape==(10,7) and len(metrics)==len(set(metrics))==10 and np.isfinite(H).all() and np.allclose(H,H.T,atol=1e-10,rtol=1e-12),'Seven measured maps and ten distinct scalar rows')
    check(np.allclose(J,m['recovered10_Gram'],atol=1e-8,rtol=1e-12),'Reproduce three analytic support rows from measured current7')
    previous=read(mats['current_coverage']);rows={r['metric']:r for r in previous['rows']};quality=read(mats['quality_requirements']);caps={r['metric']:r['required_maximum'] for r in quality['requirements']};amp=read(amp_path)
    check(len(rows)==173 and set(rows)==set(caps) and all(r['original_cap']==caps[k] and r['current_passed']==(r['current_value']<=caps[k]) for k,r in rows.items()),'All173 original exact cap predicates unchanged')
    check(amp['metric']==metrics[0] and amp['actual_amplitude']>amp['target_amplitude'] and amp['actual_amplitude']>0 and math.isclose(amp['actual_energy'],amp['actual_amplitude']**2,abs_tol=1e-15) and amp['actual_native_error']==rows[metrics[0]]['current_value'],'Correct branch for current right amplitude error and squared-energy derivative')
    factors=np.ones(10);factors[0]=1/(2*amp['actual_amplitude']);native=J*np.outer(factors,factors);norm=np.sqrt(native.diagonal());cap=np.asarray([caps[k] for k in metrics]);cos=native/np.outer(norm,norm)
    check(np.all(norm>0) and np.isfinite(cos).all() and np.allclose(cos,J/np.sqrt(np.outer(J.diagonal(),J.diagonal())),atol=1e-13,rtol=1e-12),'Positive native-unit chain scaling preserves all measured angles')
    pairs=[]
    for i,j in itertools.combinations(range(10),2):
        value=float(cos[i,j]);pairs.append(dict(first=metrics[i],second=metrics[j],cosine=value,angle_degrees=math.degrees(math.acos(max(-1.,min(1.,value)))),first_order_sign='aligned' if value>0 else 'opposing' if value<0 else 'orthogonal',second_metric_slope_along_negative_unit_first_gradient=float(-native[j,i]/norm[i]),first_metric_slope_along_negative_unit_second_gradient=float(-native[i,j]/norm[j]),finite_step_guarantee=False))
    focus_keys=['component_mse/gesture_pose/seam/right_fingers','component_mse/gesture_pose/interior/right_fingers','component_mse/gesture_pose/full/right_fingers'];focus_ids=[metrics.index(k) for k in focus_keys];focus=[]
    for i in focus_ids:
        focus.append(dict(pose_metric=metrics[i],amplitude_metric=metrics[0],cosine=float(cos[0,i]),native_amplitude_error_slope_along_negative_unit_pose_gradient=float(-native[0,i]/norm[i]),pose_error_slope_along_negative_unit_amplitude_error_gradient=float(-native[i,0]/norm[0]),current_native_pose_value=rows[metrics[i]]['current_value'],original_native_pose_cap=float(cap[i]),native_pose_cap_relative_excess=(rows[metrics[i]]['current_value']-cap[i])/cap[i],finite_step_guarantee=False))
    scaling=[dict(metric=metrics[i],current_native_value=rows[metrics[i]]['current_value'],original_native_cap=float(cap[i]),native_metric_gradient_norm=float(norm[i]),native_cap_relative_gradient_norm=float(norm[i]/cap[i]),source='direct measured squared-energy VJP converted by local chain rule' if i==0 else 'direct native MSE VJP' if i<7 else 'analytic full-support recovery, no extra VJP or map') for i in [0]+focus_ids]
    focus_ratio=float(max(norm[[0]+focus_ids]/cap[[0]+focus_ids])/min(norm[[0]+focus_ids]/cap[[0]+focus_ids]))
    interaction=save('right_pose_amplitude_native_interaction_v1.json',dict(status='PASS_MEASURED_RIGHT_POSE_AND_AMPLITUDE_LOCAL_INTERACTION',metric_order=metrics,raw_scalar_Gram=J.tolist(),native_metric_Gram=native.tolist(),native_cap_relative_Gram=(native/np.outer(cap,cap)).tolist(),unit_gradient_cosines=cos.tolist(),all45_pairs=pairs,right_pose_amplitude_focus=focus,focus_native_cap_relative_scaling=scaling,focus_cap_relative_gradient_norm_ratio=focus_ratio,most_negative_measured_pair=min(pairs,key=lambda x:x['cosine']),amplitude_energy_to_native_error_factor=float(factors[0]),amplitude_conversion='At current A>target and E=A^2: d|A-target|=dE/(2A). This exact local chain rule is not a parameter finite-difference validation.',scope='Negative unit-gradient slopes are analytic infinitesimal derivatives in the recorded Euclidean parameter metric. No parameter vector, step size, optimizer weights, common descent combination, finite-response bound or new-point acceptance is produced.'))
    seam,interior,full=focus_ids;support=read(support_path);expression=next(r for r in support['recovery_expressions'] if r['metric']==metrics[full]);terms=expression['terms'];expected=np.zeros(7)
    for term in terms:expected[metrics.index(term['metric'])]=term['weight']
    check(np.array_equal(W[full],expected) and terms==[{'metric':focus_keys[0],'weight':.05},{'metric':focus_keys[1],'weight':.95}],'Only the original right-finger full-support weights')
    scalar_error=abs(.05*rows[metrics[seam]]['current_value']+.95*rows[metrics[interior]]['current_value']-rows[metrics[full]]['current_value']);check(scalar_error<1e-12,'Original real full/seam/interior scalar identity')
    support_review=save('right_pose_support_review_v1.json',dict(status='PASS_RIGHT_POSE_SEAM_INTERIOR_FULL_RELATION',metric_order=focus_keys,seam_interior_cosine=float(cos[seam,interior]),full_seam_cosine=float(cos[full,seam]),full_interior_cosine=float(cos[full,interior]),scalar_identity_abs_error=scalar_error,seam_weight=.05,interior_weight=.95,signed_seam_projection_fraction_of_full_squared_norm=float(.05*J[seam,full]/J[full,full]),signed_interior_projection_fraction_of_full_squared_norm=float(.95*J[interior,full]/J[full,full]),seam_interior_full_original_caps_all_retained=True,full_row_is_not_an_independent_parameter_VJP=True))
    covered=set(metrics);updated=[]
    for prior in previous['rows']:
        r=dict(prior);r['parameter_gradient_at_E346_available']=r['metric'] in covered;r['parameter_derivative_evidence']='current direct parameter VJP, with native local chain rule for energy' if r['metric'] in metrics[:7] else 'current analytic full-support recovery' if r['metric'] in metrics[7:] else 'not acquired at E346';r['mandatory_actual_acceptance']=True;updated.append(r)
    remaining=[r for r in support['requests'] if r['metric'] not in metrics[:7]]
    check(len(remaining)==13 and sum(not rows[k]['current_passed'] for k in covered)==9 and sum(rows[k]['current_passed'] for k in covered)==1,'Ten current rows,17 failed plus146 passing derivative gaps;13 prepared requests left')
    def closure(keys):
        found=set(keys)
        while True:
            fresh={r['metric'] for r in support['recovery_expressions'] if all(t['metric'] in found for t in r['terms'])}-found
            if not fresh:return found
            found|=fresh
    complete=closure(covered|{r['metric'] for r in remaining});recovered=complete-covered-{r['metric'] for r in remaining};failed={k for k,r in rows.items() if not r['current_passed']}
    check(len(complete)==28 and len(recovered)==5 and failed<=complete,'Remaining13 direct expressions plus five recoveries still cover all17 unmeasured failures')
    families={}
    for r in remaining:
        _,kind,unused,group=r['metric'].split('/');families.setdefault((kind,group),[]).append(r['metric'])
    ranking=[]
    for (kind,group),direct in families.items():
        new=closure(covered|set(direct))-covered;ranking.append(dict(kind=kind,group=group,direct_metrics=direct,additional_failed=sum(k in failed for k in new),additional_metric_derivatives=sorted(new),max_cap_relative_excess=max((rows[k]['current_value']-caps[k])/caps[k] for k in new),not_a_proven_minimum_VJP_count=True))
    ranking.sort(key=lambda r:(-r['max_cap_relative_excess'],r['kind'],r['group']));priority=ranking[0]
    check((priority['kind'],priority['group'])==('gesture_pose','all') and len(priority['direct_metrics'])==2 and priority['additional_failed']==3,'Next descriptive priority is all-pose seam/interior, not an automatic acquisition')
    coverage=save('current173_coverage_and_remaining13_v1.json',dict(status='TEN_CURRENT_DERIVATIVES_163_ORIGINAL_GUARDS_UNMEASURED',rows=updated,current_anchor_hash=req['current_anchor_hash'],actual_direct_covectors=7,actual_analytic_support_recoveries=3,actual_metric_derivative_coverage=10,current_failed_with_derivatives=9,current_passing_with_derivatives=1,unmeasured_failed=17,unmeasured_passing=146,remaining_prepared_direct_scalar_requests=remaining,remaining_prepared_direct_scalar_count=13,additional_support_recoveries_if_all13_acquired=sorted(recovered),conditional_all_current_failures_covered=True,conditional_total_derivative_coverage=28,conditional_unmeasured_passing=145,remaining_family_priority=ranking,next_CPU_preparation=priority,all_original173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,unmeasured_metrics_still_use_full_actual_output_acceptance=True,no_pre_execution_no_regression_or_finite_step_guarantee=True,new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_correction_solve_authorized=False,new_parameter_point_authorized=False,training_authorized=False))
    # Reconstruct all45 angle calculations independently in Decimal60 from7 maps.
    decimal.getcontext().prec=60;D=decimal.Decimal;hd=[[D(str(v)) for v in row] for row in m['current7_Gram']];wd=[[D(str(v)) for v in row] for row in m['recovery10_from_current7']];jd=[[sum((wd[i][a]*hd[a][b]*wd[j][b] for a in range(7) for b in range(7)),D(0)) for j in range(10)] for i in range(10)];errors=[]
    for pair in pairs:
        i=metrics.index(pair['first']);j=metrics.index(pair['second']);errors.append(abs(float(jd[i][j]/(jd[i][i]*jd[j][j]).sqrt())-pair['cosine']))
    check(max(errors)<1e-13,'Decimal60 independent verification of all45 measured angles')
    amp_dec=D(1)/(D(2)*D(str(amp['actual_amplitude'])));native_slope_errors=[]
    for result,i in zip(focus,focus_ids):
        value=-amp_dec*jd[0][i]/jd[i][i].sqrt();native_slope_errors.append(abs(float(value)-result['native_amplitude_error_slope_along_negative_unit_pose_gradient']))
    check(max(native_slope_errors)<1e-12,'Independent native amplitude chain rule and focused directional slopes')
    review=save('CPU_independent_review_v1.json',dict(status='PASS_E355_DECIMAL45_ANGLES_NATIVE_SLOPES_AND_ORIGINAL173_CAPS',precision=60,actual_pair_angle_count=45,pair_cosine_max_abs_difference=max(errors),native_amplitude_slope_max_abs_difference=max(native_slope_errors),all173_original_native_cap_predicates_checked=True,right_full_support_identity_checked=True,actual_direct_parameter_VJPs_represented=7,analytic_recovered_rows=3,new_parameter_finite_difference_evidence=False,no_full_map_reread=True,new_GPU_calls=0,new_model_calls=0,new_updates=0))
    for row in snapshots:c.verify(row)
    for row in protocol['protected']:c.verify(row)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models','trainers','datasets')),'No network/framework/model import')
    next_=save('next_all_pose_CPU_preparation_requirements_v1.json',dict(status='CPU_EXECUTOR_PREPARATION_ONLY_ALL_POSE_SEAM_INTERIOR',current_anchor_hash=req['current_anchor_hash'],metrics=priority['direct_metrics'],current_actual_metric_derivative_coverage=10,conditional_coverage_after_two=13,conditional_failed_derivative_coverage=12,conditional_passing_derivative_coverage=1,full_support_recovery='component_mse/gesture_pose/full/all using original same-anchor seam/interior identity',max_current_native_cap_relative_excess=priority['max_cap_relative_excess'],next_scope='Prepare exactly the two all-pose seam/interior real parameter pullbacks and full named-map CPU review, based on previously measured runtime. Freeze a shared stopping budget and preserve all original actual quality gates before considering any GPU case. No GPU execution, correction solve, parameter point, model update or training during preparation.',new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_parameter_point_authorized=False,new_correction_solve_authorized=False,automatic_later_batches=False,training_authorized=False))
    summary=dict(status='PASS_E355_CPU_RIGHT_POSE_AMPLITUDE_INTERACTION_ANALYSIS',source_binding=c.snapshot(SOURCE)['binding'],input_snapshots=snapshots,interaction_binding=interaction,support_review_binding=support_review,coverage_binding=coverage,independent_CPU_review_binding=review,next_CPU_preparation_requirements_binding=next_,CPU_seconds=time.monotonic()-began,current_anchor_hash=req['current_anchor_hash'],right_pose_amplitude_cosines=[r['cosine'] for r in focus],right_seam_interior_cosine=float(cos[seam,interior]),right_full_interior_cosine=float(cos[full,interior]),right_pose_amplitude_cap_relative_norm_ratio=focus_ratio,most_negative_measured_pair=min(pairs,key=lambda r:r['cosine']),actual_metric_derivative_coverage=10,unmeasured_failed_derivatives=17,unmeasured_passed_derivatives=146,remaining_prepared_scalar_count=13,additional_analytic_recoveries_if_all13_acquired=5,current_actual_quality_passed=147,current_actual_quality_total=173,quality='LOCAL_REGRESSION_STOP',new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,no_finite_response_bound_created=True,training_authorized=False,paper_files_edited=False,next_scope='Prepare the currently largest remaining failed family: all-pose seam/interior, with its full-support recovery. The measured right-pose and amplitude rows are locally aligned, but retain the left/right-seam negative cross interaction and all163 unmeasured original derivative gaps. No solve or new point is admitted by this analysis.')
    b=save('execution_summary_20261018_v1.json',summary);print(json.dumps(dict(status=summary['status'],binding=b,CPU_seconds=summary['CPU_seconds'],right_pose_amplitude_cosines=summary['right_pose_amplitude_cosines'],right_seam_interior_cosine=summary['right_seam_interior_cosine'],focus_cap_relative_norm_ratio=focus_ratio)),flush=True)

if __name__=='__main__':main()
