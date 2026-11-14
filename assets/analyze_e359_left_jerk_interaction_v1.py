# -*- coding: utf-8 -*-
"""CPU-only native jerk/pose interactions from accepted complete-map products."""
from pathlib import Path
import decimal,itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e359_left_jerk_interaction_v1.py'
NS='logs/e359_left_jerk_interaction_20261018';OUT=ROOT/NS
PRE='logs/e358_left_jerk_preparation_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<2<<20,'Small metadata only')
    with (OUT/name).open('xb') as f:f.write(raw)
    return c.snapshot(NS+'/'+name)['binding']

def main():
    c.framework_free();began=time.monotonic();os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    def check(ok,message):c.require(time.monotonic()-began<30,'CPU30sec small-matrix budget');c.require(ok,message)
    check(not OUT.exists(),'Unique CPU analysis');OUT.mkdir()
    req=read(PRE+'next_CPU_left_jerk_interaction_requirements_v1.json');execution=read(PRE+'execution_result_20261018_v1.json');protocol=read(PRE+'protocol_v1.json');post=read(PRE+'execution_result_post_delivery_checks_v1.json');m=read(req['parameter_information_manifest_binding']['path']);author=read(req['CPU_review_binding']['path']);mats={r['role']:r['binding']['path'] for r in protocol['materials']}
    amp_path='logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    paths=[PRE+'next_CPU_left_jerk_interaction_requirements_v1.json',PRE+'execution_result_20261018_v1.json',PRE+'execution_result_post_delivery_checks_v1.json',PRE+'protocol_v1.json',req['parameter_information_manifest_binding']['path'],req['CPU_review_binding']['path'],mats['existing_current9'],mats['current_coverage'],mats['quality_requirements'],mats['protection_strategy'],mats['protection_real_replay'],mats['support_plan'],amp_path]
    check(all(c.plain(ROOT/path).st_size<4<<20 for path in paths),'Small metadata inputs only, no full map read');snapshots=[c.snapshot(path) for path in paths]
    for binding in (req['parameter_information_manifest_binding'],req['CPU_review_binding']):check(c.snapshot(binding['path'])['binding']==binding,'Accepted exact information bindings')
    for row in protocol['protected']:c.verify(row)
    check(execution['status']=='PASS_E358_ONE_REAL_LEFT_JERK_VJP_AND_FULL_CPU_REVIEW' and execution['original_resources_closed'] and post['actual_case_passed'] and author['all58_full_input_SHAs_verified'],'Fully accepted real maps, original resources closed')
    check(m['current_gradient_anchor_hash']==req['current_anchor_hash']==protocol['temporary_anchor_hash'] and m['fixed_reference_anchor_hash']!=req['current_anchor_hash'] and m['old48_not_relinearized_or_relabelled'],'One current E346 anchor, old48 not relabelled')
    metrics=m['current14_metrics'];H=np.array(m['current10_Gram']);W=np.array(m['recovery14_from_current10']);J=W@H@W.T
    check(H.shape==(10,10) and W.shape==(14,10) and len(metrics)==len(set(metrics))==14 and np.isfinite(H).all() and np.allclose(H,H.T,rtol=1e-12,atol=1e-10),'Ten real covectors and14 distinct metric rows')
    check(np.allclose(J,m['recovered14_Gram'],rtol=1e-12,atol=1e-8),'Reproduce four full-support derivative recoveries')
    prior=read(mats['existing_current9']);check(np.allclose(H[:9,:9],prior['current9_Gram'],rtol=1e-12,atol=1e-8) and m['current10_maps'][:9]==prior['current9_maps'],'Preserve previously accepted9 maps and their geometry')
    previous=read(mats['current_coverage']);rows={r['metric']:r for r in previous['rows']};quality=read(mats['quality_requirements']);caps={r['metric']:r['required_maximum'] for r in quality['requirements']};amp=read(amp_path);support=read(mats['support_plan'])
    check(len(rows)==173 and set(rows)==set(caps) and all(r['original_cap']==caps[k] and r['current_passed']==(r['current_value']<=caps[k]) and r['mandatory_actual_acceptance'] for k,r in rows.items()),'All173 exact original cap predicates retained')
    check(amp['metric']==metrics[0] and amp['actual_amplitude']>amp['target_amplitude'] and amp['actual_amplitude']>0 and math.isclose(amp['actual_energy'],amp['actual_amplitude']**2,abs_tol=1e-15) and amp['actual_native_error']==rows[metrics[0]]['current_value'],'Amplitude energy-to-native-error local branch')
    factors=np.ones(14);factors[0]=1/(2*amp['actual_amplitude']);native=J*np.outer(factors,factors);norm=np.sqrt(native.diagonal());cap=np.array([caps[k] for k in metrics]);cos=native/np.outer(norm,norm)
    check(np.all(norm>0) and np.all(cap>0) and np.isfinite(cos).all() and np.max(np.abs(cos))<1+1e-12,'Finite positive native norms and caps')
    pairs=[]
    for i,j in itertools.combinations(range(14),2):
        value=float(cos[i,j]);pairs.append(dict(first=metrics[i],second=metrics[j],cosine=value,angle_degrees=math.degrees(math.acos(max(-1.,min(1.,value)))),first_order_sign='aligned' if value>0 else 'opposing' if value<0 else 'orthogonal',second_metric_slope_along_negative_unit_first_gradient=float(-native[j,i]/norm[i]),first_metric_slope_along_negative_unit_second_gradient=float(-native[i,j]/norm[j]),finite_step_guarantee=False))
    jerk='component_mse/gesture_jerk/interior/left_fingers';index=metrics.index(jerk);check(index==9,'One added direct jerk row, not a recovery')
    focus=[]
    for j,k in enumerate(metrics):
        if j==index:continue
        focus.append(dict(jerk_metric=jerk,other_metric=k,cosine=float(cos[index,j]),other_native_slope_along_negative_unit_jerk_gradient=float(-native[j,index]/norm[index]),jerk_native_slope_along_negative_unit_other_gradient=float(-native[index,j]/norm[j]),other_cap_relative_slope_along_negative_unit_jerk_gradient=float(-native[j,index]/norm[index]/cap[j]),finite_step_guarantee=False))
    scaling=[dict(metric=k,current_native_value=rows[k]['current_value'],original_native_cap=float(cap[i]),cap_relative_excess=float((rows[k]['current_value']-cap[i])/cap[i]),raw_scalar_gradient_norm=float(math.sqrt(J[i,i])),native_gradient_norm=float(norm[i]),cap_relative_gradient_norm=float(norm[i]/cap[i]),source='energy VJP converted by local native chain rule' if i==0 else 'direct native MSE VJP' if i<10 else 'analytic full-support recovery') for i,k in enumerate(metrics)]
    focus_ids=[index,0]+[i for i,k in enumerate(metrics) if k.startswith('component_mse/gesture_pose/') and k.endswith(('/left_fingers','/all'))]
    ratio=float(max(norm[focus_ids]/cap[focus_ids])/min(norm[focus_ids]/cap[focus_ids]));raw_ratio=float(max(math.sqrt(J[i,i]) for i in focus_ids)/min(math.sqrt(J[i,i]) for i in focus_ids))
    interaction=save('left_jerk_native_interaction_v1.json',dict(status='PASS_MEASURED_LEFT_JERK_NATIVE_INTERACTION',metric_order=metrics,raw_scalar_Gram=J.tolist(),native_metric_Gram=native.tolist(),native_cap_relative_Gram=(native/np.outer(cap,cap)).tolist(),unit_gradient_cosines=cos.tolist(),all91_pairs=pairs,left_jerk_against_other13=focus,all14_native_scaling=scaling,focus_metrics=[metrics[i] for i in focus_ids],focus_raw_scalar_norm_ratio=raw_ratio,focus_cap_relative_gradient_norm_ratio=ratio,most_negative_measured_pair=min(pairs,key=lambda r:r['cosine']),amplitude_energy_to_native_error_factor=float(factors[0]),scope='Local analytic infinitesimal slopes only, at fixed E346 in the recorded Euclidean parameter metric. Lower jerk alone is not quality improvement. The measured amplitude is RIGHT-finger0:10; no left-amplitude derivative is inferred. No combination, weights, step, vector, solve, parameter FD or finite-response bound.'))
    expressions={r['metric']:r for r in support['recovery_expressions']};support_checks=[]
    for i in range(10,14):
        expression=expressions[metrics[i]];expected=np.zeros(10)
        for term in expression['terms']:expected[metrics.index(term['metric'])]=term['weight']
        error=abs(sum(t['weight']*rows[t['metric']]['current_value'] for t in expression['terms'])-rows[metrics[i]]['current_value'])
        check(np.array_equal(W[i],expected) and W[i,index]==0 and error<1e-12 and expression['full_original_quality_cap_retained'],'Four original support identities remain exact, no jerk contribution')
        support_checks.append(dict(metric=metrics[i],terms=expression['terms'],scalar_identity_abs_error=error,jerk_coefficient=0.,not_a_direct_VJP=True))
    support_binding=save('four_supports_and_jerk_scope_v1.json',dict(status='PASS_FOUR_EXISTING_SUPPORT_IDENTITIES_NO_NEW_RECOVERY',checks=support_checks,new_support_recoveries=0,left_finger_amplitude_derivative_available=False,all173_caps_42_intervals_1440_floors_and_upper_mandatory=True,lower_jerk_does_not_certify_motion_quality_or_amplitude=True))
    covered=set(metrics);updated=[]
    for prior_row in previous['rows']:
        r=dict(prior_row);r['parameter_gradient_at_E346_available']=r['metric'] in covered;r['parameter_derivative_evidence']='current direct VJP, native local chain rule for energy' if r['metric'] in metrics[:10] else 'current analytic full-support recovery' if r['metric'] in metrics[10:] else 'not acquired at E346';r['mandatory_actual_acceptance']=True;updated.append(r)
    remaining=[r for r in support['requests'] if r['metric'] not in metrics[:10]];failed={k for k,r in rows.items() if not r['current_passed']}
    check(len(remaining)==10 and len(covered&failed)==13 and len(covered-failed)==1,'14 covered metrics;13 failed and146 passing derivative gaps')
    def closure(keys):
        found=set(keys)
        while True:
            fresh={r['metric'] for r in support['recovery_expressions'] if all(t['metric'] in found for t in r['terms'])}-found
            if not fresh:return found
            found|=fresh
    complete=closure(covered|{r['metric'] for r in remaining});recoveries=complete-covered-{r['metric'] for r in remaining};check(len(complete)==28 and len(recoveries)==4 and failed<=complete,'Remaining10 requests+4 recoveries conditional, not acquired')
    families={}
    for r in remaining:
        _,kind,unused,group=r['metric'].split('/');families.setdefault((kind,group),[]).append(r['metric'])
    ranking=[]
    for (kind,group),direct in families.items():
        new=closure(covered|set(direct))-covered;ranking.append(dict(kind=kind,group=group,direct_metrics=direct,additional_failed=sum(k in failed for k in new),additional_metric_derivatives=sorted(new),max_cap_relative_excess=max((rows[k]['current_value']-caps[k])/caps[k] for k in new),not_a_proven_minimum_VJP_count=True))
    ranking.sort(key=lambda r:(-r['max_cap_relative_excess'],r['kind'],r['group']))
    coverage=save('current173_coverage_and_remaining10_v1.json',dict(status='FOURTEEN_CURRENT_DERIVATIVES_159_ORIGINAL_GUARDS_UNMEASURED',rows=updated,current_anchor_hash=req['current_anchor_hash'],actual_direct_covectors=10,actual_analytic_support_recoveries=4,actual_metric_derivative_coverage=14,current_failed_with_derivatives=13,current_passing_with_derivatives=1,unmeasured_failed=13,unmeasured_passing=146,remaining_prepared_direct_scalar_requests=remaining,remaining_prepared_direct_scalar_count=10,additional_support_recoveries_if_all10_acquired=sorted(recoveries),conditional_all_current_failures_covered=True,conditional_total_derivative_coverage=28,conditional_unmeasured_passing=145,remaining_family_priority=ranking,all_original173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,unmeasured_metrics_still_use_full_actual_output_acceptance=True,no_pre_execution_no_regression_or_finite_step_guarantee=True,new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_correction_solve_authorized=False,new_parameter_point_authorized=False,training_authorized=False))
    decimal.getcontext().prec=60;D=decimal.Decimal;hd=[[D(str(v)) for v in row] for row in m['current10_Gram']];wd=[[D(str(v)) for v in row] for row in m['recovery14_from_current10']]
    jd=[[sum((wd[i][a]*hd[a][b]*wd[j][b] for a in range(10) for b in range(10)),D(0)) for j in range(14)] for i in range(14)];fd=[D(1)]*14;fd[0]=D(1)/(2*D(str(amp['actual_amplitude'])));nd=[[jd[i][j]*fd[i]*fd[j] for j in range(14)] for i in range(14)];dn=[nd[i][i].sqrt() for i in range(14)]
    angle_errors=[];slope_errors=[];scale_errors=[]
    def comparison(value,observed,errors):
        exact=float(value);check(math.isclose(exact,observed,rel_tol=1e-12,abs_tol=1e-11),'Independent Decimal60 native quantity, absolute plus relative tolerance');errors.append(dict(abs_error=abs(exact-observed),relative_error=abs(exact-observed)/max(abs(exact),abs(observed),1e-300)))
    for pair in pairs:
        i=metrics.index(pair['first']);j=metrics.index(pair['second']);angle_errors.append(abs(float(nd[i][j]/(dn[i]*dn[j]))-pair['cosine']));comparison(-nd[j][i]/dn[i],pair['second_metric_slope_along_negative_unit_first_gradient'],slope_errors);comparison(-nd[i][j]/dn[j],pair['first_metric_slope_along_negative_unit_second_gradient'],slope_errors)
    for i,k in enumerate(metrics):comparison(dn[i]/D(str(caps[k])),scaling[i]['cap_relative_gradient_norm'],scale_errors)
    check(max(angle_errors)<1e-13 and len(pairs)==91 and len(slope_errors)==182,'91 angles,182 slopes independently reconstructed')
    review=save('CPU_independent_review_v1.json',dict(status='PASS_E359_DECIMAL91_ANGLES_182_NATIVE_SLOPES_14_CAP_SCALES',precision=60,actual_pair_angle_count=91,pair_cosine_max_abs_difference=max(angle_errors),native_directional_slope_count=182,native_slope_max_abs_difference=max(r['abs_error'] for r in slope_errors),native_slope_max_relative_difference=max(r['relative_error'] for r in slope_errors),cap_relative_gradient_norm_count=14,cap_relative_norm_max_abs_difference=max(r['abs_error'] for r in scale_errors),cap_relative_norm_max_relative_difference=max(r['relative_error'] for r in scale_errors),native_value_absolute_tolerance=1e-11,native_value_relative_tolerance=1e-12,all173_original_cap_predicates_checked=True,four_support_identities_checked=True,new_parameter_finite_difference_evidence=False,no_full_map_reread=True,new_GPU_calls=0,new_model_calls=0,new_updates=0))
    for row in snapshots:c.verify(row)
    for row in protocol['protected']:c.verify(row)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models','trainers','datasets')),'No model/framework import')
    next_=save('next_CPU_preparation_requirements_v1.json',dict(status='CPU_EXECUTOR_PREPARATION_ONLY_NEXT_UNMEASURED_FAMILY',current_anchor_hash=req['current_anchor_hash'],descriptive_priority=ranking[0],selection_basis='Largest original-cap relative excess among remaining prepared families; not an optimal acquisition proof or optimizer weights.',current_actual_derivative_coverage=14,next_scope='CPU-only preparation of named family executor, original scalar/output-normal and support checks, full-map review dimensions, measured costs and prospective bounded shared stop budget. No GPU execution, VJP, correction solve/vector, new point, model update or training during preparation.',new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_parameter_point_authorized=False,new_correction_solve_authorized=False,automatic_later_batches=False,training_authorized=False))
    summary=dict(status='PASS_E359_CPU_LEFT_JERK_NATIVE_INTERACTION_ANALYSIS',source_binding=c.snapshot(SOURCE)['binding'],input_snapshots=snapshots,interaction_binding=interaction,support_review_binding=support_binding,coverage_binding=coverage,independent_CPU_review_binding=review,next_CPU_preparation_requirements_binding=next_,CPU_seconds=time.monotonic()-began,current_anchor_hash=req['current_anchor_hash'],left_jerk_focus=focus,focus_raw_scalar_norm_ratio=raw_ratio,focus_cap_relative_norm_ratio=ratio,most_negative_measured_pair=min(pairs,key=lambda r:r['cosine']),actual_metric_derivative_coverage=14,unmeasured_failed_derivatives=13,unmeasured_passed_derivatives=146,remaining_prepared_scalar_count=10,additional_analytic_recoveries_if_all10_acquired=4,next_descriptive_family=ranking[0],current_actual_quality_passed=147,current_actual_quality_total=173,quality='LOCAL_REGRESSION_STOP',new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,no_finite_response_bound_created=True,training_authorized=False,paper_files_edited=False)
    binding=save('execution_summary_20261018_v1.json',summary);print(json.dumps(dict(status=summary['status'],binding=binding,CPU_seconds=summary['CPU_seconds'],jerk_against_other13=focus,next_descriptive_family=ranking[0])),flush=True)

if __name__=='__main__':main()
