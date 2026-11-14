# -*- coding: utf-8 -*-
"""CPU metadata analysis of three measured E346 covectors; no model execution."""
from pathlib import Path
import itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
NS='logs/e350_current_gradient_information_20261018';OUT=ROOT/NS
SOURCE='assets/analyze_e350_current_gradient_information_v1.py'
PREV='logs/e349_three_scalar_pilot_20261018/'

def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    common.require(len(raw)<2<<20,'Small metadata output only')
    with (OUT/name).open('xb') as f:f.write(raw)
    return common.snapshot(NS+'/'+name)['binding']

def main():
    common.framework_free();started=time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    def check(ok,message):
        common.require(time.monotonic()-started<30,'CPU metadata analysis30sec stop')
        common.require(ok,message)
    check(not OUT.exists(),'One new metadata analysis, preserve prior artifacts');OUT.mkdir()
    requirement=load(PREV+'next_CPU_current_gradient_information_requirements_v1.json')
    execution=load(PREV+'execution_result_20261018_v1.json');protocol=load(PREV+'protocol_v1.json')
    paths={x['role']:x['binding']['path'] for x in protocol['materials']}
    support_path='logs/e347_remaining26_attribution_20261018_r2/missing_same_anchor_derivative_expressions_CPU_plan_v1.json'
    amplitude_path='logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    inputs=[PREV+'next_CPU_current_gradient_information_requirements_v1.json',PREV+'execution_result_20261018_v1.json',PREV+'execution_result_post_delivery_checks_v1.json',PREV+'protocol_v1.json',requirement['CPU_review_binding']['path'],requirement['parameter_information_manifest_binding']['path'],paths['known48'],paths['guard_coverage'],paths['quality_requirements'],paths['normal_manifest'],support_path,amplitude_path]
    snapshots=[common.snapshot(x) for x in inputs]
    for binding in (requirement['CPU_review_binding'],requirement['parameter_information_manifest_binding']):check(common.snapshot(binding['path'])['binding']==binding,'Measured small input binding')
    for row in protocol['protected']:common.verify(row)
    m=load(requirement['parameter_information_manifest_binding']['path']);a=load(requirement['CPU_review_binding']['path']);known=load(paths['known48'])
    guards=load(paths['guard_coverage']);quality=load(paths['quality_requirements']);normal=load(paths['normal_manifest']);support=load(support_path);amp=load(amplitude_path)
    check(execution['status']=='PASS_THREE_REAL_E346_PARAMETER_COVECTORS_AND_FULL_CPU_REVIEW' and execution['original_resources_closed'] and a['all51_full_input_SHAs_verified'],'Use only accepted real pilot information')
    check(m['current_gradient_anchor_hash']==requirement['current_anchor_hash']==protocol['temporary_anchor_hash']==normal['common_parameter_anchor_hash']==support['common_anchor_state_hash'],'Current derivative information has one E346 anchor')
    check(m['fixed_reference_anchor_hash']==known['anchor_hash']!=m['current_gradient_anchor_hash'] and m['fixed48_labels']==known['basis_labels'],'Old48 remain separately anchored fixed vectors')
    metrics=m['current3_metrics'];check(metrics==[x['metric'] for x in protocol['metric_specs']] and len(set(metrics))==3,'Exactly three measured scalars')
    G=np.asarray(known['parameter_Gram48'],dtype=np.float64);C=np.asarray(m['fixed48_to_current3_inner_products'],dtype=np.float64);H=np.asarray(m['current3_Gram'],dtype=np.float64)
    check(G.shape==(48,48) and C.shape==(48,3) and H.shape==(3,3),'Measured matrix shapes')
    check(all(np.isfinite(x).all() for x in (G,C,H)) and np.allclose(H,H.T,atol=1e-12,rtol=1e-12),'Finite symmetric real Gram')
    H=(H+H.T)/2;d=np.sqrt(np.diag(G));n=np.sqrt(np.diag(H));R=G/np.outer(d,d);K=C/np.outer(d,n);T=H/np.outer(n,n)
    X=np.linalg.solve(R,K);X2=np.linalg.lstsq(R,K,rcond=1e-12)[0]
    check(np.allclose(X,X2,rtol=1e-7,atol=1e-9),'Independent small-matrix projection solutions')
    P=K.T@X;S=T-P;S=(S+S.T)/2
    direct_remainder=H-C.T@np.linalg.solve(G,C)
    check(np.allclose(S,direct_remainder/np.outer(n,n),rtol=1e-7,atol=1e-9),'Raw-coordinate and normalized Schur complements agree')
    outside=np.diag(S);check(np.all(outside>0) and np.all(outside<1) and np.allclose(outside,m['geometry']['outside_fixed48_squared_norm_fractions'],atol=1e-10,rtol=1e-9),'Three saved outside fractions independently reproduced')
    joint=np.block([[R,K],[K.T,T]]);eig=np.linalg.eigvalsh(joint);res_eig=np.linalg.eigvalsh(S)
    ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in (1e-8,1e-10,1e-12)}
    check(ranks==m['geometry']['joint_rank_sensitivity'] and min(res_eig)>0,'Three actual residuals add rank at reported numerical tolerances')
    projection_rows=[]
    for j,metric in enumerate(metrics):
        order=np.argsort(-np.abs(K[:,j]))[:5]
        projection_rows.append(dict(metric=metric,outside_fixed48_squared_norm_fraction=float(outside[j]),outside_fixed48_norm_fraction=float(math.sqrt(outside[j])),inside_fixed48_squared_norm_fraction=float(1-outside[j]),top_fixed_direction_cosines=[dict(label=m['fixed48_labels'][int(i)],cosine=float(K[i,j])) for i in order]))
    projection=save('fixed48_projection_and_residual_review_v1.json',dict(status='PASS_RECOMPUTED_MEASURED_SPAN_INFORMATION',rows=projection_rows,measured_cosine_matrix=T.tolist(),inside_fixed_span_cosine_matrix=(P/np.sqrt(np.outer(np.diag(P),np.diag(P)))).tolist(),outside_fixed_span_cosine_matrix=(S/np.sqrt(np.outer(outside,outside))).tolist(),normalized_residual_Gram=S.tolist(),normalized_residual_eigenvalues=res_eig.tolist(),joint_rank_sensitivity=ranks,old48_normalized_Gram_condition=float(np.linalg.cond(R)),largest_projection_solution_difference=float(np.max(np.abs(X-X2))),raw_and_normalized_projection_max_abs_difference=float(np.max(np.abs(S-direct_remainder/np.outer(n,n)))),old48_not_relinearized_or_relabelled=True,no_new_parameter_vector_constructed=True,scope='Coordinate geometry in the recorded Euclidean Float64 parameter metric; this does not certify another parameter point or resolve unmeasured quality guards.'))
    current={x['metric']:x for x in guards['rows']};caps={x['metric']:x['required_maximum'] for x in quality['requirements']}
    check(len(current)==173 and set(current)==set(caps) and all(row['original_cap']==caps[key] for key,row in current.items()),'All original173 strict caps unchanged')
    check(amp['metric']==metrics[0] and amp['actual_amplitude']>amp['target_amplitude'] and amp['actual_energy']>amp['original_energy_upper'],'Right amplitude is on the excess side of its original two-sided interval')
    check(math.isclose(amp['actual_energy'],protocol['metric_specs'][0]['scalar_value'],abs_tol=1e-15) and math.isclose(amp['actual_energy'],amp['actual_amplitude']**2,rel_tol=1e-13),'Recorded energy and amplitude agree')
    factor=np.asarray([1/(2*amp['actual_amplitude']),1.,1.]);native_H=H*np.outer(factor,factor)
    native_norm=np.sqrt(np.diag(native_H));native_caps=np.asarray([current[key]['original_cap'] for key in metrics]);relative_norm=native_norm/native_caps
    pair_rows=[]
    for i,j in itertools.combinations(range(3),2):
        # -g_i/||g_i|| is only a mathematical directional derivative, never an exported point.
        cosine=math.fsum([float(native_H[i,j])])/float(native_norm[i]*native_norm[j])
        check(math.isclose(cosine,float(T[i,j]),rel_tol=1e-12,abs_tol=1e-15),'Positive native-unit chain scaling preserves gradient angles')
        pair_rows.append(dict(first=metrics[i],second=metrics[j],cosine=cosine,angle_degrees=math.degrees(math.acos(max(-1.,min(1.,cosine)))),first_order_relationship='opposing' if cosine<0 else 'aligned',second_metric_slope_along_negative_unit_first_gradient=float(-native_H[j,i]/native_norm[i]),first_metric_slope_along_negative_unit_second_gradient=float(-native_H[i,j]/native_norm[j]),finite_step_guarantee=False))
    scale_rows=[dict(metric=key,exported_representation=spec['representation'],exported_gradient_norm=float(n[i]),native_metric_chain_factor=float(factor[i]),native_metric_gradient_norm=float(native_norm[i]),original_native_cap=float(native_caps[i]),native_cap_relative_gradient_norm=float(relative_norm[i]),current_native_value=current[key]['current_value'],native_cap_relative_excess=(current[key]['current_value']-current[key]['original_cap'])/current[key]['original_cap'],current_derivative_obtained_by='local analytic chain rule from measured squared energy' if i==0 else 'direct measured native MSE covector') for i,(key,spec) in enumerate(zip(metrics,protocol['metric_specs']))]
    conflict=save('current3_conflict_and_scaling_v1.json',dict(status='PASS_REAL_THREE_GRADIENT_LOCAL_CONFLICT_AND_SCALING',metric_order=metrics,measured_scalar_Gram=H.tolist(),native_metric_Gram=native_H.tolist(),unit_gradient_cosines=T.tolist(),pairs=pair_rows,scaling_rows=scale_rows,raw_export_norm_max_min_ratio=float(max(n)/min(n)),native_cap_relative_norm_max_min_ratio=float(max(relative_norm)/min(relative_norm)),amplitude_chain_rule='For current A>target and A>0, d|A-target|=dE/(2A), E=A^2. Original energy lower/upper and native cap are retained. This transform is local and is not a new finite-difference check.',all_three_desired_native_directions_are_decreases=True,scope='Only pairwise infinitesimal derivatives in the recorded Euclidean coordinates; no combined descent step, feasibility solve, finite-response bound or predicted quality acceptance. Weak negative cosines alone do not establish a global optimization obstruction.'))
    expressions=support['recovery_expressions'];available=set(metrics)
    def closure(keys):
        result=set(keys)
        while True:
            fresh={x['metric'] for x in expressions if all(t['metric'] in result for t in x['terms'])}-result
            if not fresh:return result
            result.update(fresh)
    covered=closure(available);check(covered==available,'No full-support parameter gradient can be recovered from the three current maps alone')
    rows=[]
    for row in guards['rows']:
        v=dict(row);key=v['metric'];v['parameter_gradient_at_E346_available']=key in covered
        v['parameter_derivative_evidence']='measured direct VJP with exact local native-unit conversion' if key in available else 'not acquired at E346'
        v['mandatory_actual_acceptance']=True;rows.append(v)
    remaining=[x for x in support['requests'] if x['metric'] not in available]
    potential=[]
    for request in remaining:
        new=closure(available|{request['metric']})-covered
        potential.append(dict(metric=request['metric'],currently_failed=request['currently_failed'],additional_original_metric_derivatives_if_acquired=sorted(new),additional_currently_failed=sum(not current[x]['current_passed'] for x in new),new_GPU_authorized=False))
    seam_pair=['component_mse/face_reconstruction/seam/mouth_jaw','component_mse/gesture_pose/seam/left_fingers']
    conditional=closure(available|set(seam_pair));conditional_extra=conditional-covered
    covered_fail=sum(not current[x]['current_passed'] for x in covered);passing=sum(x['current_passed'] for x in rows)
    check(len(remaining)==17 and covered_fail==3 and passing==147 and len(rows)-passing==26,'Actual current3, failed23 and passing147 derivative gaps')
    coverage=save('current_anchor173_derivative_coverage_v1.json',dict(status='THREE_CURRENT_COVECTORS_AVAILABLE_170_ORIGINAL_DERIVATIVES_UNMEASURED',current_anchor_hash=m['current_gradient_anchor_hash'],rows=rows,original_metric_count=173,current_quality_passed=147,current_quality_failed=26,direct_current_parameter_covectors=3,recovered_current_parameter_derivatives=0,current_failed_with_parameter_derivatives=covered_fail,current_failed_without_parameter_derivatives=26-covered_fail,current_passing_with_parameter_derivatives=0,current_passing_without_parameter_derivatives=147,CPU_output_normal_coverage_is_separate=28,remaining_prepared_scalar_expressions=remaining,unacquired_scalar_count=17,support_recovery_requirements=expressions,conditional_single_scalar_coverage=potential,conditional_two_seam_closure=dict(metrics=seam_pair,total_original_metric_derivatives_if_both_acquired=len(conditional),currently_failed_with_derivatives_if_both_acquired=sum(not current[x]['current_passed'] for x in conditional),currently_passing_with_derivatives_if_both_acquired=sum(current[x]['current_passed'] for x in conditional),additional_derivatives=sorted(conditional_extra),new_GPU_authorized=False,not_acquired_or_execution_ready=True),all173_caps_1440_floors_and_existential_upper_remain_mandatory=True,no_current_parameter_finite_difference_checks=True,old48_are_fixed_directions_not_same_anchor_guard_derivatives=True,does_not_certify_a_new_parameter_point=True))
    for x in snapshots:common.verify(x)
    for x in protocol['protected']:common.verify(x)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models','trainers','datasets')),'No framework, model or dataset imported')
    report=dict(status='PASS_E350_CPU_CURRENT_GRADIENT_INFORMATION_REVIEW',input_snapshots=snapshots,source_binding=common.snapshot(SOURCE)['binding'],projection_review_binding=projection,conflict_and_scaling_binding=conflict,derivative_coverage_binding=coverage,CPU_seconds=time.monotonic()-started,current_anchor_hash=m['current_gradient_anchor_hash'],fixed_reference_anchor_hash=m['fixed_reference_anchor_hash'],three_native_metric_pair_cosines=[x['cosine'] for x in pair_rows],outside_fixed48_squared_norm_fractions=outside.tolist(),actual_quality_passed=147,actual_quality_total=173,quality='LOCAL_REGRESSION_STOP',current_parameter_derivative_coverage=3,original_metric_derivative_gaps=170,current_failed_derivative_gaps=23,current_passing_derivative_gaps=147,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_vectors_constructed=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_new_finite_response_margin=True,training_authorized=False,paper_files_edited=False,protected_files_unchanged=True,next_scope='A future bounded acquisition design may consider mouth-seam and left-finger-pose-seam derivatives to complete two weighted full-support identities. No acquisition, new solve, point or training is authorized here. The other original guards still require an explicit protection strategy; these pairwise derivatives do not provide it.')
    binding=save('execution_summary_20261018_v1.json',report)
    print(json.dumps(dict(status=report['status'],binding=binding,CPU_seconds=report['CPU_seconds'],pair_cosines=report['three_native_metric_pair_cosines'],current_failed_derivative_gaps=23,current_passing_derivative_gaps=147)),flush=True)

if __name__=='__main__':main()
