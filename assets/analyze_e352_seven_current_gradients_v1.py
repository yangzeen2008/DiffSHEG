# -*- coding: utf-8 -*-
"""CPU-only measured seam/interior/full geometry, with unchanged native caps."""
from pathlib import Path
import itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
SOURCE='assets/analyze_e352_seven_current_gradients_v1.py'
NS='logs/e352_seven_current_gradient_analysis_20261018';OUT=ROOT/NS
PRE='logs/e351_two_seam_preparation_20261018_r2/'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');common.require(len(raw)<2<<20,'Small CPU metadata only')
    with (OUT/name).open('xb') as f:f.write(raw)
    return common.snapshot(NS+'/'+name)['binding']

def main():
    common.framework_free();started=time.monotonic();os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    def check(ok,message):common.require(time.monotonic()-started<30,'CPU metadata30sec bound');common.require(ok,message)
    check(not OUT.exists(),'Fresh actual CPU metadata analysis');OUT.mkdir()
    request=read(PRE+'next_CPU_seven_metric_analysis_requirements_v1.json');actual=read(PRE+'execution_result_20261018_v1.json');protocol=read(PRE+'protocol_v1.json');m=read(request['parameter_information_manifest_binding']['path']);author=read(request['CPU_review_binding']['path'])
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};amp_path='logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    inputs=[PRE+'next_CPU_seven_metric_analysis_requirements_v1.json',PRE+'execution_result_20261018_v1.json',PRE+'execution_result_post_delivery_checks_v1.json',PRE+'protocol_v1.json',request['parameter_information_manifest_binding']['path'],request['CPU_review_binding']['path'],mats['E350_coverage'],mats['quality_requirements'],mats['known48'],mats['support_plan'],amp_path]
    snapshots=[common.snapshot(x) for x in inputs]
    for b in (request['parameter_information_manifest_binding'],request['CPU_review_binding']):check(common.snapshot(b['path'])['binding']==b,'Accepted full-review information binding')
    for row in protocol['protected']:common.verify(row)
    check(actual['status']=='PASS_E351_TWO_REAL_SEAM_VJPS_AND_FULL_CPU_REVIEW' and actual['original_resources_closed'] and author['all53_full_input_SHAs_verified'],'Use accepted actual maps and closed original resources')
    check(m['current_gradient_anchor_hash']==request['current_anchor_hash']==protocol['temporary_anchor_hash'] and m['fixed_reference_anchor_hash']==request['fixed_reference_anchor_hash']!=request['current_anchor_hash'],'Separate fixed reference and current E346 anchors')
    metrics=m['current7_metrics'];H=np.asarray(m['current5_Gram']);W=np.asarray(m['recovery7_from_current5']);C=np.asarray(m['fixed48_to_current5_inner_products']);known=read(mats['known48']);G=np.asarray(known['parameter_Gram48'])
    check(H.shape==(5,5) and W.shape==(7,5) and C.shape==(48,5) and G.shape==(48,48) and len(metrics)==len(set(metrics))==7,'Five real current maps and two support rows')
    check(np.allclose(H,H.T,atol=1e-10,rtol=1e-12) and np.isfinite(H).all(),'Finite real current Gram')
    check(np.array_equal(W,np.vstack([np.eye(5),[0.,.95,0.,.05,0.],[0.,0.,.95,0.,.05]])),'Only the two declared weighted support identities')
    J=W@H@W.T;check(np.allclose(J,m['recovered7_Gram'],atol=1e-8,rtol=1e-12) and np.allclose(C@W.T,m['fixed48_to_recovered7_inner_products'],atol=1e-8,rtol=1e-12),'Reproduce saved seven-row current geometry without reading full maps')
    previous=read(mats['E350_coverage']);guard_rows={x['metric']:x for x in previous['rows']};quality=read(mats['quality_requirements']);caps={x['metric']:x['required_maximum'] for x in quality['requirements']};amp=read(amp_path)
    check(len(guard_rows)==173 and set(guard_rows)==set(caps) and all(x['original_cap']==caps[k] for k,x in guard_rows.items()),'All173 original native caps retained exactly')
    check(amp['actual_amplitude']>amp['target_amplitude'] and amp['actual_amplitude']>0 and amp['actual_energy']>amp['original_energy_upper'] and amp['metric']==metrics[0],'Correct local branch of right-finger energy-to-error derivative')
    factor=np.ones(7);factor[0]=1/(2*amp['actual_amplitude']);native=J*np.outer(factor,factor);norm=np.sqrt(np.diag(native));cap=np.asarray([caps[k] for k in metrics]);relative=native/np.outer(cap,cap);cos=native/np.outer(norm,norm)
    check(np.isfinite(relative).all() and np.all(norm>0) and np.allclose(np.diag(cos),1,atol=1e-13),'Finite native and cap-relative derivative geometry')
    pairs=[]
    for i,j in itertools.combinations(range(7),2):
        v=float(cos[i,j]);pairs.append(dict(first=metrics[i],second=metrics[j],cosine=v,angle_degrees=math.degrees(math.acos(max(-1.,min(1.,v)))),first_order_sign='opposing' if v<0 else 'aligned',second_metric_slope_along_negative_unit_first_gradient=float(-native[j,i]/norm[i]),first_metric_slope_along_negative_unit_second_gradient=float(-native[i,j]/norm[j]),finite_step_guarantee=False))
    rows=[dict(metric=k,current_native_value=guard_rows[k]['current_value'],original_native_cap=float(cap[i]),current_passed=guard_rows[k]['current_passed'],native_cap_relative_excess=(guard_rows[k]['current_value']-cap[i])/cap[i],native_metric_gradient_norm=float(norm[i]),native_cap_relative_gradient_norm=float(norm[i]/cap[i]),evidence='direct measured scalar covector, locally converted from squared energy' if i==0 else 'direct native MSE parameter VJP' if i<5 else 'weighted support derivative identity, no extra VJP or exported map') for i,k in enumerate(metrics)]
    conflict=save('seven_native_gradient_conflicts_and_scaling_v1.json',dict(status='PASS_SEVEN_CURRENT_NATIVE_METRIC_LOCAL_GEOMETRY',metric_order=metrics,raw_scalar_Gram=J.tolist(),native_metric_Gram=native.tolist(),native_cap_relative_Gram=relative.tolist(),unit_gradient_cosines=cos.tolist(),pairs=pairs,scaling_rows=rows,native_cap_relative_norm_max_min_ratio=float(max(norm/cap)/min(norm/cap)),native_chain_factors=factor.tolist(),amplitude_chain_rule='On current A>target, E=A^2 gives d|A-target|=dE/(2A). This is a local analytic derivative transformation, not another VJP or finite-difference test.',scope='Euclidean parameter coordinates and infinitesimal directional derivatives only. No combined direction, optimizer weights, step size, corrected vector, finite-response bound or new-point acceptance is produced.'))
    families=[]
    for seam,interior,full in ((3,1,5),(4,2,6)):
        ws=float(W[full,seam]);wi=float(W[full,interior]);weighted=ws*guard_rows[metrics[seam]]['current_value']+wi*guard_rows[metrics[interior]]['current_value'];native_value=guard_rows[metrics[full]]['current_value'];value_error=abs(weighted-native_value)
        check(ws==.05 and wi==.95 and value_error<=1e-12+1e-12*abs(native_value),'Original full/seam/interior scalar identity at current real point')
        seam_contribution=ws*J[seam,full]/J[full,full];interior_contribution=wi*J[interior,full]/J[full,full]
        check(math.isclose(float(seam_contribution+interior_contribution),1,abs_tol=1e-12),'Signed projected contributions sum to the full squared norm')
        families.append(dict(full_metric=metrics[full],seam_metric=metrics[seam],interior_metric=metrics[interior],seam_weight=ws,interior_weight=wi,seam_interior_cosine=float(cos[seam,interior]),full_seam_cosine=float(cos[full,seam]),full_interior_cosine=float(cos[full,interior]),native_full_value=native_value,weighted_scalar_identity_abs_error=value_error,signed_seam_projection_fraction_of_full_squared_norm=float(seam_contribution),signed_interior_projection_fraction_of_full_squared_norm=float(interior_contribution),negative_unit_full_gradient_seam_slope=float(-native[seam,full]/norm[full]),negative_unit_full_gradient_interior_slope=float(-native[interior,full]/norm[full]),weighted_subregion_caps_minus_original_full_cap=float(ws*cap[seam]+wi*cap[interior]-cap[full]),seam_native_cap_retained=True,full_native_cap_retained=True,seam_gate_not_replaced_by_full_metric=True,claim_scope='At this anchor, full descent has the recorded local derivatives. Alignment cannot guarantee any finite step, and the5% seam weight never replaces its independent original cap.'))
    support=save('seam_interior_full_support_analysis_v1.json',dict(status='PASS_TWO_ACTUAL_SUPPORT_FAMILY_DERIVATIVE_REVIEWS',families=families,seven_rows_not_seven_independent_VJPs=True,five_measured_maps_two_analytic_recoveries=True,all_individual_original_caps_retained=True))
    # Incremental information of the two seam maps, after the already measured3.
    d=np.sqrt(np.diag(G));e=np.sqrt(np.diag(H));R=G/np.outer(d,d);K=C/np.outer(d,e);T=H/np.outer(e,e);extended=np.block([[R,K],[K.T,T]])
    L=np.linalg.cholesky(extended[:51,:51]);Y=np.linalg.solve(L,extended[:51,51:53]);remainder=extended[51:53,51:53]-Y.T@Y
    direct=extended[51:53,51:53]-extended[51:53,:51]@np.linalg.solve(extended[:51,:51],extended[:51,51:53]);check(np.allclose(remainder,direct,atol=1e-10,rtol=1e-8),'Independent Cholesky and raw-normalized Schur projections')
    current_only=T[3:,3:]-T[3:,:3]@np.linalg.solve(T[:3,:3],T[:3,3:]);check(float(np.linalg.eigvalsh(remainder)[0])>=-1e-9,'Incremental seam information is positive semidefinite')
    novelty=save('incremental_two_seam_information_v1.json',dict(status='PASS_INCREMENTAL_ACTUAL_TWO_SEAM_INFORMATION',new_metric_order=metrics[3:5],outside_old_fixed48_squared_norm_fractions=m['geometry']['outside_fixed48_squared_norm_fractions'][3:5],outside_already_measured_current3_squared_norm_fractions=np.diag(current_only).tolist(),outside_fixed48_plus_already_measured_current3_squared_norm_fractions=np.diag(remainder).tolist(),normalized_incremental_residual_Gram=remainder.tolist(),normalized_incremental_residual_eigenvalues=np.linalg.eigvalsh(remainder).tolist(),independent_projection_max_abs_difference=float(np.max(np.abs(remainder-direct))),old48_remain_separate_anchor_fixed_vectors=True,full_parameter_vectors_not_read_or_constructed=True))
    covered=set(metrics);coverage_rows=[]
    for old in previous['rows']:
        row=dict(old);key=row['metric'];row['parameter_gradient_at_E346_available']=key in covered;row['parameter_derivative_evidence']='current direct VJP (energy uses native chain rule)' if key in metrics[:5] else 'current weighted full-support recovery' if key in metrics[5:] else 'not acquired at E346';row['mandatory_actual_acceptance']=True;coverage_rows.append(row)
    failed=sum(not r['current_passed'] for r in coverage_rows if r['metric'] in covered);passed=sum(r['current_passed'] for r in coverage_rows if r['metric'] in covered)
    check(failed==6 and passed==1 and len(covered)==7 and sum(r['current_passed'] for r in coverage_rows)==147,'Exactly six failed and one passing metric have current derivative information')
    plan=read(mats['support_plan']);remaining=[x for x in plan['requests'] if x['metric'] not in metrics[:5]];check(len(remaining)==15,'Only five of the prepared20 direct scalar expressions acquired')
    coverage=save('current173_derivative_coverage_v1.json',dict(status='SEVEN_CURRENT_METRIC_DERIVATIVES_166_UNMEASURED_ORIGINAL_GUARDS',rows=coverage_rows,current_anchor_hash=m['current_gradient_anchor_hash'],current_direct_covectors=5,current_support_recoveries=2,current_metric_derivative_coverage=7,current_failed_with_derivatives=6,current_passing_with_derivatives=1,unmeasured_failed=20,unmeasured_passing=146,remaining_prepared_direct_scalar_requests=remaining,remaining_prepared_direct_scalar_count=15,all173_original_caps_1440_floors_and_upper_mandatory=True,no_guaranteed_linear_protection_for_unmeasured166=True,no_new_parameter_finite_difference_evidence=True,no_new_finite_response_margin=True,new_GPU_authorized=False,new_parameter_point_authorized=False,new_correction_solve_authorized=False,training_authorized=False))
    for x in snapshots:common.verify(x)
    for x in protocol['protected']:common.verify(x)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models','trainers','datasets')),'No framework/model/dataset import or network execution')
    report=dict(status='PASS_E352_SEVEN_CURRENT_GRADIENT_CPU_ANALYSIS',source_binding=common.snapshot(SOURCE)['binding'],input_snapshots=snapshots,conflict_and_scaling_binding=conflict,support_family_review_binding=support,incremental_information_binding=novelty,coverage_binding=coverage,CPU_seconds=time.monotonic()-started,current_anchor_hash=m['current_gradient_anchor_hash'],fixed_reference_anchor_hash=m['fixed_reference_anchor_hash'],seam_interior_cosines=[x['seam_interior_cosine'] for x in families],full_interior_cosines=[x['full_interior_cosine'] for x in families],signed_seam_projection_fractions=[x['signed_seam_projection_fraction_of_full_squared_norm'] for x in families],most_negative_seven_metric_pair=min(pairs,key=lambda x:x['cosine']),native_cap_relative_gradient_norm_ratio=float(max(norm/cap)/min(norm/cap)),current_metric_derivative_coverage=7,unmeasured_original_guard_derivatives=166,current_actual_quality_passed=147,current_actual_quality_total=173,quality='LOCAL_REGRESSION_STOP',new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_vectors_constructed=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,paper_files_edited=False,training_authorized=False,next_scope='Current seam and interior directions are locally aligned in both measured families, so no opposing same-family tradeoff is established. Keep seam/interior/full native gates separate. Before any correction proposal, address the remaining20 failed and146 passing derivative gaps and finite-response uncertainty. Do not launch another acquisition, solve, parameter point or training automatically.')
    b=save('execution_summary_20261018_v1.json',report);print(json.dumps(dict(status=report['status'],binding=b,CPU_seconds=report['CPU_seconds'],seam_interior_cosines=report['seam_interior_cosines'],cap_relative_norm_ratio=report['native_cap_relative_gradient_norm_ratio'])),flush=True)

if __name__=='__main__':main()
