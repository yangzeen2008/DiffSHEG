"""JSON/source-only stopping decision after the five-column obstruction."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e572_local_expansion_stopping_decision_20261020'
PREV='logs/e571_five_column_necessary_obstruction_20261020'
SOURCE='assets/analyze_e572_stopping_information_value_v1.py'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
PATHS=dict(shared_review='logs/e557_two_case_native4_parameter_vjp_20261020/SHARED_CPU/stable_five_map_shared_review_v1.json',
    shared_reference='logs/e561_shared_gradient_two_case_response_20261020/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json',
    retained_reference='logs/e569_retained_Scott_two_case_response_20261020/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json',
    shared_plan='logs/e561_shared_gradient_two_case_response_20261020/execution_plan_v1.json',
    retained_plan='logs/e569_retained_Scott_two_case_response_20261020/execution_plan_v1.json',
    maps='logs/e557_two_case_native4_parameter_vjp_20261020/shared_current_parameter_information_summary_v1.json',
    measured='logs/e569_retained_Scott_two_case_response_20261020/actual_retained_Scott_response_information_v1.json',
    previous_proof='logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No child/network/solver in stopping analysis')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'No arrays/maps/model payloads')
    sys.addaudithook(audit)
    sp=PREV+'/next_CPU_five_column_stopping_and_information_decision_scope_v1.json';scope=e.read(sp)
    inputs=[e.binding(sp),e.binding(SOURCE),e.binding(PREV+'/post_delivery_check_v1.json')]+scope['input_bindings']+[e.binding(x) for x in PATHS.values()]
    for b in inputs:e.check(b)
    current=e.read(PREV+'/exact_necessary_conjunction_obstruction_v1.json');semantics=e.read(PREV+'/actual_six_condition_semantics_and_rounding_v1.json')
    receipt=e.read(PREV+'/post_delivery_check_v1.json');old=e.read(PATHS['previous_proof']);summary=e.read(PATHS['maps'])
    shared=e.read(PATHS['shared_review']);h=e.read(PATHS['shared_reference']);s=e.read(PATHS['retained_reference']);hp=e.read(PATHS['shared_plan']);sp_plan=e.read(PATHS['retained_plan'])
    measured=e.read(PATHS['measured'])
    e.require(receipt['exact_obstruction_admitted'] and receipt['independent_analytic_obstruction_passed'] and receipt['all_original_resources_closed']
        and current['column_residuals_exact']==['0']*5 and F(current['weighted_constant_exact'])<0,'Admitted exact current local obstruction')
    maps=[r['map_row'] for r in summary['case_maps']]
    e.require(h['source_gradient_bindings']==s['source_gradient_bindings']==[r['binding'] for r in maps]
        and h['source_gradient_named_digests']==s['source_gradient_named_digests']==[r['named_digest'] for r in maps]
        and s['direction_source_bindings']==[maps[0]['binding']] and hp['named_layout']==sp_plan['named_layout'],'Same ordered original maps and full canonical topology')
    e.require(shared['full_SHAs_verified'] and not shared['prefix_only'] and shared['original_handles_closed']
        and all(r['full_raw_SHA_and_named_verified'] and not r['prefix_only'] and r['original_handle_closed'] for r in (h,s)),'Previously admitted full arithmetic evidence only')
    N=h['coordinates'];nH=F(h['normalizer']);nS=F(s['normalizer'])
    e.require(N==s['coordinates']==shared['coordinates']==156042224 and nH>0 and nS>0 and h['direction_sign']==s['direction_sign']==-1,'Actual rounded negative quotients')
    hnorm=F(h['rounded_source_sum_squared_norm'])+F(h['source_sum_norm_arithmetic_allowance'])
    snorm=F(s['source_squared_norms'][0])+F(s['source_norm_arithmetic_allowances'][0])
    e.require(hnorm/nH**2<4 and snorm/nS**2<4,'Both exact quotients have norm below2')
    low2=F(shared['products']['rounding_low_norm2'])+F(shared['arithmetic_allowances']['rounding_low_norm2'])
    root=math.nextafter(math.sqrt(float(low2)),math.inf)
    e.require(F(root)**2>=low2 and root>=0,'Conservative rational upper root for full source-add remainder')
    delta=F(2,2**53)+F(N,2**1075)
    remainder=F(root)+(nH+nS)*delta
    wayne_norm_lower=F(s['source_squared_norms'][1])-F(s['source_norm_arithmetic_allowances'][1])
    fraction=remainder**2/wayne_norm_lower;e.require(wayne_norm_lower>0 and 0<fraction<F(1,10**29),'Tiny stored-vector residual upper bound, not exact zero')
    # gW=h-gS+low; dH=RN(-h/nH), dS=RN(-gS/nS).
    # Hence ||gW-(-nH*dH+nS*dS)|| <= ||low||+(nH+nS)*delta.
    (ROOT/NS).mkdir(exist_ok=False)
    bound=save('retained_Wayne_near_existing_span_bound_v1.json',dict(status='STORED_WAYNE_HAS_SMALL_RESIDUAL_FROM_TWO_EXISTING_COLUMNS',
        original_case_maps=maps,source_reference_bindings=[e.binding(PATHS[k]) for k in ('shared_review','shared_reference','retained_reference')],
        existing_direction_roles=['current_shared_native4_negative_rounded_sum_gradient','current_retained_Scott_native4_negative_gradient'],
        algebraic_identity='gWayne = h - gScott + low, h=RN(gScott+gWayne); actual dH=RN(-h/nH), dS=RN(-gScott/nS).',
        comparison_in_existing_span='-nH*dH+nS*dS; uses frozen original divisors, not fitted correction coefficients; no vector constructed.',
        coordinates=N,nH_exact=str(nH),nS_exact=str(nS),source_add_remainder_squared_norm_upper_exact=str(low2),source_add_remainder_norm_upper_exact=str(F(root)),
        each_quotient_rounding_norm_error_upper_exact=str(delta),distance_to_existing_span_norm_upper_exact=str(remainder),distance_to_existing_span_norm_upper=float(remainder),
        Wayne_squared_norm_lower_exact=str(wayne_norm_lower),outside_span_squared_norm_fraction_upper_exact=str(fraction),outside_span_squared_norm_fraction_upper=float(fraction),
        upper_bound_not_claim_of_exact_linear_dependence=True,not_a_lower_bound_or_resolved_new_information=True,
        parameter_residual_small_does_not_bound_JVP_without_Jacobian_operator_bound=True,does_not_prove_response_column_redundant=True,
        no_new_map_or_direction_read_or_created=True,only_saved_vectors_and_declared_arithmetic_bounds=True,**ZERO))
    details=semantics['support_details'];negative=F(0);positive=F(0);by_case={0:F(0),1:F(0)}
    for r in details:
        value=F(r['proof_weight_exact'])*F(r['current_slack_exact']);by_case[r['case_index']]+=value
        if value<0:negative+=value
        else:positive+=value
    e.require(negative+positive==F(current['weighted_constant_exact']) and len(details)==6,'Exact six-condition balance')
    old_ids={r['row_id'] for r in old['support_rows']};new_ids={r['row_id'] for r in current['support_rows']}
    attribution=save('six_condition_tradeoff_and_evidence_boundary_v1.json',dict(status='EXACT_CURRENT_SUPPORT_BALANCE_NOT_CAUSAL_IMPORTANCE',support_details=details,
        weighted_failed_negative_slacks_exact=str(negative),weighted_passed_nonnegative_slacks_exact=str(positive),weighted_total_exact=str(negative+positive),
        case_contributions_exact=[str(by_case[i]) for i in (0,1)],retained_old_support_row_ids=sorted(old_ids&new_ids),removed_old_support_row_ids=sorted(old_ids-new_ids),added_current_support_row_ids=sorted(new_ids-old_ids),
        passed_protections_remain_required=True,weights_or_weighted_constants_not_comparable_across_different_certificates_as_quality_progress=True,
        support_weights_are_not_causal_importance_ranking=True,original_scientific_caps_not_relaxed=True,
        saved_local_infeasibility_not_finite_or_full_space_impossibility=True,**ZERO))
    costs={}
    for label,path in [('old_two_VJP','logs/e557_two_case_native4_parameter_vjp_20261020/actual_outcome_v1.json'),('old_shared_two_JVP','logs/e561_shared_gradient_two_case_response_20261020/actual_outcome_v1.json'),
        ('retained_Scott_two_JVP','logs/e569_retained_Scott_two_case_response_20261020/actual_outcome_v1.json'),('five_column_CPU_proof',PREV+'/actual_outcome_v1.json')]:
        inputs.append(e.binding(path));row=e.read(path);e.require(not row['errors'],'Historical cost from completed task');costs[label]=dict(owner_seconds=row['owner_seconds'],binding=e.binding(path))
    costs['five_column_CPU_proof']['solver_seconds']=e.read(PREV+'/numerical_proof_support_discovery_v1.json')['solver_seconds']
    fixed=summary['fixed_point_state_hash'];e.require(hp['expected_point_state_hashes']['fixed_E521']==sp_plan['expected_point_state_hashes']['fixed_E521']==fixed,'Same original fixed point')
    decision=save('mainline_information_value_and_local_expansion_stop_v1.json',dict(status='STOP_AUTOMATIC_LOCAL_COLUMN_EXPANSION_REORIENT_TO_END_TO_END_QUALITY_TEST_DESIGN',
        fixed_point_state_hash=fixed,retained_Wayne_residual_bound_binding=bound,exact_tradeoff_attribution_binding=attribution,historical_costs=costs,
        verified_benefit='Scott reuse gave resolved mixed5 response and saved rank4->5 with zero new parameter VJPs; it did not make the complete five-column local contract feasible or improve finite quality.',
        already_measured_joint_mixed5_response=measured['mixed5_combined'],current_quality=dict(Scott_passed_native=173,Wayne_passed_native=75,total_per_case=173),
        decisions=[dict(route='Fit/retry correction coordinates in the same five columns',decision='STOP',reason='Admitted exact necessary AND obstruction already excludes this frozen local model.'),
            dict(route='Rotate to the separately retained old Wayne native4 map',decision='DEFER_NO_RESPONSE_RUN',reason='Its stored-vector residual from the two measured directions has only an upper bound at rounding scale, with no demonstrated resolved new response benefit. Small parameter residual is not a network response bound.'),
            dict(route='Automatically create mixed6 seeds, new VJPs or further JVP batches',decision='STOP_AUTOMATIC_EXPANSION',reason='Changing certificate support does not by itself justify repeating a roughly19-minute acquisition stage; original quality remains unchanged.'),
            dict(route='Claim current method/global parameter space impossible or relax Scott/face constraints',decision='REJECT',reason='Evidence only concerns one fixed-point saved local basis. Original scientific caps and two case identities must remain unchanged.'),
            dict(route='Design a minimal end-to-end finite-quality test using existing cases/evidence',decision='NEXT_CPU_DESIGN_ONLY',reason='Make the next scientific question and acceptance explicit before further engineering or GPU acquisition. No new parameter point/step/coefficients or execution in this stage.')],
        historical_costs_not_future_runtime_guarantees=True,no_new_gradient_or_GPU_execution_plan_issued=True,no_new_mixed6_output_seed_created=True,
        no_automatic_retry_or_candidate_rotation=True,no_training_admission=True,**ZERO))
    next_scope=save('next_CPU_minimum_end_to_end_quality_test_design_scope_v1.json',dict(status='CPU_ONLY_DESIGN_MINIMUM_END_TO_END_QUALITY_TEST_OR_STOP',
        input_bindings=[decision,bound,attribution]+inputs,
        scope='CPU-only design one minimal falsifiable end-to-end finite-quality test for the existing two cases using original fixed-point/finite-output records, original own-case scientific caps and complete protections. State hypothesis, baseline/control, decisive quality acceptance, evidence to reuse, actual missing information/cost and stop rule. Distinguish zero-update derivative/rank evidence from finite-quality change and overlapping metrics from independent samples. Assess finite/nonlinear versus local-basis limitations without inferring global impossibility. Do not create a new mixed6 seed, gradient batch, parameter direction/point/coefficient/step, training or a ready GPU execution plan. No arrays/maps/model/AD/GPU/solver/new case/retry in this design; use JSON/source only. If no useful affordable test can be specified, record a concrete scientific stop/decision rather than another local-column expansion.',
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E572_INFORMATION_VALUE_AND_LOCAL_STOP_DECISION',input_bindings=inputs,residual_bound_binding=bound,
        attribution_binding=attribution,decision_binding=decision,next_scope_binding=next_scope,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        arrays_or_maps_read=False,new_execution_plan_issued=False,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E572_CPU_DECISION',Wayne_outside_fraction_upper=float(fraction),Wayne_residual_norm_upper=float(remainder),automatic_column_expansion='STOP',new_GPU_calls=0)))


if __name__=='__main__':main()
