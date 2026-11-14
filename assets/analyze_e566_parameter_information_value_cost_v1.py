"""Metadata-only admission/cost review; reuse retained vectors before buying new gradients."""
from pathlib import Path
from fractions import Fraction as F
import json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.retained_case_span_e566_v1 import prove
NS='logs/e566_parameter_information_value_cost_20261020'
PREV='logs/e565_two_case_mixed5_output_cotangent_20261020_r2'
SOURCE='assets/analyze_e566_parameter_information_value_cost_v1.py';MATH='assets/retained_case_span_e566_v1.py'


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No child/network/solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'Only existing JSON/source; no vector or array material')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_parameter_information_benefit_cost_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE),e.binding(MATH)]+scope['input_bindings']
    old_span_path='logs/e558_shared_parameter_three_direction_span_20261020/shared_covector_outside_three_direction_span_v1.json'
    shared_plan_path='logs/e557_two_case_native4_parameter_vjp_20261020/execution_plan_v1.json'
    current_plan_path='logs/e561_shared_gradient_two_case_response_20261020/execution_plan_v1.json'
    reference_path='logs/e561_shared_gradient_two_case_response_20261020/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json'
    summary_path='logs/e557_two_case_native4_parameter_vjp_20261020/shared_current_parameter_information_summary_v1.json'
    recipe_path='assets/shared_gradient_reference_e560_v1.py'
    for path in (old_span_path,shared_plan_path,current_plan_path,reference_path,summary_path,recipe_path):inputs.append(e.binding(path))
    old_span=e.read(old_span_path);shared_plan=e.read(shared_plan_path);current_plan=e.read(current_plan_path);reference=e.read(reference_path);summary=e.read(summary_path)
    inputs += [old_span['input_Gram_binding'],old_span['input_third_reference_binding'],old_span['input_shared_review_binding'],shared_plan['native4_seed_binding']]
    for b in inputs:e.check(b)
    gram=e.read(old_span['input_Gram_binding']['path']);third=e.read(old_span['input_third_reference_binding']['path']);shared=e.read(old_span['input_shared_review_binding']['path'])
    seed=e.read(scope['input_bindings'][0]['path']);out=e.read(PREV+'/actual_outcome_v1.json');receipt=e.read(PREV+'/post_delivery_check_v1.json')
    e.require(receipt['output_seed_admitted'] and receipt['actual_execution_complete'] and not out['errors']
        and out['CPU_output_AD_calls']==seed['CPU_output_AD_calls']==1,'Only genuinely completed mixed5 output admission')
    witness=seed['actual_output_support_witness'];e.require(witness['actual_output_support_novelty_passed'] and witness['actual_coordinate']>witness['coordinate_limit'],'Resolved actual output-space novelty')
    e.require(seed['fixed_point_state_hash']==summary['fixed_point_state_hash']==current_plan['expected_point_state_hashes']['fixed_E521'],'Same E521 for named inventory')
    e.require(current_plan['review_directions']==shared_plan['review_directions'] and len(current_plan['review_directions'])==3,'Original three stored vectors remain the same in fourth-column plan')
    maps=[r['map_row'] for r in summary['case_maps']]
    e.require(reference['source_gradient_bindings']==[r['binding'] for r in maps] and reference['source_gradient_named_digests']==[r['named_digest'] for r in maps], 'Fourth rounded vector uses exactly these retained case maps')
    e.require(abs(F(reference['rounded_source_sum_squared_norm'])-F(shared['products']['rounded_sum_norm2']))
        <=F(reference['source_sum_norm_arithmetic_allowance'])+F(shared['arithmetic_allowances']['rounded_sum_norm2']), 'Two complete reads reconcile same rounded shared sum')
    e.require('def rounded_direction(first,second,normalizer):return -(first+second)/normalizer' in (ROOT/recipe_path).read_text('utf8'),'Actual fourth vector add/negate/divide recipe')
    identities=[]
    for row in maps:
        observed=c.identity(c.plain(ROOT/row['binding']['path']));e.require(observed==row['identity'],'Retained original map identity, no content opened');identities.append(observed)
    result=prove(old_span,gram,third,shared,reference,e.require)
    (ROOT/NS).mkdir(exist_ok=False)
    bound=save('retained_Scott_information_outside_four_direction_span_v1.json',dict(result,
        retained_map_row=maps[0],paired_Wayne_map_row=maps[1],input_old_span_binding=e.binding(old_span_path),
        input_shared_review_binding=old_span['input_shared_review_binding'],input_fourth_reference_binding=e.binding(reference_path),
        raw_map_identity_checks=identities,new_map_content_bytes_read=0,new_array_content_bytes_read=0))
    pairings=[]
    for pair in seed['combined_JVP_pairs']:
        actual=F(pair['output_AD_exact_product']);expected=F(pair['expected_exact']);limit=F(pair['numeric_limit'])
        e.require(abs(actual-expected)<=limit,'Actual combined mixed5 product within original admitted scale')
        pairings.append(dict(direction_index=pair['direction_index'],actual_exact=str(actual),rounded_coefficient_expectation_exact=str(expected),
            original_agreement_limit=pair['numeric_limit'],absolute_actual_over_limit=float(abs(actual)/limit),
            sign_not_resolved_from_zero_at_original_agreement_scale=abs(actual)<=limit,not_true_derivative_error_bound=True))
    vjp_path='logs/e557_two_case_native4_parameter_vjp_20261020/actual_outcome_v1.json';jvp_path='logs/e561_shared_gradient_two_case_response_20261020/actual_outcome_v1.json'
    inputs += [e.binding(vjp_path),e.binding(jvp_path)];vjp=e.read(vjp_path);jvp=e.read(jvp_path)
    e.require(not vjp['errors'] and not jvp['errors'],'Historical measured costs only from completed attempts')
    cost=save('minimum_parameter_information_routes_and_decision_v1.json',dict(status='CPU_ASSESSED_REUSE_RETAINED_CASE_MAP_BEFORE_NEW_PARAMETER_AD',
        current_mixed_output_seed_binding=scope['input_bindings'][0],retained_map_span_bound_binding=bound,
        actual_four_existing_joint_pairings=pairings,
        unresolved_question='Does the retained independent case-map component give a numerically resolved response of the new mixed5 obstruction and useful full protected response information?',
        recommended_route=dict(name='Existing E557 Scott native4 map, separately retained before case-sum',
            rationale='It already has a resolved stored component outside the current four-direction span; no new parameter gradient is needed merely to obtain a new parameter vector candidate.',
            future_parameter_VJPs=0,future_two_case_JVPs=2,future_new_gradient_map_exports=0,existing_raw_map_bytes=maps[0]['binding']['bytes'],
            no_full_direction_created_now=True,original_map_seed_is_old_native4_not_new_mixed5=True,
            mixed5_new_column_projection_UNKNOWN=True,full_response_rank_or_feasibility_UNKNOWN=True,
            historical_comparable_reference_and_two_JVP_owner_seconds=jvp['owner_seconds']),
        deferred_new_mixed5_gradient_route=dict(future_two_case_parameter_VJPs=2,then_two_case_JVPs_for_full_response=2,
            new_raw_gradient_bytes=2496675584,historical_parameter_VJP_owner_seconds=vjp['owner_seconds'],
            historical_two_stages_total_seconds=vjp['owner_seconds']+jvp['owner_seconds'],
            decision='DEFER: output novelty alone does not justify a new full-map batch while a retained independent parameter vector has not been assessed.'),
        conditional_historical_owner_saving_seconds=vjp['owner_seconds'],conditional_avoided_new_raw_bytes=2496675584,
        costs_are_historical_comparators_not_predictions_or_guarantees=True,
        required_future_validation=['Freeze one reuse-only mathematical source/normalization recipe and original case reference identities in a CPU minimum-response design.',
            'Before any future GPU, full CPU original-map SHA/name/EOF/identity and actual rounded-vector digest/norm reference; no theoretical self-reference substitute.',
            'Use already admitted old native4 Scott/Wayne output seeds for per-case parameter adjoint checks; full original maps make actual rounded old-map cross references available. No fresh seed/output AD is needed.',
            'Separately check current mixed5 detached seeds against all5 native/physical responses and own/combined products. Their new direction products are measurements, not assumed parameter references.',
            'Both cases keep13 primals/9 tangents/full generated20-frame prefixes and every original173/native/physical/floor/local/OR obligation.',
            'Check original five-row proof projection on the new saved column at original agreement scales. Tiny nonzero exact floating residual alone is not useful new target response or a true-network sign certificate.'],
        stop_gates=['No further coefficient fitting in the exact-obstructed four-column saved model.',
            'No automatic new VJP batch, other retained candidate, projection-subtracted vector, parameter point or training.',
            'If later one named reuse candidate gives unresolved/no useful mixed5 response, stop this reuse branch and assess cost anew; do not automatically rotate through more gradients.',
            'Any nonzero old-proof projection only tests that certificate; it does not prove the full conjunction/OR feasible or improve finite quality.'],
        current_GPU_or_new_gradient_batch_authorized=False,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    next_scope=save('next_CPU_retained_case_map_response_design_scope_v1.json',dict(status='CPU_ONLY_DESIGN_ONE_REUSE_MAP_TWO_CASE_RESPONSE_CHECK',
        input_bindings=[bound,cost]+inputs,
        scope='CPU-only JSON/source design the minimum two-case response check using exactly the retained E557 Scott native4 map, already proved to have stored information outside the four current directions. No new parameter VJP or output AD. Freeze original map/normalization mathematical recipe, complete-before-GPU stable rounded reference/digest, both old native4 adjoint references and separately current mixed5/five-support/whole-contract responses. Preserve all original case data/173/native/physical/floor/local/OR requirements. Reuse must not silently become another gradient batch. This design does not read arrays/maps, instantiate model, execute AD/GPU/solver, construct any full direction/point, fit coefficients, choose a step, train, add case or retry. A later ready plan/resource admission is required for any response execution.',
        source_map_row=maps[0],paired_old_Wayne_map_row=maps[1],new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E566_RETAINED_INFORMATION_AND_COST_ASSESSMENT',input_bindings=inputs,
        retained_map_bound_binding=bound,route_decision_binding=cost,next_scope_binding=next_scope,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        arrays_or_maps_read=False,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E566_CPU_ASSESSMENT',retained_Scott_outside_squared_norm_fraction_lower=result['outside_span_squared_norm_fraction_lower'],
        four_Gram_eigen_lower=result['four_Gram_minimum_eigenvalue_lower'],future_parameter_VJPs_for_recommended_route=0,new_GPU_calls=0)))


if __name__=='__main__':main()
