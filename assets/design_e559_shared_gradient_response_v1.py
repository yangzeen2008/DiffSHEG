"""JSON-only minimal common-gradient response design; no vector materialization."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal, localcontext
import json, math, os, struct, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e559_shared_gradient_response_design_20261020'
PREV='logs/e558_shared_parameter_three_direction_span_20261020'
RUN='logs/e557_two_case_native4_parameter_vjp_20261020'
SOURCE='assets/design_e559_shared_gradient_response_v1.py'


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    binary_attempts=[]
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No design child, solver or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).suffix.lower() in ('.bin','.npz','.npy','.tar','.pt','.pth'):
            binary_attempts.append(str(args[0]));raise RuntimeError('E559_METADATA_ONLY_NO_BINARY_OPEN')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_shared_information_response_design_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    info=e.read(scope['input_bindings'][0]['path']);summary=e.read(RUN+'/shared_current_parameter_information_summary_v1.json')
    plan=e.read(RUN+'/execution_plan_v1.json');proof=e.read('logs/e553_three_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')
    seed=e.read(plan['native4_seed_binding']['path']);joint=e.read(plan['joint_contract_binding']['path'])
    seed_design=e.read(seed['design_binding']['path']);rules=e.read(plan['response_numeric_binding']['path'])
    old_registry_path='logs/e551_current_gradient_two_case_response_20261020/saved_three_column_two_case_response_registry_v1.json'
    old_registry=e.read(old_registry_path)
    inputs += [plan['joint_contract_binding'],plan['response_numeric_binding'],seed['design_binding'],e.binding(old_registry_path)]
    source_paths=['assets/current_gradient_direction_e550_v1.py','assets/current_gradient_reference_e550_v1.py',
        'assets/shared_native4_parameter_review_e556_v1.py','assets/case_response_e530_v1.py',
        'assets/cross_case_output_geometry_e555_v1.py','assets/execute_e551_current_gradient_two_case_v1.py']
    inputs += [e.binding(x) for x in source_paths]
    for b in inputs:e.check(b)
    fixed=summary['fixed_point_state_hash']
    e.require(F(info['outside_span_squared_norm_lower_exact'])>0 and summary['rounded_shared_gradient_nonzero_resolved']
        and fixed==joint['fixed_diagnostic_point_state_hash']==seed['fixed_point_state_hash']==seed_design['fixed_point_state_hash']==old_registry['fixed_point_state_hash'], 'Admitted common current-point information')
    e.require(len(summary['case_maps'])==len(joint['cases'])==len(plan['case_specs'])==len(seed['cases'])==2, 'Exactly original two cases')
    rows=[];inventories=[];case_checks=[];future_arrays=[];old_tangents=[]
    for index,(case,spec,row,seed_case,seed_spec,registry_case) in enumerate(zip(joint['cases'],plan['case_specs'],summary['case_maps'],seed['cases'],seed_design['cases'],old_registry['cases'])):
        e.require(case['case_id']==spec['case_id']==row['case_id']==seed_case['case_id']==seed_spec['case_id']==registry_case['case_id'], 'Every reference and output seed belongs to its own case')
        e.require(c.identity(c.plain(ROOT/row['map_row']['binding']['path']))==row['map_row']['identity'],'Original complete gradient identity, no raw content read')
        e.require(row['parameter_tensors']==552 and row['parameter_coordinates']==156042224,'Same full shared parameter topology')
        rows.append(row['map_row'])
        e.require(case['scientific_tolerance']==0 and case['GT_used_only_for_offline_scoring']
            and spec['condition_case']['mode']=='cold_start' and spec['condition_case']['initial_history']=='empty_mask'
            and not spec['condition_case'].get('GT_prefixes_authorized',False)
            and set(spec['generation_field_keys'])<=set(('audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std')),'Original GT-free generation and offline-only scoring')
        e.require((len(case['native173']),len(case['canonical42']),len(case['physical_primitives']),len(case['floor1440']),len(case['OR7']))==(173,42,5985,1440,7),'All original obligations')
        alternatives=sum(len(g['candidate_primitive_indices']) for g in case['OR7']);e.require(alternatives==13680,'All original OR alternatives')
        current=e.read(registry_case['columns'][2]['response_binding']['path']);inputs.append(registry_case['columns'][2]['response_binding'])
        e.require(current['case_id']==case['case_id'],'Actual current case baseline')
        guards={r['metric']:r for r in case['native173']}
        terms=seed_spec['primitive_terms'];e.require(len(terms)==2,'Two frozen own-case terms')
        for term in terms:
            original=proof['support_rows'][term['support_index']]
            e.require(original['case_index']==index and original['metric']==term['key'] and term['native_cap']==guards[term['key']]['cap']
                and F(term['exact_certificate_multiplier'])==F(proof['proof_weights_exact'][term['support_index']]),'Original four native terms/weights/own caps, no refit')
        inventories.append(dict(case_index=index,case_id=case['case_id'],current_quality_passed_native=current['actual_case_decision']['passed_native173'],
            native_count=173,canonical_aliases=42,physical_primitives=5985,physical_sides=11970,floors=1440,local_caps=case['local_caps'],OR_groups=7,OR_alternatives=alternatives,
            own_generation_binding=spec['generation_inputs_binding'],own_scoring_only_binding=spec['scoring_only_inputs_binding'],own_reference_binding=spec['fixed_primal_reference_binding'],
            own_context_binding=spec['native_expression_context_binding'],all_previous_columns=registry_case['columns']))
        case_checks.append(dict(case_index=index,case_id=case['case_id'],output_seed_prefix=('Scott','Wayne')[index],native_terms=terms,
            output_seed_array_binding=seed['array_binding'],output_seed_metadata_binding=plan['native4_seed_binding'],
            prior_parameter_map_row=row['map_row'],native_violation_scalar=seed_case['native_violation_scalar'],linear_seed_dot_output=seed_case['linear_seed_dot_current_output'],
            required_new_case_adjoint='Compare own saved q dot new case JVP with own complete g_case dot the actual new rounded shared direction, from reference-before-GPU phase.',
            required_individual_pairs='For both own terms, compare original full173 native plus/minus slopes to saved independent native output cotangents paired with the new committed tangent.',
            required_case_composite='Actual saved q and independent analytic q products, and frozen Float64-weighted native response sum; preserve original budgets and coefficient-rounding residuals.',
            protected_full_case_contract=True))
        future_arrays += [spec['fixed_primal_reference_binding'],spec['scoring_only_inputs_binding']]
        for previous in ('logs/e534_strict_common_anchor_direction00_20261020','logs/e538_strict_common_anchor_direction01_20261020','logs/e551_current_gradient_two_case_response_20261020'):
            metadata_path=previous+'/'+('Scott_GPU' if index==0 else 'Wayne_GPU')+'/GPU_worker_result_v1.json'
            inputs.append(e.binding(metadata_path));old_tangents.append(e.read(metadata_path)['raw_binding'])
    e.require([x['current_quality_passed_native'] for x in inventories]==[173,75] and len(joint['cases'][0]['local_caps'])==2 and not joint['cases'][1]['local_caps'],'Original quality and strict local caps unchanged')
    squared_norm=summary['rounded_shared_gradient_squared_norm']
    with localcontext() as context:
        context.prec=100;root=Decimal.from_float(squared_norm).sqrt();normalizer=float(root)
    e.require(normalizer==math.sqrt(squared_norm) and math.isfinite(normalizer) and normalizer>0,'Independent Decimal100 / binary64 sqrt normalizer agreement')
    ideal=-(F(summary['products']['rounded_sum_norm2'])+F(summary['products']['rounded_sum_low']))/F(normalizer)
    e.require(ideal<0,'Ideal exact-division common-gradient pairing negative; not an actual rounded-direction reference')
    (ROOT/NS).mkdir(exist_ok=False)
    formula=save('prospective_negative_shared_gradient_math_only_v1.json',dict(status='MATHEMATICAL_RECIPE_ONLY_NO_VECTOR_CREATED',
        fixed_point_state_hash=fixed,ordered_source_rows=rows,raw_layout_binding=scope['input_bindings'][2],parameter_tensors=552,parameter_coordinates=156042224,
        source_maps_already_include_their_two_native_Float64_weights=True,no_second_application_of_certificate_weights=True,
        first_operation='h_i = IEEE754 binary64 add(gScott_i, gWayne_i), in that fixed source order.',
        second_operation='d_i = IEEE754 binary64 divide(unary_minus(h_i), fixed_positive_normalizer).',
        squared_norm_of_actual_rounded_shared_covector=squared_norm,positive_frozen_Float64_normalizer=normalizer,
        normalizer_binary64_le_hex=struct.pack('<d',normalizer).hex(),Decimal100_sqrt_of_saved_binary64_norm2=str(root),
        prospective_sign=-1,no_old_span_projection_subtraction=True,no_old_column_refit=True,no_step_radius_or_learning_rate=True,
        ideal_unrounded_division_joint_pairing_exact=str(ideal),ideal_pairing_is_not_measurement_or_admission=True,
        actual_combined_parameter_reference_required='Stable gScott dot actual rounded d plus stable gWayne dot actual rounded d. It is not exactly -sqrt(norm_h_squared): both coordinate-add and divide rounding matter.',
        source_sum_rounding_low_required='TwoSum low_i = exact(gScott_i+gWayne_i)-h_i; stable h dot d plus low dot d must agree with the two separate case products within declared arithmetic bounds.',
        new_parameter_directions_created=0,new_combined_or_direction_map_exported=False))
    reference=save('required_reference_before_any_GPU_v1.json',dict(status='DESIGNED_NOT_EXECUTED_FULL_TWO_MAP_REFERENCE',formula_binding=formula,
        sources=rows,expected_full_read_bytes=2496675584,expected_parameter_tensors=552,expected_coordinates=156042224,
        checks=['Full original raw SHA, named order/shape digest, path and original opened-handle identities, common layout and exact EOF for both admitted gradient maps.',
            'Stream h=Float64(gScott+gWayne) and d=Float64((-h)/normalizer) without full combined/direction file. Freeze actual rounded direction named digest and ensure GPU reproduces identical coordinate bytes.',
            'Stable gScott dot d, gWayne dot d, h dot d, TwoSum low dot d, d dot d and h dot h, with exact-sample high/low checks and arithmetic allowances.',
            'Reconcile h squared norm with prior full E557 value/allowance, gScott dot d + gWayne dot d with h dot d + low dot d, and require resolved negative actual combined reference before launching GPU.',
            'Record per-case reference signs without replacing them by the total or requiring every individual metric to improve. No ideal -norm shortcut or zero-filled moment.',
            'Require both maps and all original input identities unchanged; close original handles before any GPU process.'],
        actual_rounded_direction_digest_unknown=True,actual_two_case_adjoint_references_unknown=True,
        current_full_reference_executed=False,new_parameter_direction_file_exports=0))
    numerical=dict(original_rules_binding=plan['response_numeric_binding'],scientific_tolerance=0,
        parameter_adjoint_limit='Original slope_abs + slope_rel*abs(actual full stable own-case g dot rounded d reference) + actual stable reference arithmetic allowance + explicitly recorded output product accumulation allowance.',
        independent_native_limit='Each own native expression plus/minus compared independently at original slope_abs+slope_rel*abs(independent_native_slope), never a rescaled scientific cap.',
        composite_limit='Sum abs(actual frozen Float64 coefficient_i)*(original slope_abs+slope_rel*abs(native_i slope)) for each case and both case sum, plus recorded q/independent-q and accumulation differences. No after-capture retuning.',
        original_slope_abs=rules['slope_abs'],original_slope_rel=rules['slope_rel'],output_coordinate_abs=1e-10,output_coordinate_rel=1e-8,
        original_budget_is_not_true_network_derivative_error_bound=True)
    deny=sorted(set(plan['GPU_forbidden_scoring_and_old_outputs'])|{s['scoring_only_inputs_binding']['path'] for s in plan['case_specs']}|
        {s['native_expression_context_binding']['path'] for s in plan['case_specs']}|{b['path'] for b in future_arrays}|{b['path'] for b in old_tangents}|{seed['array_binding']['path']})
    # Own current primal references are authorized for byte verification, not conditioning.
    deny=sorted(set(deny)-{s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']})
    cost_paths=['logs/e551_current_gradient_two_case_response_20261020/actual_outcome_v1.json',RUN+'/actual_outcome_v1.json',RUN+'/SHARED_CPU/CPU_review_v1.json']
    inputs += [e.binding(x) for x in cost_paths]
    design=save('minimal_two_case_shared_gradient_response_design_v1.json',dict(status='CPU_ONLY_SHARED_NATIVE4_RESPONSE_DESIGN',
        fixed_point_state_hash=fixed,formula_binding=formula,required_reference_binding=reference,case_inventories=inventories,case_checks=case_checks,
        original_joint_contract_binding=plan['joint_contract_binding'],original_AND_rows=27168,canonical_aliases=84,OR_groups=14,OR_alternatives=27360,
        original_four_row_obstruction_binding=scope['input_bindings'][3],prior_three_column_registry_binding=e.binding(old_registry_path),
        minimum_measurement=dict(new_mathematical_orientation=1,future_network_JVPs=2,future_parameter_VJPs=0,future_seed_output_AD_calls=0,
            new_column_role='current_shared_native4_negative_rounded_sum_gradient',not_an_existing_catalog_index=True,
            cases=[x['case_id'] for x in inventories],no_rerun_of_three_old_columns=True,no_extra_case=True),
        numerical_contract=numerical,
        shared_checks=['Compare sum of the two actual saved q dot new case JVP products to sum of full reference case parameter products, carrying all separate inherited budgets and arithmetic allowances.',
            'Retain all4 individual native slopes, both2-term case composites, joint composite and old exact certificate new-column projection; aggregate descent is not per-metric or per-protection acceptance.',
            'All13 original arrays byte/dtype exact per case; all9 tangent arrays and mask/prefix/stitching invariants. Same existing E521, RK4/50/four windows, two original float32 noise draws per window, live full20-frame generated prefixes.',
            'All original native173/canonical42/physical5985/sides11970/floors1440/local/OR7 and13680 alternatives each retained, both signed derivatives, independent Torch/SciPy output geometry.',
            'Only after actual reference/JVP/CPU/independent admission and source/RNG/state/native cleanup may a later CPU stage analyze the saved fourth column. No coefficient or finite candidate now.'],
        GPU_input_policy=dict(own_GT_free_generation_only=True,own_current_primal_reference_verification_only=True,
            mathematical_shared_direction_materials=[r['binding'] for r in rows],CPU_only_or_GPU_denied_paths=deny,
            own_seeds_GT_and_new_or_old_JVP_archives_CPU_only=True,install_audit_before_first_scientific_hash=True,
            actual_startup_and_postcheck_paths_and_complete_denied_set_must_be_exercised=True,parent_retains_all_CPU_only_integrities_before_after=True),
        prospective_pipeline=dict(order=['REFERENCE_CPU','Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU','independent_readback_and_cleanup'],
            owner_seconds=3600,worker_seconds=dict(REFERENCE_CPU=420,Scott_GPU=780,Scott_CPU=120,Wayne_GPU=780,Wayne_CPU=120),
            watchdog_seconds=dict(REFERENCE_CPU=450,Scott_GPU=810,Scott_CPU=150,Wayne_GPU=810,Wayne_CPU=150),
            independent_readback_reserve_seconds=150,cleanup_reserve_seconds=150,
            expected_field_calls_per_network_per_case=800,minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,
            required_actual_clock='One original3600s monotonic owner shared by all phases; actual cross-process STOP/deadline and original process/Job/handle cleanup required. Existing3600s implementation may be reused only after binding it to this reference-first plan.',
            measured_cost_bindings=[e.binding(x) for x in cost_paths],historical_cost_is_not_future_guarantee=True,resource_failure_consumes_no_case=True,automatic_retries=0),
        execution_entry_ready=False,GPU_execution_started=False,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,
        new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False))
    next_scope=save('next_CPU_shared_gradient_JVP_pipeline_preparation_scope_v1.json',dict(status='CPU_ONLY_PREPARE_REFERENCE_FIRST_SHARED_GRADIENT_TWO_CASE_JVP',
        input_bindings=[design,formula,reference]+inputs,source_map_rows=rows,old_JVP_capture_bindings=old_tangents,
        scope='CPU-only implement/preflight two-source Float64 add-then-negative-divide shared direction streaming, full-map reference-first two-case JVP adapter and own2term native4 adjoints. Keep actual existing E521 construction and complete original RK4/history/noise/time forward-AD body. May test finite original coordinate prefixes and historical real responses without constructing/exporting a full shared/normalized map or parameter direction. Exercise all actual GPU startup/postcheck inputs and exact denied set, preserve CPU parent integrity; bind actual3600s shared STOP/deadline and original cleanup. No model/GPU/network AD, full reference, new direction/point, solver, training, other case, automatic execution or retry in preparation.',
        future_maximum_network_JVPs=2,future_parameter_VJPs=0,future_owner_seconds=3600,
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0))
    for b in inputs:e.check(b)
    e.require(not binary_attempts,'No parameter/array content opened in mathematical design')
    save('CPU_completion_v1.json',dict(status='COMPLETE_E559_SHARED_GRADIENT_MINIMUM_RESPONSE_DESIGN',input_bindings=inputs,
        design_binding=design,formula_binding=formula,reference_binding=reference,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,binary_open_attempts=binary_attempts,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E559_CPU_DESIGN',future_network_JVPs=2,future_parameter_VJPs=0,
        mathematical_normalizer=normalizer,new_GPU_calls=0,new_AD_calls=0)))


if __name__=='__main__':main()
