"""Metadata-only design of one retained-case-map response, without new parameter AD."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal, localcontext
import json, math, os, struct, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e567_retained_Scott_minimum_response_design_20261020'
PREV='logs/e566_parameter_information_value_cost_20261020'
RUN='logs/e561_shared_gradient_two_case_response_20261020'
OLD='logs/e557_two_case_native4_parameter_vjp_20261020'
MIXED='logs/e565_two_case_mixed5_output_cotangent_20261020_r2'
SOURCE='assets/design_e567_retained_Scott_response_v1.py'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0)


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    denied=[]
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No design child/network/solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).suffix.lower() in ('.bin','.npz','.npy','.tar','.pt','.pth'):
            denied.append(str(args[0]));raise RuntimeError('E567_JSON_SOURCE_ONLY')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_retained_case_map_response_design_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE),e.binding(PREV+'/post_delivery_check_v1.json')]+scope['input_bindings']
    receipt=e.read(PREV+'/post_delivery_check_v1.json');e.require(receipt['next_scope_binding']==inputs[0] and not receipt['new_gradient_batch_started'],'Original selected one-reuse-map scope')
    plan=e.read(RUN+'/execution_plan_v1.json');summary=e.read(OLD+'/shared_current_parameter_information_summary_v1.json')
    seed=e.read(MIXED+'/admitted_two_case_mixed5_output_seeds_v1.json');oldseed=e.read(plan['native4_seed_binding']['path'])
    mix=e.read(seed['design_binding']['path']);old=e.read(oldseed['design_binding']['path']);joint=e.read(plan['joint_contract_binding']['path'])
    proof_path='logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'
    registry_path=RUN+'/saved_four_column_two_case_response_registry_v1.json';proof=e.read(proof_path);registry=e.read(registry_path)
    rules=e.read(plan['response_numeric_binding']['path']);numeric=e.read(MIXED+'/CPU_plan_v1.json')['numeric_rules']
    paths=[RUN+'/execution_plan_v1.json',OLD+'/shared_current_parameter_information_summary_v1.json',MIXED+'/admitted_two_case_mixed5_output_seeds_v1.json',
        MIXED+'/post_delivery_check_v1.json',MIXED+'/CPU_plan_v1.json',proof_path,registry_path,
        'assets/shared_gradient_reference_e560_v1.py','assets/shared_gradient_direction_e560_v1.py','assets/shared_gradient_runtime_e560_v1.py',
        'assets/shared_gradient_CPU_support_e560_v1.py','assets/case_response_e530_v1.py','assets/cross_case_output_geometry_e555_v1.py',
        'assets/mixed_output_geometry_e565_v1.py','assets/mixed_output_worker_e565_r2_v1.py']
    inputs += [e.binding(x) for x in paths]+[plan['joint_contract_binding'],plan['native4_seed_binding'],plan['response_numeric_binding'],seed['design_binding'],oldseed['design_binding']]
    for b in inputs:e.check(b)
    admission=e.read(MIXED+'/post_delivery_check_v1.json')
    fixed=summary['fixed_point_state_hash']
    e.require(admission['output_seed_admitted'] and admission['actual_execution_complete'] and fixed==seed['fixed_point_state_hash']==oldseed['fixed_point_state_hash']
        ==joint['fixed_diagnostic_point_state_hash']==mix['fixed_point_state_hash']==registry['fixed_point_state_hash'],'Admitted same-E521 original old/new seeds')
    maps=[x['map_row'] for x in summary['case_maps']]
    e.require(maps==[scope['source_map_row'],scope['paired_old_Wayne_map_row']] and len(maps)==2,'One source candidate, second map reference only')
    for row in maps:e.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Retained map original identity only')
    norm=summary['products']['Scott_norm2'];allow=summary['arithmetic_allowances']['Scott_norm2']
    e.require(F(norm)>F(allow)>0,'Resolved stored Scott norm')
    with localcontext() as context:
        context.prec=100;root=Decimal.from_float(norm).sqrt();normalizer=float(root)
    e.require(normalizer==math.sqrt(norm)>0,'Independent decimal100 normalizer')
    inventories=[];checks=[];captures=[];support=[]
    for i,(case,spec,oldcase,oldterms,mixcase,mixterms,reg) in enumerate(zip(joint['cases'],plan['case_specs'],oldseed['cases'],old['cases'],seed['cases'],mix['cases'],registry['cases'])):
        e.require(case['case_id']==spec['case_id']==oldcase['case_id']==oldterms['case_id']==mixcase['case_id']==mixterms['case_id']==reg['case_id']==summary['case_maps'][i]['case_id'],'Own case identity throughout')
        e.require(case['scientific_tolerance']==0 and case['GT_used_only_for_offline_scoring'] and spec['condition_case']['mode']=='cold_start'
            and spec['condition_case']['initial_history']=='empty_mask' and not spec['condition_case'].get('GT_prefixes_authorized',False),'Original offline GT and empty-history generation')
        e.require(set(spec['generation_field_keys'])<=set(('audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std')),'Only original generation fields')
        e.require((len(case['native173']),len(case['canonical42']),len(case['physical_primitives']),len(case['floor1440']),len(case['OR7']))==(173,42,5985,1440,7),'All original obligations')
        alternatives=sum(len(g['candidate_primitive_indices']) for g in case['OR7']);e.require(alternatives==13680,'All original OR alternatives')
        guards={x['metric']:x for x in case['native173']}
        for t in mixterms['primitive_terms']:
            k=t['support_index'];row=proof['support_rows'][k];weight=F(proof['proof_weights_exact'][k]);signed=F(t['coefficient_binary_exact'])
            e.require(row['case_index']==i and row['kind']==t['kind'] and row.get('metric',row.get('primitive_key'))==t['key']
                and signed==t['scalar_orientation']*F(float(weight)),'Actual exact proof weight and rounded signed mixed coefficient')
            if t['kind']=='native':e.require(t['reference_cap']==guards[t['key']]['cap'],'Own native original cap')
            else:e.require(k==4 and t['bound_sense']=='lower' and t['scalar_orientation']==-1 and signed<0
                and F(t['reference_cap'])==F(t['reference_cap_exact']) and F(t['reference_cap'])!=F(t['template_bound_not_the_current_case_bound']),'Actual physical lower bound, not old template')
            support.append(dict(case_index=i,support_index=k,row_id=row['row_id'],kind=t['kind'],key=t['key'],
                exact_positive_proof_weight=str(weight),signed_Float64_coefficient_exact=str(signed),scalar_orientation=t['scalar_orientation'],original_cap=t['reference_cap']))
        e.require(len(oldterms['primitive_terms'])==2 and len(mixterms['primitive_terms'])==(2,3)[i] and len(reg['columns'])==4,'Old2 and mixed2/3 terms, all four columns')
        capture_meta=RUN+'/'+('Scott_GPU','Wayne_GPU')[i]+'/GPU_worker_result_v1.json';inputs.append(e.binding(capture_meta));captures.append(e.read(capture_meta)['raw_binding'])
        inventories.append(dict(case_index=i,case_id=case['case_id'],original_case_spec=spec,current_quality_passed_native=(173,75)[i],
            native_count=173,canonical_aliases=42,physical_primitives=5985,physical_sides=11970,floors=1440,local_caps=case['local_caps'],OR_groups=7,OR_alternatives=alternatives,all_previous_columns=reg['columns']))
        checks.append(dict(case_index=i,case_id=case['case_id'],old_native4_terms=oldterms['primitive_terms'],new_mixed5_terms=mixterms['primitive_terms'],
            old_seed_metadata_binding=plan['native4_seed_binding'],old_seed_array_binding=oldseed['array_binding'],mixed_seed_metadata_binding=e.binding(MIXED+'/admitted_two_case_mixed5_output_seeds_v1.json'),
            mixed_seed_array_binding=seed['array_binding'],old_parameter_map_row=maps[i],
            old_scalar=oldcase['native_violation_scalar'],old_linear_q_dot_Y=oldcase['linear_seed_dot_current_output'],
            mixed_scalar=mixcase['mixed_violation_scalar'],mixed_linear_q_dot_Y=mixcase['linear_seed_dot_current_output'],
            old_adjoint_check='Own old native4 output q dot actual new JVP equals own old g_case dot actual rounded d from complete reference-before-GPU.',
            mixed_response_check='Own detached mixed5 q and independent analytic mixed5 q paired with new JVP; separately compare signed frozen Float64 coefficients times five original primitive plus-slopes. No new mixed5 parameter reference exists.',
            full_contract_preserved=True))
    e.require([x['support_index'] for x in support]==list(range(5)) and [len(x['local_caps']) for x in inventories]==[2,0],'All original five supports and strict local caps')
    (ROOT/NS).mkdir(exist_ok=False)
    formula=save('prospective_negative_retained_Scott_math_only_v1.json',dict(status='MATHEMATICAL_RECIPE_ONLY_NO_VECTOR_CREATED',
        fixed_point_state_hash=fixed,source_map_row=maps[0],reference_only_Wayne_map_row=maps[1],named_layout=plan['named_layout'],parameter_tensors=552,parameter_coordinates=156042224,
        source_definition='Original separately retained E557 Scott native4 weighted covector; not mixed5 gradient and not the shared sum.',
        direction_operation='d_i = IEEE754 binary64 divide(unary_minus(gScott_i), frozen_positive_normalizer). No source addition, weight reapplication, projection subtraction or step.',
        squared_norm_of_saved_source=norm,source_norm_arithmetic_allowance=allow,positive_frozen_Float64_normalizer=normalizer,
        normalizer_binary64_le_hex=struct.pack('<d',normalizer).hex(),Decimal100_sqrt_of_saved_binary64_norm2=str(root),direction_sign=-1,
        ideal_Scott_pairing_exact=str(-F(norm)/F(normalizer)),ideal_Wayne_pairing_exact=str(-F(summary['products']['cross'])/F(normalizer)),
        ideal_values_are_not_actual_rounded_direction_references=True,actual_rounded_direction_digest_unknown=True,
        no_full_direction_file_export=True,retained_span_bound_binding=scope['input_bindings'][0],**ZERO))
    reference=save('required_full_reference_before_GPU_v1.json',dict(status='DESIGNED_NOT_EXECUTED_TWO_OLD_MAP_REFERENCE',formula_binding=formula,
        ordered_reference_map_rows=maps,direction_uses_source_index_only=0,expected_read_bytes=sum(r['binding']['bytes'] for r in maps),
        required_checks=['Stream both original complete maps in canonical552 tensor/156042224 coordinate order; rawSHA, named shape/order digest, exactEOF, original opened-handle/path identities and finite slices.',
            'Compute actual rounded d=-gScott/n in bounded chunks; freeze its full named digest, stable d squared norm, gScott dot d, gWayne dot d and each source squared norm/cross with arithmetic allowances.',
            'Reconcile source norms/cross with prior E557 full scan within both arithmetic allowances. Validate selected coordinate division and product expansion independently with exact rational arithmetic.',
            'Require actual Scott self pairing resolved negative; record Wayne sign independently, never require its descent or substitute total for per-case reference. No theoretical -sqrt(norm2) substitute.',
            'GPU must reproduce exactly the admitted full rounded direction named digest. All reference file handles close before first GPU phase; on incomplete reference launch no GPU.'],
        new_gradient_exports=0,new_parameter_direction_file_exports=0,current_full_reference_executed=False,**ZERO))
    deny=set(plan['GPU_forbidden_scoring_and_old_outputs'])|{seed['array_binding']['path'],oldseed['array_binding']['path'],maps[1]['binding']['path']}
    for spec in plan['case_specs']:
        deny|={spec['scoring_only_inputs_binding']['path'],spec['native_expression_context_binding']['path']}
    deny|={b['path'] for b in captures}
    deny|={x['path'] for x in mix['future_array_bindings'] if x['path'] not in {s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']}}
    source_primal={x['fixed_primal_reference_binding']['path'] for x in plan['case_specs']};deny-=source_primal
    e.require(maps[0]['binding']['path'] not in deny,'Only retained Scott candidate material allowed at GPU; paired Wayne map CPU only')
    numerical=dict(original_response_numeric_binding=plan['response_numeric_binding'],mixed_output_numeric_rules=numeric,scientific_tolerance=0,
        own_old_parameter_adjoint='Original slope_abs+slope_rel*abs(actual stable own g dot rounded d reference), plus stable reference and explicitly recorded output-product accumulation allowances.',
        own_primitive='All4 old native and5 mixed native/physical primitive plus/minus slopes versus independent output geometry at original slope_abs+slope_rel*abs(independent primitive slope).',
        mixed_composite='Sum abs(frozen signed Float64 coefficient)*(original primitive slope_abs+slope_rel*abs(independent primitive slope)) plus explicitly recorded q/analytic-q and stable accumulation differences; per-case and joint.',
        exact_proof_projection='P_exact = sum(original exact positive lambda_i * original slack_plus_i). Keep exact P_exact and separately P_rounded using positive Float64(lambda_i). mixed_q_dot_JVP = -P_rounded within inherited primitive/q/accumulation allowances. Preserve all rounding residuals, never fill zero.',
        original_slope_abs=rules['slope_abs'],original_slope_rel=rules['slope_rel'],
        target_information_screen='Assess magnitude/sign of actual joint mixed q dot JVP and exact-proof projection against their predeclared inherited agreement scales. Tiny exact nonzero alone is not useful target response. Report unresolved if within scale; neither orientation is a finite update.',
        no_true_network_derivative_error_bound=True,no_postcapture_tolerance_fitting=True)
    design=save('minimum_retained_Scott_two_case_response_design_v1.json',dict(status='CPU_ONLY_ONE_RETAINED_CASE_MAP_RESPONSE_DESIGN',fixed_point_state_hash=fixed,
        formula_binding=formula,required_reference_binding=reference,case_inventories=inventories,case_checks=checks,five_mixed_supports=support,
        original_joint_contract_binding=plan['joint_contract_binding'],original_exact_four_column_proof_binding=e.binding(proof_path),original_four_column_registry_binding=e.binding(registry_path),
        all_AND_rows=27168,canonical_aliases=84,OR_groups=14,OR_alternatives=27360,
        minimum_measurement=dict(future_network_JVPs=2,future_parameter_VJPs=0,future_output_AD_calls=0,one_named_reuse_candidate=True,
            future_new_column_role='current_retained_Scott_native4_negative_gradient',old_four_columns_rerun=False,extra_cases=False,
            old_native_primitive_checks=4,mixed_native_physical_primitive_checks=5),numerical_contract=numerical,
        response_duties=['For each case preserve all13 original primals byte/dtype exact, all9 tangent packets, masks/stitching and live generated20-frame prefix derivatives;60x192 outputs.',
            'Retain E521 state/RNG/source construction, RK4/50/four windows, original two float32 noise draws per window and800 fields per network per case. No detached history or changed forward body.',
            'Both old native4 per-case parameter adjoints and their joint sum; both mixed5 per-case output composites and joint sum, all9 individual primitives and exact-versus-rounded old-proof new-column projections.',
            'Full own173/native,42aliases,5985physical/11970sides,1440floors,strict local protections,7OR/13680 alternatives with both signed slopes. Output/parameter novelty and saved response rank are separate.',
            'Independent fresh no-model readback and original process/Job/handle closure before admitting any new response; no quality or feasibility claim from one projected response.'],
        GPU_input_policy=dict(own_GT_free_generation_only=True,own_current_primal_reference_verification_only=True,retained_candidate_map_row=maps[0],
            paired_Wayne_map_CPU_reference_only=True,CPU_only_or_GPU_denied_paths=sorted(deny),own_old_and_new_seeds_and_GT_CPU_only=True,
            inherit_only_original_point_construction_and_GT_free_generation_material=True,install_audit_before_first_scientific_hash=True,
            exercise_actual_GPU_startup_postcheck_reads_and_all_denied_paths=True,parent_checks_CPU_only_integrities_before_after=True),
        prospective_pipeline=dict(order=['REFERENCE_CPU','Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU','independent_readback_and_cleanup'],owner_seconds=3600,
            worker_seconds=dict(REFERENCE_CPU=420,Scott_GPU=780,Scott_CPU=120,Wayne_GPU=780,Wayne_CPU=120),
            watchdog_seconds=dict(REFERENCE_CPU=450,Scott_GPU=810,Scott_CPU=150,Wayne_GPU=810,Wayne_CPU=150),independent_readback_reserve_seconds=150,cleanup_reserve_seconds=150,
            minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,
            required_clock='One original shared3600s monotonic owner, actual cross-process STOP/deadline and original process/Job/handle cleanup. Phase caps/reserves must fit remaining owner budget.',
            duration_is_bounded_resource_control_not_new_permission_request=True,resource_failure_consumes_no_case=True,automatic_retries=0),
        stop_gates=['No automatic second reuse candidate, source projection subtraction, new mixed5 VJP batch, old four-column refit, parameter point/step, optimizer update or training.',
            'If this candidate gives unresolved/no useful mixed5 response, stop this branch and assess information benefit/cost again, without automatic gradient rotation.',
            'A resolved projection only tests the old certificate. It is not full AND/OR feasibility, finite quality improvement or global/nonlinear impossibility.'],
        execution_entry_ready=False,GPU_execution_started=False,training_admitted=False,**ZERO))
    next_scope=save('next_CPU_retained_Scott_pipeline_preparation_scope_v1.json',dict(status='CPU_ONLY_IMPLEMENT_AND_PREFLIGHT_ONE_RETAINED_MAP_TWO_CASE_RESPONSE',
        input_bindings=[design,formula,reference]+inputs,source_map_row=maps[0],reference_only_Wayne_map_row=maps[1],historical_real_JVP_capture_bindings=captures,
        scope='CPU-only implement/preflight the frozen single Scott native4 source negative-divide direction, complete two-old-map reference-before-GPU adapter, both old native4 parameter adjoints and separately mixed5 five-support/per-case/joint/exact-proof projections. Preserve original E521 forward/history/noise and full protected contracts. May stream finite original coordinate prefixes and replay existing real response arrays for bounded numerical acceptance, without constructing/exporting a full normalized map or running full reference. Exercise actual GPU input startup/postcheck paths and exact denied set, shared3600s STOP/deadline and original native-resource cleanup. No model/GPU/network AD, new VJP/output AD, full direction/point, solver/coefficients/training, automatic execution or retry. Future response execution needs ready-plan and live resource admission, not another duration-permission question.',
        future_maximum_network_JVPs=2,future_parameter_VJPs=0,future_owner_seconds=3600,**ZERO))
    for b in inputs:e.check(b)
    e.require(not denied,'No array/map/model payload opened')
    save('CPU_completion_v1.json',dict(status='COMPLETE_E567_RETAINED_SCOTT_MINIMUM_RESPONSE_DESIGN',input_bindings=inputs,formula_binding=formula,
        reference_binding=reference,design_binding=design,next_scope_binding=next_scope,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        binary_open_attempts=denied,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E567_CPU_DESIGN',normalizer=normalizer,future_network_JVPs=2,future_parameter_VJPs=0,new_GPU_calls=0)))


if __name__=='__main__':main()
