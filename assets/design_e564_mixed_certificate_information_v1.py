"""Metadata-only minimum-information design for the mixed five-row obstruction."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e564_mixed_certificate_information_design_20261020'
PREV='logs/e563_four_column_necessary_obstruction_20261020'
SOURCE='assets/design_e564_mixed_certificate_information_v1.py'
RUN='logs/e561_shared_gradient_two_case_response_20261020'


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No child, network or solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.pt','.pth','.tar'),'Only saved JSON/source, no arrays or maps')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_cross_case_certificate_information_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    plan=e.read(RUN+'/execution_plan_v1.json');inputs += [e.binding(RUN+'/execution_plan_v1.json'),plan['response_numeric_binding'],plan['physical_template_binding']]
    proof=e.read(PREV+'/exact_necessary_conjunction_obstruction_v1.json');semantics=e.read(PREV+'/actual_five_condition_semantics_and_rounding_v1.json')
    registry=e.read(RUN+'/saved_four_column_two_case_response_registry_v1.json');contract=e.read(plan['joint_contract_binding']['path']);template=e.read(plan['physical_template_binding']['path'])
    lineage={r['lineage']['native']:r for r in template['primitive_rows'] if 'native' in r['lineage']}
    physical_by_key={r['key']:r for r in template['primitive_rows']}
    old3_plan=e.read('logs/e547_current_native3_parameter_vjp_20261020/execution_plan_v1.json')
    old3_seed=e.read(old3_plan['native3_seed_binding']['path']);old3_packet=e.read(old3_seed['scalar_packet_binding']['path'])
    old4_plan=e.read('logs/e557_two_case_native4_parameter_vjp_20261020/execution_plan_v1.json')
    old4_seed=e.read(old4_plan['native4_seed_binding']['path']);old4_design=e.read(old4_seed['design_binding']['path'])
    inputs += [e.binding('logs/e547_current_native3_parameter_vjp_20261020/execution_plan_v1.json'),old3_plan['native3_seed_binding'],old3_seed['scalar_packet_binding'],
        e.binding('logs/e557_two_case_native4_parameter_vjp_20261020/execution_plan_v1.json'),old4_plan['native4_seed_binding'],old4_seed['design_binding']]
    sources=['assets/cross_case_output_geometry_e555_v1.py','utils/rollout_objectives.py','assets/saved_direction_protection_e383_v2.py',
        'assets/current_point_response_e474_v1.py','assets/execute_e555_two_case_native4_cotangent_v1.py']
    inputs += [e.binding(x) for x in sources]
    costs=[]
    for path in ('logs/e557_two_case_native4_parameter_vjp_20261020/actual_outcome_v1.json',RUN+'/actual_outcome_v1.json'):
        inputs.append(e.binding(path));costs.append(e.read(path))
    for b in inputs:e.check(b)
    e.require(len(proof['support_rows'])==5 and proof['column_residuals_exact']==['0']*4 and F(proof['weighted_constant_exact'])<0,'Original exact five-row four-column obstruction')
    e.require(registry['fixed_point_state_hash']==old3_seed['fixed_point_state_hash']==old4_seed['fixed_point_state_hash']==contract['fixed_diagnostic_point_state_hash'],'Named seeds and both cases share E521')
    e.require(all(scope[k]==0 for k in ('new_solver_calls','new_GPU_calls','new_AD_calls','new_coefficients','new_parameter_directions','new_parameter_points','optimizer_updates')),'CPU design scope only')
    (ROOT/NS).mkdir(exist_ok=False)
    cases=[];future=[];exact_case=[];machine_case=[];all_terms=[]
    for ci,(entry,case,spec) in enumerate(zip(registry['cases'],contract['cases'],plan['case_specs'])):
        responses=[]
        for col in entry['columns']:
            e.check(col['response_binding']);inputs.append(col['response_binding']);responses.append(e.read(col['response_binding']['path']))
        e.require(len(responses)==4 and entry['case_id']==case['case_id']==spec['case_id'],'Own case four actual columns')
        native=[{r['metric']:r for r in x['native_rows']} for x in responses]
        context={r['metric']:r for r in responses[3]['current_branch_context']['native_guard_rows']}
        exact=[F(0)]*4;machine=[F(0)]*4;scalar=F(0);scalar64=F(0);terms=[]
        for si,(row,w) in enumerate(zip(proof['support_rows'],proof['proof_weights_exact'])):
            if row['case_index']!=ci:continue
            lam=F(w);sign=1;key=row.get('metric',row.get('primitive_key'));extra={}
            if row['kind']=='native':
                rr=[n[key] for n in native];value=rr[0]['value'];bound=rr[0]['cap'];ctx=context[key]
                e.require(all(r['value']==value and r['cap']==bound for r in rr) and ctx['current_value']==value and ctx['original_native_cap']==bound,'Own original native scalar and cap')
                slopes=[r['plus_derivative'] for r in rr]
                if ctx['kind']=='native_absolute_amplitude_error':
                    primitive=lineage[key];ids=context['component_mse/gesture_pose/full/'+ctx['group']]['group_indices'];start,stop=ctx['span']
                    e.require(ctx['amplitude_kind']=='gesture_pairwise_rms_radians' and ctx['current_amplitude']>0 and ctx['current_abs_sign'] in (-1,1),'Actual positive gesture amplitude branch')
                    family='amplitude_energy';extra=dict(group_indices=ids,mean_entries=(stop-start)**2*len(ids),physical_primitive_lineage=primitive['lineage'],
                        forward_definition='abs(sqrt(mean_all_ordered_frame_pairs_and_original_joints(norm(Log(R_i.T R_j))^2))-own_target_amplitude)',
                        transpose_definition='Original pairwise SO3 Log/rotation/axis-angle transpose times current_abs_sign/(2*positive_amplitude); include self pairs and aa_std clamp0.01; no extra division3.')
                elif ctx['kind']=='native_absolute_face_extreme_error':
                    branch=row['current_branch'];e.require(ctx['extreme']=='max' and branch['unique_active'] and not branch['at_abs_kink'] and branch['abs_sign']==1
                        and branch['active_cells']==[dict(frame=9,channel_index=43)],'Recorded unique Scott max cell and absolute branch')
                    active=physical_by_key['raw_face/9/43'];family='native_face_extreme'
                    extra=dict(active_branch=branch,active_raw_coordinate_lineage=active['lineage'],group_indices=ctx['group_indices'],mean_entries=1,
                        forward_definition='abs(max over all60 frames and27 own mouth_jaw raw channels minus own target_extreme); recompute unique active cell, do not replace max by a preselected scalar.',
                        transpose_definition='Current abs_sign times one active raw face coordinate, then own positive face_std; stop on ties, kink or changed active cell.')
                else:
                    e.require(ctx['kind']=='native_component_MSE' and ctx['component']=='gesture_jerk','Exact new jerk component')
                    endpoints=[i for i in range(3,60) if i not in (30,31,32,40,41,42,50,51,52)];ids=ctx['group_indices']
                    e.require(ctx['committed_endpoints']==endpoints and len(endpoints)==48 and len(ids)==18 and ctx['stencils']==[[i-3,i-2,i-1,i] for i in endpoints],'Actual48 interior four-frame jerk stencils and18 left-finger joints')
                    family='MSE';extra=dict(group_indices=ids,mean_entries=864,physical_primitive_lineage=lineage[key]['lineage'],
                        forward_definition='v_t=Log(R_(t-1).T R_t)/dt; a=diff(v)/dt; j=diff(a)/dt; mean_48x18(sum_3vector_components((j_pred-j_ownGT)^2)); dt=1/15.',
                        transpose_definition='Start2*error/(48*18), scatter-add reverse both diff/dt operations, divide velocity adjoint by dt, then original adjacent SO3 Log/rotation/axis-angle transpose and own clamped aa_std. Never use third differences of normalized axis angles or divide mean by3.')
                reference_exact=F(bound);ctx=dict(ctx)
            else:
                e.require(row['kind']=='physical' and row['original_side_index']%2==1,'Original lower physical side')
                i=row['primitive_index'];pr=case['physical_primitives'][i];rr=[r['primitive_rows'][i] for r in responses]
                e.require(pr['key']==key=='raw_face/14/30' and all(r['key']==key and r['value']==rr[0]['value'] for r in rr),'Own original raw coordinate')
                reference_exact=F(Decimal(pr['lower_exact']));bound=float(reference_exact);value=rr[0]['value'];sign=-1;slopes=[r['plus_derivative'] for r in rr]
                e.require(F(bound)==reference_exact,'Original actual physical bound exactly representable in Float64')
                original=physical_by_key[key];family='raw_face';ctx=dict(kind='original_raw_face_lower_bound',frame=14,channel_index=30,channel_name=original['lineage']['channel_name'])
                extra=dict(physical_primitive_lineage=original['lineage'],mean_entries=1,template_bound_not_the_current_case_bound=original['lower_exact'],
                    forward_definition='Raw F[14,30] from own output/stats; mixed violation term is lambda*(actual_original_lower-F[14,30]).',
                    transpose_definition='Signed coefficient is NEGATIVE Float64(lambda); raw coordinate derivative then own positive face_std. Use actual current-case lower, never template effective lower.')
                e.require(F(Decimal(original['lower_exact']))!=reference_exact,'Explicitly retain actual current lower distinct from template lineage bound')
            e.require(F(row['constant_exact'])==sign*(reference_exact-F(value)),'Mixed native/physical original margin and orientation')
            coefficient=sign*float(lam);coef=F(coefficient);true_coef=sign*lam
            for j,d in enumerate(slopes):
                e.require(F(row['slack_derivatives_exact'][j])==-sign*F(d),'All four mixed signed source responses')
                exact[j]+=true_coef*F(d);machine[j]+=coef*F(d)
            scalar+=true_coef*(F(value)-reference_exact);scalar64+=coef*(F(value)-reference_exact)
            term=dict(support_index=si,key=key,kind=row['kind'],family=family,actual_value=value,reference_cap=bound,reference_cap_exact=str(reference_exact),
                bound_sense='upper' if sign==1 else 'lower',exact_certificate_multiplier=w,scalar_orientation=sign,
                actual_signed_Float64_scalar_coefficient=coefficient,coefficient_binary_exact=str(coef),coefficient_rounding_exact=str(coef-true_coef),
                current_metric_context=ctx,primitive_plus_slopes=slopes,**extra)
            terms.append(term);all_terms.append(dict(case_index=ci,**term))
        captures=[]
        for ns in ('logs/e534_strict_common_anchor_direction00_20261020','logs/e538_strict_common_anchor_direction01_20261020','logs/e551_current_gradient_two_case_response_20261020',RUN):
            path=ns+'/'+('Scott' if ci==0 else 'Wayne')+'_GPU/GPU_worker_result_v1.json';inputs.append(e.binding(path));gpu=e.read(path)
            e.require(gpu['case_id']==entry['case_id'] and gpu['temporary_point_hash']==registry['fixed_point_state_hash'] and gpu['all13_actual_E521_arrays_exact'],'Own actual capture metadata')
            captures.append(gpu['raw_binding'])
        arrays=[spec['fixed_primal_reference_binding'],spec['scoring_only_inputs_binding']]+captures;future+=arrays
        cases.append(dict(case_index=ci,case_id=entry['case_id'],seed=spec['seed'],primitive_terms=terms,output_shape=[1,60,192],output_coordinates=11520,
            response_bindings=[c['response_binding'] for c in entry['columns']],future_array_bindings=arrays,
            exact_case_violation=str(scalar),Float64_case_violation_exact=str(scalar64),exact_case_four_JVP_moments=list(map(str,exact)),Float64_case_four_JVP_moments_exact=list(map(str,machine))))
        exact_case.append(exact);machine_case.append(machine)
    exact_total=[sum((x[j] for x in exact_case),F(0)) for j in range(4)];machine_total=[sum((x[j] for x in machine_case),F(0)) for j in range(4)]
    e.require([len(c['primitive_terms']) for c in cases]==[2,3] and exact_total==[F(0)]*4
        and machine_total==[-F(x) for x in semantics['Float64_weight_column_residuals_exact']],'Five mixed terms, exact cancellation and inherited Float64 residuals')
    e.require(sum((F(c['exact_case_violation']) for c in cases),F(0))==-F(proof['weighted_constant_exact'])>0
        and sum((F(c['Float64_case_violation_exact']) for c in cases),F(0))==-F(semantics['Float64_weighted_slack_exact']),'Original exact and Float64 joint violation preserved')
    attribution=save('mixed_five_condition_semantics_and_four_column_pairings_v1.json',dict(status='COMPLETE_E564_METADATA_ONLY_MIXED_INFORMATION',fixed_point_state_hash=registry['fixed_point_state_hash'],
        cases=cases,exact_joint_four_JVP_moments=list(map(str,exact_total)),Float64_joint_four_JVP_moments_exact=list(map(str,machine_total)),
        exact_proof_weights_are_not_parameter_coefficients_or_training_weights=True,actual_new_cotangents_not_generated=True))
    old_scott=old4_design['cases'][0]['primitive_terms'];e.require(all(t['family']=='amplitude_energy' or t['current_metric_context'].get('component')=='gesture_pose' for t in old_scott),'Named admitted old Scott seed has only gesture terms')
    face=next(t for t in all_terms if t['family']=='native_face_extreme');e.require(face['actual_signed_Float64_scalar_coefficient']>0,'New max branch has positive nonzero multiplier')
    witness=save('prospective_output_support_novelty_witness_v1.json',dict(status='SYMBOLIC_OUTPUT_SUPPORT_WITNESS_NOT_PARAMETER_ADMISSION',
        named_existing_seed_basis=[dict(case='Scott',seed_binding=old4_plan['native4_seed_binding']),dict(case='Wayne',seed_binding=old4_plan['native4_seed_binding']),dict(case='Wayne',seed_binding=old3_plan['native3_seed_binding'])],
        witness_case=cases[0]['case_id'],frame=9,raw_face_channel=43,channel_name='mouthSmileLeft',output_feature_index=184,flattened_case_coordinate=1912,
        old_Scott_functional_has_no_face_dependency=True,Wayne_only_seed_blocks_are_zero_on_Scott_by_definition=True,
        new_analytic_real_derivative='Float64(lambda_Scott_max)*own_positive_face_std[43] at unique active cell; other new Scott term is gesture-only.',
        positive_face_std_required_by_original_physical_contract=True,old_template_scale_not_assumed_own_case_scale=True,
        future_required_actual_checks=['Read own frozen stats; recheck active cell/max gap/abs branch.', 'Verify actual admitted old Scott saved q is zero at every face coordinate.',
            'Compare new AD and independent q at1912 with signed coefficient times own scale; record actual nonzero Float64 value and original numeric limit.'],
        actual_new_output_covector_NOT_evaluated=True,new_shared_parameter_gradient_may_still_vanish_or_cancel=True,
        output_space_novelty_does_not_imply_parameter_space_novelty_or_quality=True))
    old_keys=[t['key'] for c in old4_design['cases'] for t in c['primitive_terms']]+[t['key'] for t in old3_packet['primitive_terms']]
    future.append(old4_seed['array_binding']);future=list({b['path']:b for b in future}.values());e.require(len(future)==13,'Exact13 future archives; none opened in design')
    source=(ROOT/sources[0]).read_text('utf8');tree=ast.parse(source)
    strings={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
    e.require('gesture_jerk' not in strings and 'native_face_extreme' not in strings and 'raw_face' not in strings,'Existing scalar/transpose helper needs three explicit extensions')
    comparison=save('existing_information_costs_and_stop_gates_v1.json',dict(status='CPU_ONLY_INFORMATION_VALUE_AND_COST_REVIEW',
        named_existing_functional_keys=old_keys,new_functional_keys=[t['key'] for t in all_terms],overlap=sorted(set(old_keys)&{t['key'] for t in all_terms}),
        no_old_full_gradient_relabeling=True,no_other_historical_point_assumed_current=True,
        output_witness_binding=witness,recommended_next='CPU-only mixed output scalar/independent transpose and at most one two-leaf output AD, using existing four JVPs to gate any later parameter-information proposal.',
        prior_two_case_parameter_VJP_owner_seconds=costs[0]['owner_seconds'],prior_full_reference_and_two_JVP_owner_seconds=costs[1]['owner_seconds'],
        prior_combined_owner_minutes=(costs[0]['owner_seconds']+costs[1]['owner_seconds'])/60,
        history_is_not_future_time_or_resource_guarantee=True,new_parameter_VJPs_if_later_justified=2,new_raw_map_bytes_if_later_justified=2496675584,
        current_or_next_GPU_authorized=False,current_or_next_parameter_AD_authorized=False,
        alternatives=[dict(route='Refit the same four columns',decision='STOP',reason='Exact necessary-AND obstruction already excludes that saved affine model.'),
            dict(route='Immediate blind new JVP or VJP batch',decision='DEFER',reason='Missing geometry/support/sign checks and output novelty gate can be resolved on CPU first.'),
            dict(route='Finite nonlinear point now',decision='DEFER',reason='No frozen point/step or branch-stability/error certificate exists; neither feasibility nor impossibility follows from saved affine obstruction.')],
        stop_gates=['Wrong own bound, sign, stencil, branch, value or old-array provenance: stop before output AD.',
            'Actual output novelty witness/coordinate agreement/four-column pairings fail: retain failure and stop; no retry or GPU.',
            'CPU output admission alone never starts parameter VJPs. First assess benefit/cost and stop if no useful unresolved parameter question.',
            'Any future shared parameter norm may vanish or cancel; no new direction without full stable same-point admission. No automatic next gradient batch.']))
    design=save('two_case_mixed5_output_cotangent_design_v1.json',dict(status='CPU_ONLY_MIXED_OUTPUT_DESIGN_NOT_EXECUTED',fixed_point_state_hash=registry['fixed_point_state_hash'],
        attribution_binding=attribution,witness_binding=witness,cost_and_stop_binding=comparison,cases=cases,
        scalar_definition='F=sum upper-native Float64(lambda)*(true_own_metric-own_cap) + Float64(lambda_lower)*(actual_own_lower-own_raw_face_coordinate). Scott2 terms then Wayne3 terms in original support order; no renormalization.',
        expected_joint_violation_exact=str(sum((F(c['Float64_case_violation_exact']) for c in cases),F(0))),expected_combined_four_JVP_products_exact=list(map(str,machine_total)),
        maximum_CPU_output_autograd_calls=1,output_AD_inputs=2,total_output_coordinates=23040,future_array_bindings=future,
        required_helper_extensions=['gesture_jerk: exact original angular temporal chain and independent overlapping scatter transpose; 48x18 vector-norm mean.',
            'native_face_extreme: full own max/target/abs branch plus unique-active transpose; do not hard-select without rechecking max.',
            'raw_face: direct own raw-coordinate scalar/transpose, actual current-case bound and negative signed multiplier for lower side.',
            'Per-case independent primitive arrays have lengths2 and3. Existing hardcoded two-native or three-native checks cannot be reused unchanged.'],
        required_checks=['Actual isolated CPU allow-list13 original archives; deny all model/checkpoint/parameter maps and unrelated arrays; native original120s-worker/180s-owner STOP/deadline/cleanup preflight.',
            'Verify104 original primal arrays across8 captures and both own13-array references; validate72 tangent arrays, masks/full20-frame prefix/stitching.',
            'Recompute all5 original scalar values and20 individual term/JVP products before one output AD. Preserve original slope/value rules and exact versus Float64 moments.',
            'One torch.autograd.grad(F,(Scott_leaf,Wayne_leaf)) on CPU; compare23040 coordinates to independent transpose. Never instantiate model or parameter graph.',
            'Verify8 own-case and4 joint JVP products using saved four directions; positive joint violation is not linear q dot Y.',
            'Check actual output-support witness against admitted old Scott q and own stats; output novelty never implies new parameter information.',
            'Exclusive archive, full hashes and independent no-Torch readback; all original resources closed before admitting output seeds. No parameter AD/GPU automatically.'],
        numerical_contract_binding=plan['response_numeric_binding'],output_coordinate_abs=1e-10,output_coordinate_rel=1e-8,
        full_original_two_case_contract_binding=plan['joint_contract_binding'],all_AND_rows=27168,canonical_aliases=84,OR_groups=14,OR_alternatives=27360,
        owner_seconds=180,worker_seconds=120,worker_watchdog_seconds=150,independent_readback_reserve_seconds=20,cleanup_reserve_seconds=10,host_RSS_bytes=2<<30,
        automatic_retries=0,new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    next_scope=save('next_CPU_mixed5_output_preparation_scope_v1.json',dict(status='CPU_ONLY_IMPLEMENT_PREFLIGHT_AND_AT_MOST_ONE_OUTPUT_AD_IF_ALL_GATES_PASS',
        input_bindings=[design,attribution,witness,comparison]+inputs,future_array_bindings=future,
        scope='Implement the frozen two-case mixed5 scalar and independent transpose, including angular jerk, unique max and actual raw-face lower side. CPU-only original-archive/provenance/numeric/novelty and owned lifecycle preflight must pass before at most one joint output-only AD on two saved leaves and independent no-Torch readback. Variable2/3 term counts; all20 individual/8 own/4 joint historical pairings and output support witness. No model/parameter AD, GPU, parameter map/direction/point, coefficient fitting, step, solver, training, new case, retry or automatic gradient batch. After output admission only CPU benefit/cost review may be proposed.',
        maximum_CPU_output_autograd_calls=1,new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E564_MIXED_CONDITION_MINIMUM_INFORMATION_DESIGN',input_bindings=inputs,
        attribution_binding=attribution,witness_binding=witness,comparison_binding=comparison,design_binding=design,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,arrays_or_parameter_maps_read=False,
        new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E564_CPU_DESIGN',mixed_terms=5,own_term_counts=[2,3],future_archives=13,new_GPU_calls=0,new_AD_calls=0)))


if __name__=='__main__':main()
