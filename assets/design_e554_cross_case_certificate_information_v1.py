"""Saved JSON/source-only design for the actual cross-case four-term certificate."""
from pathlib import Path
from fractions import Fraction as F
import ast, json, os, sys, time
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS = 'logs/e554_cross_case_certificate_information_design_20261020'
PREV = 'logs/e553_three_column_necessary_obstruction_20261020'
SOURCE = 'assets/design_e554_cross_case_certificate_information_v1.py'


def save(name, value):
    e.budget()
    with (ROOT/NS/name).open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event, args):
        e.require(event not in ('subprocess.Popen', 'socket.__new__'), 'No child, network or solver')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin', '.npz', '.npy', '.tar', '.pt', '.pth'), 'Metadata/source only, no arrays or parameter maps')
    sys.addaudithook(audit)
    scope_path = PREV+'/next_CPU_cross_case_certificate_information_scope_v1.json'
    scope = e.read(scope_path); inputs = [e.binding(scope_path), e.binding(SOURCE)]+scope['input_bindings']
    plan_path = 'logs/e551_current_gradient_two_case_response_20261020/execution_plan_v1.json'
    plan = e.read(plan_path); inputs += [e.binding(plan_path), plan['physical_template_binding'], plan['joint_contract_binding'], plan['response_numeric_binding']]
    registry = e.read(scope['input_bindings'][-1]['path'])
    proof = e.read(PREV+'/exact_necessary_conjunction_obstruction_v1.json')
    contract = e.read(plan['joint_contract_binding']['path']); template = e.read(plan['physical_template_binding']['path'])
    lineage = {r['lineage']['native']: r for r in template['primitive_rows'] if 'native' in r.get('lineage', {})}
    old_plan_path = 'logs/e547_current_native3_parameter_vjp_20261020/execution_plan_v1.json'
    old_plan = e.read(old_plan_path); inputs += [e.binding(old_plan_path), old_plan['native3_seed_binding']]
    old_seed = e.read(old_plan['native3_seed_binding']['path']); inputs.append(old_seed['scalar_packet_binding'])
    old_packet = e.read(old_seed['scalar_packet_binding']['path'])
    historical_paths = ['logs/e547_current_native3_parameter_vjp_20261020/actual_outcome_v1.json',
        'logs/e547_current_native3_parameter_vjp_20261020/Wayne_GPU/GPU_worker_result_v1.json',
        'logs/e551_current_gradient_two_case_response_20261020/actual_outcome_v1.json',
        'logs/e545_current_Wayne_native3_output_cotangent_20261020/CPU_plan_v1.json']
    inputs += [e.binding(x) for x in historical_paths]
    source_paths = ['assets/native3_output_geometry_e543_v1.py', 'assets/current_native3_parameter_vjp_e546_v1.py',
        'assets/prepare_e545_current_native3_cotangent_v1.py', 'utils/rollout_objectives.py', 'assets/cpu_archive_boundary_e544_v1.py']
    inputs += [e.binding(x) for x in source_paths]
    for b in inputs: e.check(b)
    e.require(len(proof['support_rows']) == 4 and proof['column_residuals_exact'] == ['0']*3
        and registry['fixed_point_state_hash'] == contract['fixed_diagnostic_point_state_hash'] == old_seed['fixed_point_state_hash'], 'Actual exact cross-case support and same anchor')
    old_keys = {t['key'] for t in old_packet['primitive_terms']}
    new_keys = {r['metric'] for r in proof['support_rows']}
    e.require(not old_keys.intersection(new_keys) and old_seed['case_id'] == registry['cases'][1]['case_id'], 'Existing full map is Wayne-only and none of these actual four metrics')
    geometry_tree = ast.parse((ROOT/source_paths[0]).read_text('utf8'))
    compared = {n.value for node in ast.walk(geometry_tree) if isinstance(node, ast.Compare)
                for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    e.require('face_velocity' in compared and 'gesture_pose' in compared and 'face_acceleration' not in compared, 'Actual geometry helper supports pose/velocity but needs acceleration')
    parameter_source = (ROOT/source_paths[1]).read_text('utf8')
    e.require("plan['case_specs'][1]" in parameter_source and "seed['case_id'] == plan['case']['case_id']" in parameter_source,
        'Actual old parameter executor is explicitly bound to Wayne; cannot silently relabel Scott')
    (ROOT/NS).mkdir(exist_ok=False)
    cases = []; future = []; all_terms = []; case_exact = []; case_machine = []
    weights = list(map(F, proof['proof_weights_exact']))
    for ci, (entry, original, spec) in enumerate(zip(registry['cases'], contract['cases'], plan['case_specs'])):
        e.require(entry['case_id'] == original['case_id'] == spec['case_id'], 'Own case metadata')
        responses = []
        for col in entry['columns']:
            b = col['response_binding']; e.check(b); inputs.append(b); responses.append(e.read(b['path']))
        native = [{r['metric']: r for r in x['native_rows']} for x in responses]
        contexts = {r['metric']: r for r in responses[2]['current_branch_context']['native_guard_rows']}
        terms = []; exact = [F(0)]*3; machine = [F(0)]*3
        scalar_exact = F(0); scalar_machine = F(0)
        for support_index, (r, lam) in enumerate(zip(proof['support_rows'], weights)):
            if r['case_index'] != ci: continue
            key = r['metric']; ctx = contexts[key]; value = native[0][key]['value']; cap = native[0][key]['cap']; binary_weight = F(float(lam))
            e.require(all(n[key]['value'] == value and n[key]['cap'] == cap for n in native), 'All three own-case scalar references')
            e.require(ctx['current_value'] == value and ctx['original_native_cap'] == cap and F(r['constant_exact']) == F(cap)-F(value), 'Native context and exact original margin')
            primitive = lineage[key]; physical = original['physical_primitives'][primitive['index']]
            e.require(primitive['key'] == physical['key'], 'Own physical lineage, no cross-case bound transfer')
            term = dict(support_index=support_index, key=key, family=primitive['family'], physical_primitive_lineage=primitive['lineage'],
                actual_native_value=value, native_cap=cap, exact_certificate_multiplier=str(lam),
                actual_signed_Float64_scalar_coefficient=float(lam), coefficient_binary_exact=str(binary_weight), coefficient_rounding_exact=str(binary_weight-lam),
                current_metric_context=ctx, primitive_index=primitive['index'], own_physical_bounds=dict(lower_exact=physical['lower_exact'], upper_exact=physical['upper_exact']))
            if ctx['kind'] == 'native_absolute_amplitude_error':
                ids = contexts['component_mse/gesture_pose/full/'+ctx['group']]['group_indices']
                e.require(ctx['span'] == [10, 20] and ctx['current_abs_sign'] == -1 and ctx['current_amplitude'] > 0, 'Current actual Scott amplitude branch')
                term.update(group_indices=ids, mean_entries=100*len(ids),
                    native_expression='abs(sqrt(mean_all_ordered_10x10_frame_pairs_and_original_joints(norm(Log(R_i^T R_j))^2))-own_target_amplitude)',
                    output_chain='Use actual abs sign/(2*positive amplitude) times SO3 pairwise-energy transpose; include self pairs and original aa_std floor0.01.')
            else:
                frames = ctx['committed_endpoints']; ids = ctx['group_indices']; component = ctx['component']
                term.update(group_indices=ids, mean_entries=len(frames)*len(ids))
                if component == 'gesture_pose':
                    e.require(frames == [30, 40, 50] and len(ids) == 4 and ctx['stencils'] == [[30], [40], [50]], 'Three actual pose seams and four right-arm joints')
                    term.update(native_expression='mean_3frames_x4joints(sum_3vector_components(Log(R_prediction^T R_ownGT)^2))',
                        output_chain='Original principal SO3 log transpose then axis-angle map transpose and own aa_std floor; do not divide again by vector dimension3.')
                elif component == 'face_acceleration':
                    e.require(frames == list(range(2, 60)) and len(ids) == 24 and ctx['stencils'] == [[i-2, i-1, i] for i in frames], 'Actual58 acceleration stencils and24 other-face channels')
                    term.update(native_expression='v=diff(F,axis=time)/dt; acceleration=diff(v,axis=time)/dt; mean_58x24((a_prediction-a_ownGT)^2); dt=1/15',
                        output_chain='For h=2*error/(58*24), reverse second diff/dt then first diff/dt with scatter-add. Equivalently scatter +h/dt^2,-2h/dt^2,+h/dt^2 to t-2,t-1,t, then own face_std. Preserve repeated-diff evaluation order in forward, and repeated-index accumulation in transpose.',
                        helper_extension_required=True)
                else:
                    e.require(component == 'face_velocity' and frames == [i for i in range(1, 60) if i not in (30, 40, 50)]
                        and len(ids) == 27 and ctx['stencils'] == [[i-1, i] for i in frames], 'Actual56 interior velocity endpoints and27 mouth channels')
                    term.update(native_expression='mean_56x27(((F_t-F_(t-1))/dt-(GT_t-GT_(t-1))/dt)^2); dt=1/15',
                        output_chain='For h=2*error/(56*27), scatter-add -h/dt at t-1 and +h/dt at t, then own face_std; retain all56 original interior endpoints.')
            term['native_plus_slopes'] = [n[key]['plus_derivative'] for n in native]
            for j, d in enumerate(term['native_plus_slopes']):
                e.require(F(r['slack_derivatives_exact'][j]) == -F(d), 'All three actual support derivatives')
                exact[j] += lam*F(d); machine[j] += binary_weight*F(d)
            scalar_exact += lam*(F(value)-F(cap)); scalar_machine += binary_weight*(F(value)-F(cap))
            terms.append(term); all_terms.append(dict(case_index=ci, **term))
        e.require(len(terms) == 2, 'Exactly two own-case terms each')
        binary_bindings = [spec['fixed_primal_reference_binding'], spec['scoring_only_inputs_binding']]
        captures = []
        for previous in ('logs/e534_strict_common_anchor_direction00_20261020', 'logs/e538_strict_common_anchor_direction01_20261020', 'logs/e551_current_gradient_two_case_response_20261020'):
            label = 'Scott_GPU' if ci == 0 else 'Wayne_GPU'; capture_meta_path = previous+'/'+label+'/GPU_worker_result_v1.json'
            b = e.binding(capture_meta_path); inputs.append(b); result = e.read(capture_meta_path)
            e.require(result['case_id'] == entry['case_id'] and result['all13_actual_E521_arrays_exact'], 'Each actual same-case capture metadata')
            captures.append(result['raw_binding'])
        binary_bindings += captures; future += binary_bindings
        cases.append(dict(case_index=ci, case_id=entry['case_id'], seed=spec['seed'], primitive_terms=terms,
            array_bindings=binary_bindings, response_bindings=[col['response_binding'] for col in entry['columns']],
            exact_certificate_native_plus_moments=list(map(str, exact)), Float64_weight_native_plus_moments_exact=list(map(str, machine)),
            exact_case_native_violation=str(scalar_exact), Float64_case_native_violation_exact=str(scalar_machine),
            output_shape=[1, 60, 192], output_coordinates=11520))
        case_exact.append(exact); case_machine.append(machine)
    exact_total = [sum(c[j] for c in case_exact) for j in range(3)]
    machine_total = [sum(c[j] for c in case_machine) for j in range(3)]
    e.require(exact_total == [F(0)]*3 and all(any(v != 0 for v in c) for c in case_exact), 'Opposing own-case projections, exact zero only after sum')
    e.require(sum(F(c['exact_case_native_violation']) for c in cases) == -F(proof['weighted_constant_exact']) > 0, 'Actual positive joint violation')
    attribution = save('actual_four_condition_native_semantics_and_pairings_v1.json', dict(status='COMPLETE_E554_CROSS_CASE_METADATA_SEMANTICS',
        fixed_point_state_hash=registry['fixed_point_state_hash'], cases=cases,
        exact_joint_native_plus_moments=list(map(str, exact_total)), Float64_joint_native_plus_moments_exact=list(map(str, machine_total)),
        joint_zero_projection_does_not_mean_each_case_projection_zero=True, exact_certificate_multipliers_are_not_training_weights=True,
        output_arrays_or_parameter_maps_read=False))
    old_cost = e.read(historical_paths[0]); old_gpu = e.read(historical_paths[1]); jvp_cost = e.read(historical_paths[2])
    comparison = save('existing_information_and_minimum_new_measurement_v1.json', dict(status='CPU_ONLY_CURRENT_INFORMATION_ROUTE_COMPARISON',
        registry_scope='The saved current-point registry contains exactly these three measured columns for both cases; no other historical data is assumed current.',
        existing_full_gradient=dict(seed_binding=old_plan['native3_seed_binding'], old_scalar_packet_binding=old_seed['scalar_packet_binding'],
            original_case=old_seed['case_id'], original_metric_keys=sorted(old_keys), requested_four_keys=sorted(new_keys),
            overlap=sorted(old_keys & new_keys), reusable_as_new_four_term_gradient=False,
            reason='A scalar-gradient sum for three different Wayne conditions does not identify the new two Wayne native gradients or either Scott gradient.'),
        blind_catalog_direction_route=dict(new_case_JVPs_required=2, new_column_projection_unknown=True,
            latest_actual_two_case_JVP_owner_seconds=jvp_cost['owner_seconds'], old_anchor_slopes_cannot_substitute=True),
        recommended_output_stage='One CPU output-only AD call on a tuple of the two actual saved committed outputs; two weighted own-case native terms each. Independent analytic cotangents and all three existing JVPs per case before any parameter AD.',
        prospective_parameter_stage=dict(parameter_VJPs_required_if_CPU_admitted=2,
            recipe='Sequential case-specific checkpoint VJPs qScott dot YScott and qWayne dot YWayne at the identical shared552-parameter E521 point. Preserve all13 references and live20-frame prefix histories per case. Sum gradients coordinate-by-coordinate on the same shared parameter layout, not concatenate them into two parameter blocks.',
            current_old_runtime_is_Wayne_hardcoded=True, explicit_case_reference_seed_feature_scoping_required=True,
            map_bytes_each=1248337792, two_component_map_bytes=2496675584, extra_combined_map_not_required_for_streamed_review=True,
            exact_checkpoint_forward_plus_recompute_fields_per_network_per_case=1600,
            historical_one_Wayne_VJP_owner_seconds=old_cost['owner_seconds'], historical_one_Wayne_GPU_worker_seconds=old_gpu['GPU_worker_seconds'],
            historical_one_Wayne_CPU_peak_RSS_bytes=old_gpu['CPU_peak_RSS_bytes'], historical_one_Wayne_CUDA_peak_allocated_bytes=old_gpu['CUDA_peak_allocated_bytes'],
            historical_cost_not_a_current_two_case_runtime_or_memory_guarantee=True,
            required_stable_review='Each case gradient dot each of3 saved directions must match its own q dot JVP. Stable shared-coordinate sum/norm and combined3dots must account for cancellation and Float64 coordinate-add rounding. Compare sum of gradients, not sum of squared norms.',
            potential_case_gradient_cancellation=True, nonzero_output_seed_does_not_prove_nonzero_shared_parameter_gradient=True,
            actual_rounded_combined_gradient_norm_reference_required_before_any_future_direction=True,
            no_parameter_direction_automatically_generated=True, GPU_ready=False),
        no_new_direction_point_solver_or_model_calls=True))
    rules = e.read(historical_paths[3])['numeric_rules']
    design = save('two_case_native4_output_cotangent_design_v1.json', dict(status='CPU_OUTPUT_COTANGENT_DESIGN_NOT_EXECUTED',
        attribution_binding=attribution, route_comparison_binding=comparison, fixed_point_state_hash=registry['fixed_point_state_hash'], cases=cases,
        scalar_definition='F(YScott,YWayne)=sum_in_support Float64(exact_certificate_multiplier_i)*(true_own_case_native_metric_i(Ycase,GTcase)-own_native_cap_i). Case orderScott thenWayne; two terms in original support order per case. Sum the two case scalars. No multiplier renormalization.',
        no_cross_case_GT_target_cap_or_stats_reuse=True, not_an_energy_surrogate_or_training_objective=True,
        expected_joint_native_violation_exact=sum((F(c['Float64_case_native_violation_exact']) for c in cases), F(0)).__str__(),
        expected_combined_JVP_products_exact=list(map(str, machine_total)), numeric_rules=rules,
        maximum_CPU_output_autograd_calls=1, output_AD_inputs=2, total_output_coordinates=23040,
        future_array_bindings=future, metadata_only_no_binary_rehash_this_stage=True,
        required_checks=['Bind an isolated owned CPU worker, real STOP/deadline/Job/original-handle cleanup and exact allow-list before reading10 original archives; deny model/checkpoint/parameter maps and all other arrays.',
            'Verify own reference/GT/scales and39 original primal arrays per case from3 captures (78 total). Validate all9 tangent/history arrays per capture, same E521 point and exact mask/stitching.',
            'Implement missing face_acceleration branch with forward repeated differences /dt twice and independent scatter-add transpose. Keep original58x24 denominator; retain actual56x27 interior velocity entries and3x4 gesture-pose vector-norm mean.',
            'Check all4 true native values and12 independent per-term JVP products (each actual term paired with3 case tangents) before one AD call.',
            'Use one torch.autograd.grad(F,(Scott_output_leaf,Wayne_output_leaf)) on CPU only. Check all23040 cotangent coordinates against independent analytic transpose. No model instantiation or parameter graph.',
            'Check6 own-case composite JVP products and3 sums using exact binary64 coefficient-times-slope expectations. Keep exact proof zeros separate from actual Float64 residuals; inherited numerical consistency budgets are not scientific slack or true derivative error bounds.',
            'Persist exclusive output archive, full hash and independent readback of2 seeds,2 anchors and independent seeds. Preserve native scalar values versus each linear q dot Y. Do not proceed to parameter AD without completed admission and cleanup.'],
        owner_seconds=120, worker_seconds=90, host_RSS_bytes=2 << 30, automatic_retries=0,
        full_original_two_case_contract_binding=plan['joint_contract_binding'],
        future_candidate_still_requires_all_original_native_physical_floor_local_OR=True,
        current_stage_AD_calls=0, new_GPU_calls=0, new_parameter_VJPs=0, new_parameter_directions=0, new_parameter_points=0, new_solver_calls=0, optimizer_updates=0))
    save('next_CPU_two_case_native4_cotangent_scope_v1.json', dict(status='CPU_ONLY_IMPLEMENT_PREFLIGHT_AND_ONE_OUTPUT_AD_IF_READY',
        input_bindings=[design, attribution, comparison]+inputs, future_array_bindings=future,
        scope='Implement and preflight the actual two-case native4 output geometry, including face acceleration. If original archive boundaries and owned CPU lifecycle pass, allow at most one joint CPU output-only AD call on two saved output leaves and independent analytic/three-column pairings. No model/parameter AD, GPU, new map, parameter direction/point, fitted coefficient, step, solver, extra case or training. Preserve exact proof versus Float64 residuals. Stop explicitly on errors; no automatic retry.',
        maximum_CPU_output_autograd_calls=1, new_parameter_VJPs=0, new_GPU_calls=0, new_parameter_points=0, new_coefficients=0, new_solver_calls=0, optimizer_updates=0))
    for b in inputs: e.check(b)
    save('CPU_completion_v1.json', dict(status='COMPLETE_E554_CROSS_CASE_INFORMATION_DESIGN', input_bindings=inputs,
        attribution_binding=attribution, comparison_binding=comparison, cotangent_design_binding=design,
        CPU_seconds=time.monotonic()-e.BEGAN, CPU_peak_RSS_bytes=e.PEAK, binary_arrays_or_parameter_maps_read=False,
        new_AD_calls=0, new_GPU_calls=0, new_solver_calls=0, new_parameter_VJPs=0,
        new_parameter_directions=0, new_parameter_points=0, new_coefficients=0, optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E554_CPU_DESIGN', actual_cases=2, native_terms=4,
        acceleration_mean_entries=58*24, interior_velocity_mean_entries=56*27, new_GPU_calls=0, new_AD_calls=0)))


if __name__ == '__main__': main()
