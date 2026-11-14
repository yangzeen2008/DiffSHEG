"""Attribute the saved obstruction and design a current-certificate information probe."""
from pathlib import Path
from fractions import Fraction as F
import json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e542_current_certificate_information_design_20261020'
PREV='logs/e541_two_column_necessary_obstruction_20261020'
SOURCE='assets/design_e542_current_certificate_information_v1.py'


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    scope_path=PREV+'/next_CPU_obstruction_attribution_and_information_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    for b in inputs:e.check(b)
    plan=e.read('logs/e538_strict_common_anchor_direction01_20261020/execution_plan_v1.json')
    for key in ('direction_catalog_binding','physical_template_binding','joint_contract_binding','response_numeric_binding'):
        e.check(plan[key]);inputs.append(plan[key])
    readback=e.read(scope['input_bindings'][1]['path']);proof=e.read(scope['input_bindings'][3]['path'])
    new_binding=e.binding('logs/e538_strict_common_anchor_direction01_20261020/Wayne_CPU/case173_and5985_directional_response_v1.json')
    e.check(new_binding);inputs.append(new_binding);new=e.read(new_binding['path'])
    old_binding=e.binding('logs/e534_strict_common_anchor_direction00_20261020/Wayne_CPU/case173_and5985_directional_response_v1.json')
    e.check(old_binding);inputs.append(old_binding);old=e.read(old_binding['path'])
    catalog=e.read(plan['direction_catalog_binding']['path']);template=e.read(plan['physical_template_binding']['path'])
    joint=e.read(plan['joint_contract_binding']['path']);case=joint['cases'][1]
    e.require(new['case_id']==old['case_id']==case['case_id'] and len(proof['support_rows'])==3,'Exact current Wayne three-condition obstruction')
    context={r['metric']:r for r in new['current_branch_context']['native_guard_rows']}
    native=[{r['metric']:r for r in d['native_rows']} for d in (old,new)]
    primitive_by_native={r['lineage']['native']:r for r in template['primitive_rows'] if 'native' in r.get('lineage',{})}
    history_binding=e.binding('logs/e414_clock35_repair_20261018/actual_execution_summary_20261018_v1.json')
    e.check(history_binding);inputs.append(history_binding);history=e.read(history_binding['path'])
    cost_binding=e.binding('logs/e538_strict_common_anchor_direction01_20261020/actual_outcome_v1.json')
    e.check(cost_binding);inputs.append(cost_binding);cost=e.read(cost_binding['path'])
    code=['assets/composite_output_geometry_e412_v1.py','assets/probe_e414_composite22_vjp_v1.py',
        'assets/common_anchor_direction01_e537_v1.py','assets/fixed_triplet_state_e524_v1.py','utils/rollout_objectives.py']
    inputs += [e.binding(x) for x in code]
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No design subprocess, solver or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.tar','.pt','.pth'),'Metadata/JSON only; no AD or model data')
    sys.addaudithook(audit)
    (ROOT/NS).mkdir(exist_ok=False)
    terms=[];exact_moments=[F(0),F(0)];machine_moments=[F(0),F(0)];violation=F(0)
    for row,weight in zip(proof['support_rows'],proof['proof_weights_exact']):
        key=row['metric'];lam=F(weight);serialized=float(lam);machine=F(serialized);ctx=context[key]
        lineage=primitive_by_native[key];index=lineage['index'];physical=case['physical_primitives'][index]
        e.require(physical['key']==lineage['key'] and native[0][key]['value']==native[1][key]['value'],'Semantic identity from old topology only; current values and bounds from Wayne')
        r=native[1][key];violation += lam*(F(r['value'])-F(r['cap']))
        entry=dict(metric=key,primitive_index=index,primitive_key=physical['key'],actual_value=r['value'],own_Wayne_cap=r['cap'],
            exact_deficit=str(F(r['value'])-F(r['cap'])),certificate_weight_exact=weight,serialized_Float64_weight=serialized,
            serialized_weight_exact=str(machine),weight_rounding_exact=str(machine-lam),current_metric_context=ctx,
            current_physical_value=new['primitive_rows'][index]['value'],current_physical_bounds=dict(lower_exact=physical['lower_exact'],upper_exact=physical['upper_exact']),
            native_plus_slopes=[native[i][key]['plus_derivative'] for i in (0,1)],
            current_slack_plus_slopes=[-native[i][key]['plus_derivative'] for i in (0,1)])
        if ctx['kind']=='native_absolute_amplitude_error':
            e.require(ctx['current_abs_sign']==-1 and ctx['current_amplitude']<ctx['target_amplitude'],'Both observed arm amplitudes too low, not a generic jitter diagnosis')
            entry.update(observed_issue='AMPLITUDE_BELOW_OWN_TARGET',amplitude=ctx['current_amplitude'],target_amplitude=ctx['target_amplitude'],
                minimum_allowed_amplitude_from_native_cap=ctx['target_amplitude']-r['cap'],
                output_cotangent_chain_rule='weight * current_abs_sign/(2*current_amplitude) * d(amplitude_energy)/dY; record Float64 evaluation order and chain rounding.')
        else:
            e.require(ctx['component']=='face_velocity' and ctx['committed_endpoints']==[30,40,50]
                and ctx['stencils']==[[29,30],[39,40],[49,50]],'Original seam face velocity definition')
            entry.update(observed_issue='SEAM_FACE_VELOCITY_MSE_ABOVE_OWN_CAP',dt_seconds=1/15,
                output_cotangent_chain_rule='Physical face first differences /dt at exact three original stencils; transpose adds right endpoint and subtracts left endpoint, then multiply original face_std. Average all original25 channels and3 stencils.')
        for j in (0,1):
            derivative=F(native[j][key]['plus_derivative']);exact_moments[j]+=lam*derivative;machine_moments[j]+=machine*derivative
        terms.append(entry)
    e.require(exact_moments==[F(0),F(0)] and violation==-F(proof['weighted_constant_exact'])>0,'Exact certificate violation positive and current2 projections zero')
    attribution=save('three_condition_semantics_and_rounding_v1.json',dict(status='COMPLETE_E542_CURRENT_OBSTRUCTION_SEMANTICS',
        case_id=case['case_id'],fixed_point_state_hash=joint['fixed_diagnostic_point_state_hash'],terms=terms,
        exact_certificate_violation=str(violation),exact_weighted_native_plus_moments=list(map(str,exact_moments)),
        serialized_weight_native_plus_moments_exact=list(map(str,machine_moments)),
        serialized_weight_moments_must_not_be_zero_filled=True,
        certificate_multipliers_are_algebraic_not_quality_loss_hyperparameters=True,
        observed_local_tradeoff_not_proven_architecture_or_optimizer_root_cause=True))
    next_existing=next(d for d in catalog['directions'] if d['index'] not in (0,1))
    routes=save('next_information_routes_and_measured_costs_v1.json',dict(status='CPU_ONLY_ROUTE_COMPARISON_NOT_GPU_AUTHORITY',
        existing_direction_route=dict(next_by_original_order=next_existing['index'],metadata=next_existing,
            proposal='Two same-E521 JVPs, Scott and Wayne. No new parameter vector.',
            latest_actual_two_case_JVP_owner_seconds=cost['owner_seconds'],latest_actual_calls_per_network=1600,
            current_certificate_projection_unknown=True,old_anchor_projection_cannot_substitute_current=True,
            any_nonzero_new_certificate_entry_does_not_prove_all_conditions_feasible=True),
        current_certificate_route=dict(proposal='First CPU prepare one native3 certificate output scalar/cotangent at exact saved Wayne E521. A later separately prepared GPU task may obtain one full-history parameter VJP map of that fixed output seed.',
            old_E346_VJP_GPU_parent_seconds=history['GPU_parent_seconds'],old_E346_VJP_CPU_review_seconds=history['CPU_review_seconds'],
            old_actual_calls_per_network=history['actual_field_calls_per_network'],old_actual_GPU_peak_allocated_bytes=history['CUDA_peak_allocated_bytes'],
            historical_CPU_map_read_bytes=history['CPU_full_read_bytes'],historical_old_direction_dot_count=history['actual_adjoint_checks'],
            historical_cost_not_current_E521_Wayne_runtime_prediction=True,
            proposed_actual_checkpoint_forward_and_recompute_calls_per_network=1600,
            proposed_ordinary_forward_replaced_by_byte_exact_bound_saved_E521_reference=True,
            proposed_current_direction_dot_checks=2,expected_one_raw_map_bytes=1248337792,
            proposed_streaming_three_maps_bytes=3*1248337792,CPU_stream_cost_not_yet_measured=True,
            full_parameter_gradient_may_be_zero_or_numerically_unresolved=True,new_direction_not_automatically_created=True),
        recommendation='Prepare current-certificate output cotangent on CPU first. Defer both GPU routes until this check establishes coherent native3 scalar, independent analytic adjoint and both current JVP pairings. Do not blindly expand existing columns.',
        reason='Directly tests the present three-condition obstruction in full parameter information; existing direction2 has no demonstrated current projection. Nonzero output cotangent does not guarantee nonzero parameter gradient or joint feasibility.',
        no_runtime_guarantee_or_new_GPU_execution=True))
    future_arrays=[plan['case_specs'][1]['fixed_primal_reference_binding'],plan['case_specs'][1]['scoring_only_inputs_binding']]
    for previous in ('logs/e534_strict_common_anchor_direction00_20261020','logs/e538_strict_common_anchor_direction01_20261020'):
        future_arrays.append(e.read(previous+'/Wayne_GPU/GPU_worker_result_v1.json')['raw_binding'])
    design=save('current_Wayne_native3_output_cotangent_preparation_design_v1.json',dict(status='CPU_ONLY_OUTPUT_SCALAR_COTANGENT_DESIGN_NOT_EXECUTED',
        attribution_binding=attribution,route_comparison_binding=routes,case_id=case['case_id'],fixed_point_state_hash=joint['fixed_diagnostic_point_state_hash'],
        scalar_definition='F_native(Y)=sum_i serialized_Float64_weight_i*(native_metric_i(Y,own_Wayne_GT)-own_Wayne_cap_i), exactly the three fixed certificate metrics. No energy surrogate evaluated away from the fixed point.',
        terms=terms,abstract_descent_sign='A future negative parameter gradient would increase certificate slack if its actual norm is nonzero; do not create it or infer this from metadata.',
        proposed_GPU_seed_only_if_CPU_preparation_passes='q=dF_native/dY at the byte-exact saved E521 Wayne committed output; detached Float64 seed, no GT in generation features. GPU VJP differentiates q dot Y only at the identical parameter/output anchor, not a new nonlinear loss away from it.',
        current_two_JVP_expectations_exact=list(map(str,machine_moments)),exact_certificate_zero_moments=list(map(str,exact_moments)),
        exact_and_serialized_multiplier_rounding_kept_separate=True,
        required_CPU_checks=['Verify own Wayne GT/scales and byte-exact13-array reference and both complete current JVP captures; old E346/E470 outputs are not accepted.',
            'Evaluate true native3 scalar with original amplitude RMS/abs branch and face-velocity seam definitions; original caps remain constants, no hyperparameter refit.',
            'Extend existing independent SO3 output-adjoint helper to actual face_velocity using original dt and exact stencils; existing E412 helper currently handles face_reconstruction but not face_velocity and must not silently substitute it.',
            'One real CPU output-autograd call over11520 saved output coordinates, with independent analytic output cotangent; no model, parameter or CUDA AD.',
            'For each of3 terms and the Float64 composite, dot independent/AD cotangents with both saved same-anchor tangents. Match actual native response expressions at original numeric limits; keep exact multiplier residual, Float64 coefficient rounding and analytic-vs-AD differences separate.',
            'Freeze scalar and seed bytes plus resource/stop boundaries before preparing any actual parameter VJP. No new map, direction, parameter point, solve or GPU in the CPU preparation.'],
        future_array_bindings=future_arrays,array_bytes_not_opened_or_rehashed_this_metadata_stage=True,
        numerical_rules_binding=plan['response_numeric_binding'],original_complete_two_case_contract_binding=plan['joint_contract_binding'],
        future_full_protection='Any later direction/finite candidate still requires every original Scott and Wayne native, physical, floor, local and OR obligation; breaking this certificate alone is insufficient.',
        automatic_GPU_execution=False,new_CPU_output_AD_calls_this_stage=0,new_parameter_VJPs=0,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    save('next_CPU_current_Wayne_native3_cotangent_preparation_scope_v1.json',dict(status='CPU_ONLY_ONE_CURRENT_NATIVE3_OUTPUT_COTANGENT_PREPARATION',
        input_bindings=[design,attribution,routes]+inputs,future_array_bindings=future_arrays,
        scope='Implement and verify the frozen native3 current-Wayne output scalar/cotangent using actual saved E521 primal, own scoring GT and both current JVPs. Permit at most one real CPU output-only autograd call plus independent analytic SO3/face velocity derivatives and both-direction pairings. No model/parameter AD, GPU, full parameter map, new direction, coefficient fitting, parameter point, solver, other case or training. Stop with explicit numerical/input failures, do not change scientific caps or limits.',
        maximum_CPU_output_autograd_calls=1,new_parameter_VJPs=0,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_GPU_execution=False))
    lines=['# E542：三条件矛盾的语义与下一信息选择', '',
        '**建议先在CPU准备当前Wayne三条件组合的真实输出余切，再决定参数回传；暂不盲目追加旧方向。** 本轮只做语义/字节配方/成本设计，无AD、GPU、求解器或新参数方向。', '',
        '| 当前矛盾条件 | 实际问题 | 方向0正向余量导数 | 方向1正向余量导数 |', '|---|---|---:|---:|']
    for r in terms:lines.append('| {} | {} | {:.12g} | {:.12g} |'.format(r['metric'],r['observed_issue'],*r['current_slack_plus_slopes']))
    lines += ['', '右臂末段幅度实际0.0712238705104、目标0.164483861067；整段实际0.116254742311、目标0.351897698843，均偏低。方向0对末段与整段的作用相反；方向1的幅度与面部接缝速度之间存在取舍。这是当前局部响应描述，不是整个网络结构或优化器的已证根因。', '',
        '面部项严格是other_face在相对端点30/40/50的速度MSE，对应29→30、39→40、49→50，dt=1/15；不能替换成位置重建误差。已有E412输出余切助手尚不支持这一face_velocity分支，下一CPU实现必须显式补齐其差分转置，并与原真实指标核对。', '',
        '证明乘子是代数证据，不是训练损失权重。原始精确乘子使两列投影为0，但转换Float64后投影残差分别为{}、{}，必须记录而不能填0。'.format(*map(str,machine_moments)), '',
        '## 两条信息路线', '',
        '- 继续既有方向：下一原目录编号2，仍需Scott/Wayne两次同点JVP；最近同流程用时{:.3f}秒，但方向2能否解除当前证据尚未知。旧点斜率不能替代。'.format(cost['owner_seconds']),
        '- 当前证据参数回传：先CPU固定真实native3标量与11520维输出余切，核对两份当前JVP；随后才可能准备一次Wayne全历史参数VJP。历史另一参数点的一次完整VJP GPU阶段约{:.3f}秒、21方向CPU复核约{:.3f}秒，不能直接当作本次耗时预测。'.format(history['GPU_parent_seconds'],history['CPU_review_seconds']), '',
        '拟议回传可复用已核验的E521原始输出，按checkpoint前向及重算每网络1600次调用设计；只输出一个1248337792字节参数梯度图，复核当前两方向。是否能做到该调用上限、准确恢复及预算内完成，仍需真实执行器预检，当前不是GPU就绪方案。', '',
        '即便输出余切非零，真实网络参数梯度也可能为零或分辨率不足。即便找到当前证据之外的信息，也不代表全部条件可行。后续任何参数候选仍须同时保护Scott和Wayne的全部原条件。', '',
        '[三条件与精确舍入](three_condition_semantics_and_rounding_v1.json) · [路线和实测成本](next_information_routes_and_measured_costs_v1.json) · [下一CPU输出余切设计](current_Wayne_native3_output_cotangent_preparation_design_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E542_CURRENT_OBSTRUCTION_INFORMATION_DESIGN',input_bindings=inputs,
        attribution_binding=attribution,route_comparison_binding=routes,cotangent_design_binding=design,CPU_seconds=time.monotonic()-e.BEGAN,
        CPU_peak_RSS_bytes=e.PEAK,new_CPU_output_AD_calls=0,new_parameter_VJPs=0,new_GPU_calls=0,new_solver_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E542_CPU_DESIGN',recommended_next='CPU true native3 output cotangent preparation',new_GPU_calls=0,new_AD_calls=0)))


if __name__=='__main__':main()
