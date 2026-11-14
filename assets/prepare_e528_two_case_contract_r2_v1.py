# -*- coding: utf-8 -*-
"""Freeze both saved development cases without transferring old derivatives."""
from pathlib import Path
import json, os, sys, time
from decimal import Decimal
from fractions import Fraction as F

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets import audit_e526_saved_first_triplet_v1 as a
from assets import two_case_finite_gate_e528_v1 as gate

NS='logs/e528_two_case_finite_contract_20261020_r2'; OUT=ROOT/NS
SOURCE='assets/prepare_e528_two_case_contract_r2_v1.py'
EVALUATOR='assets/two_case_finite_gate_e528_v1.py'
OLD='logs/e521_fixed_reserve_candidate_20261020'
PRIOR='logs/e527_saved_cross_case_failures_20261020'


def bind(path): return p.c.snapshot(path,a.budget)['binding']


def save(name,value):
    a.budget(); raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    p.c.require(len(raw)<24<<20,'Compact CPU artifact')
    with (OUT/name).open('xb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
    return bind(NS+'/'+name)


def project(case_id,source,detail_binding,raw_binding,development_role):
    native=[dict(metric=r['metric'],cap=r['original_native_cap']) for r in source['native173_original_direct_guards']]
    primitives=[{k:r[k] for k in ('index','key','family','lower_exact','upper_exact')} for r in source['primitive_rows']]
    canonical=[dict(region=r['region'],metric=r['metric']) for r in source['canonical42_original_direct_guards']]
    obligations=[{k:r[k] for k in ('metric','operator','bound_exact','candidate_primitive_indices')} for r in source['existential_obligations']]
    result=dict(case_id=case_id,development_role=development_role,scientific_tolerance=0,
        native173=native,physical_primitives=primitives,canonical42=canonical,
        floor1440=source['original1440_floor_links'],OR7=obligations,
        saved_native_values_binding=detail_binding,saved_primitive_values_binding=detail_binding,
        saved_output_binding=raw_binding,GT_used_only_for_offline_scoring=True,
        derivative_coefficients_copied=False,local_caps=source.get('retained_two_local_targets',[]))
    p.c.require(len(native)==173 and len(primitives)==5985 and len(canonical)==42
        and len(result['floor1440'])==1440 and len(obligations)==7,'Exact original topology per case')
    p.c.require(all(F(Decimal(r['lower_exact']))<=F(Decimal(r['upper_exact'])) for r in primitives),'Original physical intervals')
    caps={r['metric']:r['cap'] for r in native}
    p.c.require(all(caps[r['metric']]==r['strict_dual_reference_cap'] for r in source['canonical42_original_direct_guards']),
                'Canonical alias cap unchanged')
    return result


def main():
    a.budget(); OUT.mkdir(exist_ok=False)
    scope_path=PRIOR+'/next_CPU_two_case_acceptance_preparation_scope_v1.json'; scope=p.read(scope_path)
    for row in scope['input_bindings']: p.binding_check(row,a.budget)
    plan=p.read(p.NS+'/execution_plan_v1.json')
    p.binding_check(plan['direction_catalog_binding'],a.budget)
    old=p.read(scope['input_bindings'][3]['path']); scott=p.read(scope['input_bindings'][2]['path'])
    wayne=p.read(scope['input_bindings'][1]['path'])
    new_review=p.read(a.NS+'/independent_saved_triplet_readback_v1.json')
    p.binding_check(new_review['details_binding'],a.budget); detail=p.read(new_review['details_binding']['path'])
    for receipt_namespace in (OLD,a.NS,PRIOR):
        archive=p.read(receipt_namespace+'/post_delivery_check_v1.json')
        for row in archive['bindings']:
            if row['path'].startswith(receipt_namespace+'/'): p.binding_check(row,a.budget)
    old_gpu=p.read(OLD+'/GPU_worker_result_v1.json'); new_gpu=p.require_phase_closed('E521_GPU')
    point_hash=plan['expected_point_state_hashes']['fixed_E521']
    p.c.require(old_gpu['point_state_hash']==new_gpu['point_state_hash']==point_hash,'Common fixed E521 point')
    inputs=scope['input_bindings']+[bind(scope_path),bind(SOURCE),bind(EVALUATOR),plan['direction_catalog_binding'],
        bind(a.NS+'/independent_saved_triplet_readback_v1.json'),new_review['details_binding'],
        bind(OLD+'/GPU_worker_result_v1.json'),bind(p.NS+'/E521_GPU/GPU_worker_result_v1.json')]
    save('CPU_scope_v1.json',dict(status='CPU_TWO_DEVELOPMENT_CASE_CONTRACT_ONLY',input_bindings=inputs,
        maximum_seconds=90,maximum_RSS_bytes=2<<30,new_GPU_calls=0,new_outputs=0,new_coefficients=0,
        no_solver_or_model=True,optimizer_updates=0,remaining_cases_started=False))
    cases=[project('2_scott_0_26_26/144123/cold_start',scott,scope['input_bindings'][3],old['raw_binding'],'TUNED_DEVELOPMENT'),
        project(new_review['case_id'],wayne,new_review['details_binding'],new_gpu['raw_binding'],'DIAGNOSED_DEVELOPMENT')]
    p.c.require(len(cases[0]['local_caps'])==2 and not cases[1]['local_caps'],'Only Scott retains its two stricter local targets')
    for target in cases[0]['local_caps']:
        r=next(x for x in cases[0]['physical_primitives'] if x['key']==target['metric'])
        p.c.require(F(Decimal(r['upper_exact']))==F(target['local_prediction_upper'])
            and target['local_prediction_upper']<target['actual_scientific_cap'], 'Original stricter Scott local side byte value retained')
    p.c.require([(r['index'],r['key'],r['family']) for r in cases[0]['physical_primitives']]==[
        (r['index'],r['key'],r['family']) for r in cases[1]['physical_primitives']], 'Same topology, separate case-local bounds')
    contract=dict(schema='E528_TWO_DEVELOPMENT_CASE_FINITE_CONJUNCTION_V1',
        acceptance_rule='EVERY_FIXED_CASE_EVERY_ORIGINAL_GATE',cases=cases,
        fixed_diagnostic_point_state_hash=point_hash,case_count=2,independent_sample_count_not_asserted=True,
        original_case_source_bindings=scope['input_bindings'][1:3],fixed_coefficients_binding=plan['correction_coefficient_binding'],
        role='OFFLINE_DEVELOPMENT_ACCEPTANCE_NOT_INFERENCE_OR_PREREGISTERED_TEST',
        joint_linear_feasibility='UNKNOWN',current_observations_are_not_derivatives=True,
        no_pooled_loss_or_tolerance=True,training_or_default_promotion_authorized=False)
    contract_binding=save('two_case_finite_acceptance_contract_v1.json',contract)
    observations={cases[0]['case_id']:dict(point_state_hash=point_hash,native_values=old['native']['profiles']['fixed_candidate'],
        primitive_values=[r['value'] for r in old['all5985_actual_values']],native_values_binding=scope['input_bindings'][3],
        primitive_values_binding=scope['input_bindings'][3]),cases[1]['case_id']:dict(point_state_hash=point_hash,
        native_values=detail['native_profile'],primitive_values=detail['primitive_values'],
        native_values_binding=new_review['details_binding'],primitive_values_binding=new_review['details_binding'])}
    p.c.require([(r['index'],r['key']) for r in old['all5985_actual_values']]==[
        (r['index'],r['key']) for r in cases[0]['physical_primitives']], 'Every original saved Scott primitive index and key')
    # Evaluate only actual saved scalars. No constructed motion or substitute module.
    joint=gate.evaluate_joint(contract,observations)
    for evaluated,expected_native,expected_region,expected_floor,expected_fail in zip(joint['cases'],[173,75],[42,14],[1440,1439],[0,100]):
        p.c.require(evaluated['passed_native173']==expected_native and evaluated['passed_canonical42']==expected_region
            and evaluated['passed_floor1440']==expected_floor and len(evaluated['failed_physical_sides'])==expected_fail,
            'Complete case-specific saved-value readback')
    p.c.require(not joint['joint_passed'] and joint['cases'][0]['all_guards_passed']
        and not joint['cases'][1]['all_guards_passed'],'Conjunction rejects one passing and one failing actual case')
    p.c.require(joint['cases'][0]['failed_physical_sides']==old['physical']['failed_physical_sides']
        and joint['cases'][1]['failed_physical_sides']==detail['physical']['failed_physical_sides']
        and joint['cases'][0]['OR_groups']==old['physical']['OR_groups']
        and joint['cases'][1]['OR_groups']==detail['physical']['OR_groups'],'All original actual physical/OR decisions unchanged')
    incomplete=gate.evaluate_joint(contract,{cases[0]['case_id']:observations[cases[0]['case_id']]})
    p.c.require(incomplete['status']=='INCOMPLETE_NO_ADMISSION' and not incomplete['joint_passed']
        and incomplete['missing_cases']==[cases[1]['case_id']],'Actual passing Scott alone cannot admit the two-case contract')
    review_binding=save('saved_fixed_E521_joint_review_v1.json',dict(contract_binding=contract_binding,
        result=joint,passing_Scott_only_completeness_check=incomplete,
        actual_new_native_or_motion_outputs_generated=False,all_original_criteria_preserved=True))
    catalog=p.read(plan['direction_catalog_binding']['path']); registries=[]
    p.c.require([r['index'] for r in catalog['directions']]==list(range(23)),'Frozen23-direction catalog')
    for direction in catalog['directions']:
        p.binding_check(direction['protocol_binding'],a.budget); p.binding_check(direction['JVP_capture_binding'],a.budget)
        protocol=p.read(direction['protocol_binding']['path'])
        p.c.require(p.c.identity(p.c.plain(ROOT/direction['raw_gradient']['binding']['path']))==direction['raw_gradient']['identity'], 'Raw map metadata identity unchanged; content not read')
        registries.append(dict(direction_index=direction['index'],direction_metric=direction['metric'],
            protocol_binding=direction['protocol_binding'],capture_binding=direction['JVP_capture_binding'],
            source_case_id=protocol['case']['case_id'],source_anchor_state_hash=protocol['temporary_anchor_hash'],
            source_B1_hash=protocol['B1_hash'],matches_proposed_E521_anchor=protocol['temporary_anchor_hash']==point_hash,
            source_case_matches_Wayne=protocol['case']['case_id']==cases[1]['case_id'],
            raw_map_full_rehashed_this_CPU=False,derivative_reuse_admitted=False))
    p.c.require(len({r['source_anchor_state_hash'] for r in registries})==1
        and all(r['source_case_id']==cases[0]['case_id'] and not r['matches_proposed_E521_anchor']
            and not r['source_case_matches_Wayne'] for r in registries),'Every registered response is old Scott/E346, not either case at E521')
    audit_binding=save('common_anchor_response_gap_v1.json',dict(
        status='NO_REGISTERED_COMMON_E521_ANCHOR_DIRECTION_RESPONSES',proposed_anchor=point_hash,
        proposed_anchor_is_existing_frozen_E521_not_new_parameter_point=True,
        catalog_binding=plan['direction_catalog_binding'],all23_registered_responses=registries,
        admitted_E521_response_counts={cases[0]['case_id']:0,cases[1]['case_id']:0},
        scope_of_absence='Only the frozen23-direction catalog is audited; not a whole-repository absence claim.',
        original_E346_directions_remain_parameter_basis_candidates=True,
        old_derivative_values_cannot_be_relabelled_as_E521_or_Wayne=True,joint_feasibility='UNKNOWN',
        no_zero_filled_response_matrix_constructed=True,new_GPU_calls=0,new_VJP_calls=0,new_JVP_calls=0))
    next_scope=save('next_CPU_common_anchor_one_direction_preparation_scope_v1.json',dict(
        status='CPU_PREPARE_ONE_EXISTING_DIRECTION_AT_COMMON_E521_FOR_TWO_CASES',
        input_bindings=[contract_binding,review_binding,audit_binding,plan['direction_catalog_binding']],
        direction_index=0,selection_rule='Smallest existing catalog index; fixed before collecting any E521 two-case response.',
        proposed_future_operation='One real full-history parameter JVP per case along the same already-defined direction0, at identical frozen E521 parameters, with primals checked against each case saved E521 output. Measure primitive responses/adjoints without a finite parameter point, coefficient solve or update.',
        CPU_scope='Inspect existing JVP modules and direction0 definition; prepare exact common-anchor construction, both condition routes, primal parity, objective support, CPU review, costs and stop plan. No GPU/AD/model instantiation in preparation. No automatic execution or escalation to all23 directions.',
        future_network_execution_prepared=False,automatic_GPU_execution=False,
        no_claim_one_direction_establishes_23_direction_or_full_space_feasibility=True,
        no_coefficient_fit_or_new_parameter_point=True,remaining_seven_cases_started=False,
        new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    report=['# E528：两个开发案例的共同验收合同', '',
        '**两案例必须分别满足全部原条件。现有固定E521在Scott通过、Wayne失败，因此共同验收不通过。** 本轮只CPU组合已有条件和读回已有数值；没有新运动输出、系数求解、梯度、GPU或训练。', '',
        '| 案例 | 原生指标 | 原区域 | 下限 | 物理失败侧 | OR | 全部通过 |', '|---|---:|---:|---:|---:|---:|---|']
    for label,row in zip(('Scott调参案例','Wayne已诊断案例'),joint['cases']):
        report.append('| {} | {}/173 | {}/42 | {}/1440 | {} | {}/7 | {} |'.format(label,row['passed_native173'],
            row['passed_canonical42'],row['passed_floor1440'],len(row['failed_physical_sides']),sum(x['passed'] for x in row['OR_groups']),row['all_guards_passed']))
    report += ['', '合同保留346条直接原生指标、84区域、2880下限、23940物理侧以及14组27360个OR备选。每案例使用自己的GT支持、双参考cap、物理区间和OR集合；不平均各案例或不同单位的误差，不把层级约束数量当独立样本。Scott两项更严格局部MSE上界完整保留，未迁移给Wayne。', '',
        '执行值级验收器对两个已保存真实案例读回，所有原物理失败侧和OR逐条一致；仅提供已通过Scott时返回缺少Wayne且禁止准入。原输出、阈值、局部限制、E525停止记录及先前结论保持。', '',
        '## 为什么当前还不能直接求联合修正', '',
        '审计冻结目录中的23条真实JVP协议及捕获SHA：全部源于Scott/E346，参数锚点为`'+registries[0]['source_anchor_state_hash']+'`；拟共同锚点是已有E521 `'+point_hash+'`。两者不同。', '',
        '**若从已有E521继续修正，不仅Wayne缺响应，Scott也缺这个共同参数点的响应。** 参数方向向量仍可作为候选基底，但旧导数不能换案例或换锚点后直接使用。本合同没有复制旧导数、没有补零矩阵，没有求联合可行性。缺失结论仅针对冻结23方向目录，不声称全仓库穷尽查无。', '',
        '## 下一次CPU准备', '',
        '固定选择现有方向0（最小目录索引，不根据新响应挑选）。只准备在同一E521参数上对两案例各做一次完整历史JVP的执行方案：各自原始输出一致性、生成历史、方向定义、物理响应、伴随、成本和停止机制。当前不执行JVP，也不自动扩大至23方向；一方向结果无法证明全空间可行或不可行。', '',
        'Scott与Wayne均属于开发证据，合同在已知结果后整理，不称预注册或未见评估。若后续据此调整候选，需要另行固定评估案例；不得把本次二例回放当泛化或训练准入。', '',
        '[可执行验收合同](two_case_finite_acceptance_contract_v1.json) · [现有候选完整回放](saved_fixed_E521_joint_review_v1.json) · [23方向共同锚点缺口](common_anchor_response_gap_v1.json) · [下一CPU准备范围](next_CPU_common_anchor_one_direction_preparation_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    a.budget(); save('CPU_completion_v1.json',dict(status='COMPLETE_E528_TWO_CASE_CONTRACT_PREPARATION',
        contract_binding=contract_binding,review_binding=review_binding,response_gap_binding=audit_binding,next_scope_binding=next_scope,
        input_bindings=inputs,CPU_seconds=time.monotonic()-a.BEGAN,CPU_peak_RSS_bytes=a.PEAK,
        framework_imported=False,model_loaded=False,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E528_TWO_CASE_CONTRACT_PREPARATION',joint_passed=False,
        case_native_counts=[r['passed_native173'] for r in joint['cases']],registered_common_anchor_responses=[0,0],
        CPU_seconds=time.monotonic()-a.BEGAN,CPU_peak_RSS_bytes=a.PEAK)))


if __name__=='__main__':main()
