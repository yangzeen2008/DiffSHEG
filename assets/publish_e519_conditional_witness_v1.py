# -*- coding: utf-8 -*-
"""Publish independently admitted conditional coefficients and finite-test design."""
from pathlib import Path
from fractions import Fraction as F
import copy,json,struct,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e519_exact_reserve_witness_v1 as p


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_integer_dot_full_conditional_witness_v1.json')
    coefficient=p.read(result['coefficient_binding']['path']);checks=p.read(result['checks_binding']['path'])
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(audit['conditional_affine_feasibility_certified'] and audit['conditional_OR_feasibility_certified']
        and audit['primal_dual_gap_exact']=='0' and not audit['actual_network_feasibility_claim']
        and not out['errors'] and out['resources_closed'],'Full conditional witness independently admitted, actual quality separate')
    bind=lambda path:p.c.snapshot(path)['binding']
    # Adapt metadata to the already exercised E470-start constructor without
    # changing the candidate's thirteen scalar values or constructing any tensor.
    contract=copy.deepcopy(coefficient)
    contract.update(status='INDEPENDENTLY_REVIEWED_FIXED_CONDITIONAL_COEFFICIENTS_NOT_ACTUAL_POINT',
        coefficient_format='IEEE754_BINARY64_LITTLE_ENDIAN',serialized_affine_contract_passed=True,
        original_and_conditional_affine_contract_passed=True,scalar_JSON_roundtrip_bytes_preserved=True,
        independent_witness_binding=bind(p.NS+'/independent_integer_dot_full_conditional_witness_v1.json'),
        source_coefficient_binding=result['coefficient_binding'],parameter_accumulation_error_certified=False,
        network_error_certified=False,actual_point_materialized=False)
    p.c.require(struct.pack('<13d',*contract['serialized_coefficients']).hex()==coefficient['coefficient_bytes_hex'],
                'Constructor metadata adaptation keeps all104 scalar bytes unchanged')
    cb=p.save('admitted_serialized_conditional_coefficient_contract_v1.json',contract)
    old_design='logs/e513_serialized_affine_witness_preparation_20261020/one_fixed_correction_forward_design_v1.json'
    design=copy.deepcopy(p.read(old_design))
    for k in ('base_output_reference_binding','current_registry_binding','exact_E470_base_construction_binding',
              'helper_binding','original_execution_plan_binding','original_runtime_protocol_binding',
              'physical_plan_binding','worker_environment_contract_binding','current_direction_catalog_binding'):
        p.p.p.verify(design[k])
    design.update(status='PREPARED_FIXED_EMPIRICAL_RESERVE_CANDIDATE_FINITE_VALIDATION_DESIGN_NO_EXECUTOR_RUN',
        serialized_coefficient_contract_binding=cb,fixed_coefficient_bytes_sha256=coefficient['coefficient_bytes_sha256'],
        conditional_witness_binding=bind(p.NS+'/independent_integer_dot_full_conditional_witness_v1.json'),
        residual_observation_point='E515',derivative_and_parameter_start_point='E470',
        prior_actual_comparison_binding=bind('logs/e515_fixed_correction_20261020/actual_native_and_physical_all_original_gates_v1.json'),
        no_increment_on_E515=True,no_reuse_of_old_E513_scalars=True,
        prediction_uses_E470_derivatives=True,empirical_reserve_error_bound_certified=False,
        preserve_comparison_to_E515_and_all_original_gains_and_regressions=True,
        original_design_template_binding=bind(old_design))
    db=p.save('one_fixed_reserve_candidate_forward_design_v1.json',design)
    files=[p.NS+'/'+n for n in ('CPU_plan_v1.json','CPU_result_v1.json','CPU_owned_outcome_v1.json',
        'exact_and_serialized_empirical_reserve_coefficients_v1.json','full_original_and_conditional_witness_checks_v1.json',
        'independent_integer_dot_full_conditional_witness_v1.json')]
    files += ['assets/execute_e515_fixed_correction_v1.py','assets/fixed_E470_affine_correction_e513_v1.py',
        'assets/prepare_e514_fixed_correction_pipeline_v1.py','assets/build_e514_fixed_correction_executor_v1.py',
        'assets/review_e514_fixed_correction_output_v1.py','assets/audit_e514_fixed_correction_preflight_v1.py']
    inputs={b['path']:b for b in plan['input_bindings']}
    for path in files:inputs[path]=bind(path)
    for b in (cb,db):inputs[b['path']]=b
    p.save('next_fixed_reserve_candidate_validation_scope_v1.json',dict(
        status='PREPARE_ORIGINAL_OWNED_PIPELINE_THEN_ONE_RESOURCE_GATED_FIXED_RESERVE_CANDIDATE',
        construction_design_binding=db,serialized_coefficient_contract_binding=cb,
        independent_conditional_witness_binding=bind(p.NS+'/independent_integer_dot_full_conditional_witness_v1.json'),
        input_bindings=list(inputs.values()),existing_time_authorization_retained=True,
        scope='CPU wire and independently review one actual fixed candidate from verified E470 bytes and exactly these13 scalar bytes. Reuse exercised E515 construction, full original173/42/1440/11970/7OR evaluator, deterministic environment and distinct owned GPU/CPU cleanup. Preserve original23 baseline reconstruction and thirteen correction normalization signs. Do not apply another increment to E515 or substitute altered E461 coefficients. Once complete readiness and fresh resource gates pass, one independently accounted actual GPU forward and full CPU/independent review may proceed under existing authorization. No re-solve, step search, new derivative, training, checkpoint promotion, sealed holdout, automatic retry or second actual point. Preserve comparisons with both E470 and E515, all gains and regressions. If resources fail, preserve the unconsumed attempt and report the measured gate.',
        future_preparation_namespace='logs/e520_fixed_reserve_candidate_pipeline_20261020',
        future_actual_namespace='logs/e521_fixed_reserve_candidate_20261020',
        maximum_new_unique_parameter_points=1,maximum_new_output_points=1,maximum_new_JVP_calls=0,maximum_new_VJP_calls=0,
        new_scalar_proposals=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0,
        minimum_GPU_free_MiB=design['minimum_GPU_free_MiB'],minimum_host_available_GiB=design['minimum_host_available_GiB'],
        owner_seconds=design['owner_seconds'],field_cap=design['maximum_field_calls_per_network']))
    margin=float(F(audit['exact_conjunctive_maximum_uniform_scaled_margin']))
    loss=float(F(audit['exact_scalar_rounding_loss_bound']));retained=float(F(audit['exact_guaranteed_serialized_conditional_margin']))
    report='''# E519：加入经验储备后的完整线性模型取得精确可行候选

已从固定14行支持构造一个13方向系数候选，并独立重算全部原始定义、逐侧经验储备与约束：**原11970个合取侧全部满足，额外加入经验储备后的11970侧也全部满足，7组OR全部满足**。同一系数向量经过JSON/Float64序列化后仍然通过。

这次解决的是E518留下的“加入储备后是否还有共同可行系数”的问题。答案在保存的E470十三列仿射模型内为**有**。没有增加方向、重复调用LP或测新梯度。

**实际网络结果仍为169/173、40/42、1440/1440、7/7 OR，剩余4个物理失败侧。** 当前候选尚未构造为参数张量，未产生新输出；不能将线性模型通过写成实际质量改善。

## 精确构造与独立复核

只求解一个14维精确线性方程组：13个系数和一个共同缩放余量t。方程使用E518保存的14行支持，未重新选择支持或拟合第二个候选。

独立程序没有再求解方程组，而是使用整数公分母点积，从E470已有实际物理量、原上/下界、已存导数及E515观测残差重建每个约束。它逐侧核验原界和储备、全部OR备选、所有14个活动等式、原顺序完整余量摘要及104字节系数序列化，全部一致。

| 复核量 | 结果 |
|---|---:|
| 原始与收紧条件模型的精确合取侧 | 各11970/11970 |
| 原始与收紧条件模型的序列化合取侧 | 各11970/11970 |
| 原始与收紧条件模型的OR组 | 各7/7 |
| 遍历OR备选数 | 13680 |
| 精确最大共同缩放余量 | {margin:.16g} |
| 系数序列化的严格缩放损失上界 | {loss:.16g} |
| 序列化后严格保留的余量下界 | {retained:.16g} |
| 精确原始/对偶差值 | 0 |

E518独立确认的正对偶可行目标值单独不能证明可行。本轮给出完整原始可行见证，且其共同余量等于独立重建的对偶上界，因此保存的条件合取模型的最大共同缩放余量也得到精确认证。该候选同时满足全部OR组。

缩放余量仅用于这套线性约束的数学核验，不是动作质量、参数距离或真实网络误差预算。严格舍入上界也只覆盖13个标量序列化，不覆盖参数乘加或网络非线性。

## OR逐组结果

以下为序列化候选满足收紧条件的备选数。每组至少一个备选即可，不要求全部备选同时满足。

| OR组 | 满足收紧条件的备选数 | 总备选数 |
|---|---:|---:|
'''.format(margin=margin,loss=loss,retained=retained)
    for group in audit['OR_groups']:
        report+='| {} | {} | {} |\n'.format(group['metric'],group['conditional_serialized_satisfied'],group['candidate_count'])
    report+='''
## 剩余四侧的预测变化

以下均为同一个新系数候选在E470保存线性模型内的预测，保留各侧原单位。预测余量先覆盖已观测E515的不利误差储备后仍为正；不表示未来实际误差不会变化。

| 原侧索引 | E515已有实际余量 | 新候选原界预测余量 | 固定经验储备 | 扣除储备后余量 |
|---|---:|---:|---:|---:|
'''
    screen=p.read(plan['screen_plan_binding']['path']);sides=p.read(screen['side_reserve_binding']['path'])['rows']
    registry=p.read(screen['current_registry_binding']['path']);original=p.read(plan['original_execution_plan_binding']['path'])
    actual=p.read('logs/e515_fixed_correction_20261020/actual_native_and_physical_all_original_gates_v1.json')
    a=list(map(F,contract['exact_serialized_coefficients']))
    # E515 actual primitive is compared to the original bound via the saved
    # actual-side record; its scientific definition is independently audited.
    model=p.read('logs/e430_complete_affine23_20261018/primitive_affine_contract23_v1.json')
    from decimal import Decimal
    for side in (19,25,228,262):
        r=sides[side];i=side//2;sign=1 if side%2 else -1
        d=[sign*F(v) for v in registry['primitive_plus_response_rows'][i]]
        prediction=F(r['exact_original_base_slack'])+sum(x*y for x,y in zip(d,a));reserve=F(r['exact_empirical_reserve'])
        definition=model['primitive_rows'][i];bound=F(Decimal(definition['lower_exact' if side%2 else 'upper_exact']))
        old_actual=sign*(F(actual['all5985_actual_values'][i]['value'])-bound)
        report+='| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |\n'.format(side,float(old_actual),float(prediction),float(reserve),float(prediction-reserve))
    report+='''
## 下一步：只验证这个固定候选的真实网络点

已输出适配既有E470构造器的标量契约，104字节系数与独立复核的候选逐字节相同。下一阶段准备并复核真实执行器；准备通过且资源达标后，按已有授权执行一次真实GPU前向、完整原生指标CPU验收及独立读回。

实际参数必须从**已核验E470字节**出发，加上这个固定13方向修正；不能把它再加到E515，也不能通过修改旧E461的23个构造系数替代起点。保留完整方向归一化、实际构造摘要、参数与源对象恢复、不同GPU/CPU Job清理、持久化输出及全部原保护。

评估同时保留相对E470和E515的全部收益与退化。若新点仍失败，只报告失败，不自动重求系数、调整步长或再测第二点。本轮未声称真实执行器已经通过本候选的启动预检。

原协议要求空闲显存至少10240 MiB、可用主存至少16 GiB；资源须在实际启动前重新测量。沿用单点2100秒总守护、800次新场求值上限、不自动重试，无需再询问时间授权。资源未达标时保持未消耗的实测机会。

## 科学边界与资源

经验储备只来自E515一个已观测点，不是新候选上的误差界；E470导数仍不是E515导数。可行见证只能说明这套条件线性模型有解，是否真正补齐剩余4项、是否保住全部169项，必须看新点实测。没有跨样本结论，没有训练准入或检查点推广。

'''
    report+=f'''精确CPU工作{result['CPU_seconds']:.3f}秒，守护{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB；独立整数点积复核{audit['CPU_review_seconds']:.3f}秒。原进程PID{audit['original_CPU_exit_fact']['pid']}已消失，Job与物理句柄已关闭。

本轮1个精确方程组、1个系数提案、0次新LP、0次GPU/模型/AD、0个参数/输出点、0次训练更新。原模型、训练器、论文正文、默认推理、旧记录和固定输入保持原样，没有读取sealed holdout。

证据：[固定候选](exact_and_serialized_empirical_reserve_coefficients_v1.json)、[全量检查](full_original_and_conditional_witness_checks_v1.json)、[独立整数点积复核](independent_integer_dot_full_conditional_witness_v1.json)、[构造器标量契约](admitted_serialized_conditional_coefficient_contract_v1.json)、[单点构造设计](one_fixed_reserve_candidate_forward_design_v1.json)、[下一执行范围](next_fixed_reserve_candidate_validation_scope_v1.json)、[资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E519经验储备完整线性模型候选通过**：一次精确方程组取得固定13系数，'
        '独立整数点积复核原/收紧11970侧及7组OR（13680备选）均通过，Float64后仍通过；共同余量2.744157842852036e−7，原始/对偶差精确0。'
        '这证明保存的条件模型可行，非真实网络通过；实际169/173不变。资源闭，0新LP/GPU/参数点/训练。'
        '下一阶段接线预检后按资源门槛验证这一个固定真实点，禁止加到E515或自动重试。见[精确候选与下一实测]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E519经验储备完整线性模型候选通过' not in raw.decode('utf8'),'Fresh operational notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();p.c.require(b'| E-519 |' not in raw and raw.count(b'| E-518 |')==1,'Fresh E519 row')
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-519 | 经验储备完整线性模型精确候选 | 一次14维方程组、独立整数点积全量原式复核 | 原/收紧11970侧及7组OR，精确/Float64均通过；原始对偶差0 | '
         '[精确候选与真实验证范围](../'+p.NS+'/result_summary_zh.md) | 单点经验储备非网络误差界，实际169/173不变 | 资源闭；下一CPU接线预检后单个资源达标真实点，无新LP或训练 |')
    path.write_bytes(raw.replace(b'| E-518 |',(row+nl).encode('utf8')+b'| E-518 |',1))
    print('Published E519 independently exact conditional feasible candidate; actual point not constructed')


if __name__=='__main__':main()
