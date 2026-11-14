# -*- coding: utf-8 -*-
"""Publish dimensionless residual priorities and saved-feature mechanisms."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e516_saved_fixed_correction_residuals_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def binding(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        f.write(obj if isinstance(obj,str) else json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')


def main():
    result=read(NS+'/CPU_result_v1.json');diagnosis=read(result['residual_binding']['path'])
    decomp=read(result['decomposition_binding']['path']);audit=read(NS+'/independent_saved_residual_readback_v1.json')
    out=read(NS+'/CPU_owned_outcome_v1.json');plan=read(NS+'/CPU_plan_v1.json')
    assert audit['four_failed_sides_all_improved'] and not out['errors']
    labels={19:'嘴部10–20帧能量下界',25:'左臂10–20帧能量下界',228:'左指内部jerk MSE上界',262:'右指内部姿态MSE上界'}
    next_scope=dict(status='CPU_PREPARE_EMPIRICAL_RESIDUAL_MARGIN_FEASIBILITY_PROTOCOL_NO_NEW_POINT',
        scope='CPU-only prepare and freeze one empirical-residual reserve feasibility-screen protocol for the saved E470 thirteen-column model. Keep all original scientific bounds unchanged; define prediction reserves separately from the measured E515 adverse slack residuals, preserve all11970 sides and seven OR groups, and do not double-count the feature-square terms already included in the full residual. One observation is not a certified error bound at another coefficient vector. This preparation does not call a numerical optimizer, refit coefficients, choose/rescale a step, construct another output/parameter point or launch GPU/AD/training. Any later bounded solve or actual point is a separately accounted stage with exact verification and readiness. If future analysis needs E515 derivatives, identify them explicitly; the E470 thirteen columns are not E515 derivatives.',
        input_bindings=[result['residual_binding'],result['decomposition_binding'],result['feature_binding'],
            binding(NS+'/independent_saved_residual_readback_v1.json'),plan['original_execution_plan_binding']],
        diagnostic_priority_original_sides=audit['dimensionless_priority'],
        proposed_reserve_definition_to_review='max(0, serialized_E470_affine_slack_at_fixed_a - observed_E515_slack) in each original side unit',
        empirical_reserve_is_scientific_bound=False,original_scientific_caps_unchanged=True,
        original_E515_169_passes_and_all_numeric_regressions_must_remain_visible=True,
        new_solver_calls=0,new_GPU_calls=0,new_parameter_points=0,optimizer_updates=0)
    write('next_CPU_residual_margin_protocol_preparation_scope_v1.json',next_scope)
    report='''# E516：剩余四项的偏差机制与预测余量

已完成仅使用现有E470、E515真实输出及E470十三列导数的CPU分析。11970个原侧全部以精确分数重新核对，11966侧通过、4侧失败；独立整数有理数复核通过。没有新网络调用、参数/输出点、微分、求解或步长选择。

**四项都朝正确方向改善，但实际改善只兑现了预测的约88.1%–98.8%，而预测留下的正余量不足以容纳有限步偏差。** 当前真实结果仍是169/173、40/42、1440/1440、7/7 OR，原163项通过全部保留，6项失败已解决，没有新增原生失败；全部数值退化记录保留。

## 逐项余量：不能混合不同单位排序

记原侧E470余量为s₀、序列化13系数的线性预测余量为ŝ、E515实际余量为s₁。全部11970项ŝ严格为正。将不利偏差定义为 `e=ŝ−s₁`，用无量纲 `e/ŝ` 比较各项的预测安全余量消耗；比值大于1表示该项实际越界。

| 原条件 | 预测正余量ŝ | 实际余量s₁ | 不利偏差/预测余量 | 实际改善/预测改善 |
|---|---:|---:|---:|---:|
'''
    for row in diagnosis['ranked_by_adverse_error_over_predicted_margin']:
        report+='| {} | {:.12g} | {:.12g} | {:.6g} | {:.3%} |\n'.format(labels[row['original_side_index']],
            row['predicted_slack_float'],row['actual_slack_float'],row['error_over_predicted_margin'],row['realized_improvement_fraction'])
    report+='''
诊断次序为左臂、右指姿态、左指jerk、嘴部。这个排序只比较各自原单位内的相对安全余量，不是新的损失权重、优化优先级或步长方案。不能仅凭jerk的裸数值较大就判断它是唯一障碍。报告也保留8项尚未失败但预测余量消耗较高的原侧。

## 两个真实输出之间的平方特征分解

仅提取两个已保存输出的物理特征：嘴部中心化面部系数、左臂成对相对旋转Log、左指jerk误差和右指姿态误差。未构造插值输出或新的输出代理，也未运行输出空间AD。

对于每项平方量，以原均值分母计算：

`E₁−E₀ = 2〈e₀,Δe〉 + ||Δe||² + 数值重建差`。

再减去已保存E470矩阵预测的参数线性变化，可精确写成：

`实际量−线性预测量 = 非负平方项 + 特征线性响应偏差 + 数值重建项`。

独立程序将全部Float64特征转为共同二进制分母，以整数平方和及点积复核四个恒等式。SciPy物理特征值与原Torch原生/物理量按既有E383数值同一性规则核对，未增加科学验收容差。

下面统一以“不利于原守卫”的符号表示各分解项，负值表示该项在帮助满足守卫；不同表行仍不可按裸值相加或比较。

| 原条件 | 平方项的不利贡献 | 特征线性响应偏差的不利贡献 | 数值重建项 | 合计不利偏差 |
|---|---:|---:|---:|---:|
'''
    for row in audit['decomposition_checks']:
        report+='| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |\n'.format(labels[row['original_side_index']],
            row['adverse_square_term'],row['adverse_linear_defect'],row['adverse_numeric_term'],row['adverse_error'])
    report+='''
两项能量下界的平方项均在帮助满足下界；更大的线性响应不足抵消了这一收益。因此，不能靠“补一个总为不利的平方项”统一解释四项。

左指jerk的不利偏差中，保存特征的正平方项约占57.85%，线性响应偏差约占42.15%；右指姿态分别约为19.83%与80.17%。这些是这两个已观测点之间的代数分解比例，不是网络Hessian或误差因果占比。

特征线性响应偏差仍混合了真实网络有限步响应、SO(3)物理变换和参数乘加舍入。数值重建项很小，只说明保存物理特征与原生量在既有数值规则内一致，不能据此认证参数舍入误差或排除其网络放大。E513的严格系数舍入界只覆盖标量序列化，也不能替代这部分证据。

## 原OR与成果保留

| 原OR条件 | 预测满足备选数 | 实际满足备选数 | 全部备选数 |
|---|---:|---:|---:|
'''
    for group in diagnosis['OR_groups']:
        report+='| {} | {} | {} | {} |\n'.format(group['metric'],group['predicted_satisfying_count'],group['actual_satisfying_count'],group['candidates'])
    report+=f'''
7组OR的13680备选均遍历，预测和实际均全部组通过。没有改选新的优化见证来生成点。

E515解决的6项原生失败、保留的163项原通过、所有173项相对E470/E346的数值变化继续以原记录为准；本分析没有修改或重新接受E515参数点。

## 下一步范围

下一CPU阶段准备逐原侧的经验残差余量可行性协议：保留原科学上限，把当前观测的“不利预测误差”单独作为待审查的预测储备，并检查全部原侧及OR。平方项已经包含在完整残差中，不能再次叠加造成双重计数。

一个实际点的残差不是另一个系数向量上的严格误差界，也不保证下一点通过。当前十三列仍是E470导数；若后续需要E515当前敏感度，必须单独说明采集需求，不能挪用旧列。本轮仅固定下一CPU准备范围，没有求解新系数、缩步、选步、生成第二个点或启动GPU。

## 资源与证据

CPU工作{result['CPU_seconds']:.3f}秒，守护全程{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job和物理句柄已独立核验关闭。未读取参数图、检查点或sealed holdout，未改默认推理、训练或论文正文。

证据：[全部原侧残差与排序](all_original_exact_residual_diagnosis_v1.json)、[四项保存特征分解](four_saved_feature_square_decompositions_v1.json)、[两个既有输出的物理特征](features_of_two_existing_outputs_v1.npz)、[独立整数复核](independent_saved_residual_readback_v1.json)、[固定CPU协议](CPU_plan_v1.json)、[CPU清理](CPU_owned_outcome_v1.json)、[下一CPU协议准备](next_CPU_residual_margin_protocol_preparation_scope_v1.json)。
'''
    write('result_summary_zh.md',report)
    notice=('> **2026-10-20 E516剩余四项现存输出CPU诊断完成**：11970原侧精确复核与四项整数平方恒等式通过。'
        '四项实际改善兑现预测88.1%–98.8%，不利偏差/预测余量按左臂134.635、右指姿态35.833、左指jerk23.023、嘴部1.146排序；'
        '两能量下界的平方项帮助过界，两MSE上界同时有平方项与线性响应偏差，非纯网络Hessian归因。'
        '真实169/173及全部增益/退化保留，全CPU资源闭，无新点/微分/求解/训练；下一CPU准备经验残差余量协议。'
        '见[四项偏差机制与原界余量]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E516剩余四项现存输出CPU诊断完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-516 |' not in raw and raw.count(b'| E-515 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-516 | E515四项剩余失败/已保存输出CPU分析 | 11970精确原侧，四项双点物理特征平方恒等式与独立整数复核 | '
        '四项改善兑现88.1%–98.8%，余量损失比左臂134.635/右指35.833/jerk23.023/嘴部1.146 | '
        '[诊断与证据边界](../'+NS+'/result_summary_zh.md) | 非新点或纯Hessian归因，169/173不变 | 资源闭，下一CPU准备逐侧经验残差余量协议 |')
    path.write_bytes(raw.replace(b'| E-515 |',(row+nl).encode('utf8')+b'| E-515 |',1))
    print('Published E516 four residual mechanisms and empirical-margin preparation scope')


if __name__=='__main__':main()
