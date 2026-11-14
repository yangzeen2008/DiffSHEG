# -*- coding: utf-8 -*-
"""Publish the seven-column full-system proof and passed mouth-amplitude guard."""
from pathlib import Path
from fractions import Fraction
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e492_seven_current_column_feasibility_20261020'


def main():
    read=lambda name:json.loads((ROOT/NS/name).read_bytes())
    result=read('CPU_result_v1.json');proof=read('exact_full_conjunction_seven_current_columns_obstruction_v1.json')
    audit=read('independent_full_conjunction_certificate_readback_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    discovery=read('one_full_conjunction_dual_discovery_v1.json')
    assert result['new_solver_calls']==1 and outcome['resources_closed'] and not outcome['errors']
    assert audit['exact_column_residuals']==['0']*7 and audit['currently_passed_guard_in_proof']==98
    assert discovery['parameter_coordinate_variables']==0 and result['next_existing_direction_index']==10
    labels={25:'10–20帧左臂能量下限',33:'20–30帧整体面部能量下限',60:'30–40帧右臂能量上限',
        98:'0–60帧嘴部整段能量上限',228:'左指内部jerk误差上限',258:'左指内部姿态误差上限',
        302:'右指接缝速度误差上限',8627:'第27帧eyeLookDownRight原坐标下限（零基索引）'}
    report='''# E492：七方向模型仍不可行，新证明定位已通过的嘴部整段保护

同一 E470 点上的第6、21、9、20、1、13、2七方向模型，仍不能同时满足全部原保护。本轮在全部11970项合取保护中找到八侧精确冲突，并由独立分数计算复核。

这次的已通过保护是 **0–60帧嘴部整段能量上限**。在保存的七列一阶模型中，若修复本证明另外七项失败条件，就必然破坏这项嘴部保护。因此，第2方向打破上一轮左臂证明后，尚不能据此构造可接纳的修正点。

## 完整原界与精确冲突

七列均来自同一实际参数点。173原生指标的当前值、原上限及双向响应，5985物理量、11970精确保护侧、7组 OR / 13680备选均逐项核对。没有移接旧锚点响应、改变原界或选择新 OR 见证。

本轮只执行一次有界 CPU 线性规划来发现非负证明乘子的支持集；没有参数修正坐标变量。实际计数为 **1次证明求解器调用、0个参数点、0次训练更新**。支持集随后回到原始未缩放的精确分数作验收，数值求解容差不用于接受结论。

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side=row['original_side_index']
        report+='| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side,labels[side],
            '失败' if row['failed'] else '通过',row['proof_multiplier_float'],float(Fraction(row['current_exact_slack'])))
    report+=f'''
八个乘子均非负、精确和为1；七列的加权导数精确为 **[0,0,0,0,0,0,0]**，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**。这与八项仿射余量同时非负矛盾，因此该原始合取条件子集已经排除保存的七列模型，任意 OR 扩展也不能消除矛盾。没有使用人为系数半径。

证明乘子不是损失权重、参数系数或推荐步长。各侧物理单位不同，加权值大小不代表质量分数，不能用来与旧证明比较质量改善。

## 原生嘴部指标及条件性退化下界

原侧98追溯到原生指标 `amplitude_absolute_error/full/0:60/face_temporal_std_coefficients/mouth_jaw`：

| 当前原生幅度误差 | 原上限 | 当前原生余量 |
|---:|---:|---:|
| {audit['current_native_value']:.17g} | {audit['original_native_cap']:.17g} | {audit['current_native_margin']:.12g} |

目前该项通过，原能量上限与幅度上限平方的精确来源已核对。若另外七项选定失败侧的仿射余量均修复为非负，则原侧98余量必须≤加权基准余量/其证明乘子<0；其能量上限仿射违反量至少为 **{audit['minimum_side98_affine_energy_upper_violation_if_other_seven_repaired']:.15g}**。

这个下界是能量侧余量，不能当作原生幅度误差超量；它只适用于修复所列七侧的存储一阶模型，不是任一单项修复必然伤害嘴部，也不是真实有限参数步的退化保证。旧六列左臂证明仍保留其原适用范围，新证据没有放松任何已有保护。

## 独立复核、资源与决策

主程序用精确分数消元细化乘子；独立程序从原上下界及当前值重建八行七列矩阵，对八个7×7余子式各作5040项排列展开，得到相同精确乘子、七列零残差和负基准余量。同时重新核对嘴部原生指标来源及23个旧方向的测量优先级。

数值协议在执行前固定：SciPy1.13.1、HiGHS双单纯形、20秒/10000迭代上限、原始与对偶容差1e−9、原始行列正缩放、最多一次调用。只在原未缩放精确条件通过后接受证明。

CPU分析{result['CPU_seconds']:.3f}秒、守护全程{outcome['owner_seconds']:.3f}秒，峰值{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄已独立复核关闭。本轮未启动GPU或模型，未作新参数微分。

暂不构造修正点。剩余16个既有方向按新证明的旧锚点绝对投影排序，第10方向（右手指接缝jerk梯度）优先，已固定[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)。旧投影仅用于测量排序；该方向在当前点的响应仍未知，没有作为新列加入矩阵，也不保证解决冲突。

真实质量保持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化均保留。证明精确性只针对保存的 Float64 七列导数与原精确界，未认证真实导数误差，不代表真实非线性网络全局或有限步无解。本轮未修改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[精确八侧证明](exact_full_conjunction_seven_current_columns_obstruction_v1.json)、[独立5040项展开与原生来源复核](independent_full_conjunction_certificate_readback_v1.json)、[预先固定CPU协议](CPU_plan_v1.json)、[唯一数值发现](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一方向排序](remaining16_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E492七方向完整原保护CPU分析完成**：全11970侧的一次证明乘子LP及原分数/独立5040项余子式复核，'
        '得到八侧精确冲突；七列加权导数全0、基准余量−2.892829e−5。包含当前已通过的嘴部整段能量上限：'
        '修复另七项选定失败侧会破坏该存储一阶保护，非真实网络全局或有限步无解。'
        'CPU2.219秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备既有第10方向。'
        '见[八侧证明与嘴部整段保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E492七方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-492 |' not in raw and raw.count(b'| E-491 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-492 | E470当前七列完整原界CPU分析 | 全11970侧的一次证明乘子LP、原分数及独立5040项余子式 | '
        '八侧精确冲突含已通过嘴部整段能量上限，修复另七选定失败侧必破坏该一阶保护 | '
        '[完整证明与嘴部原保护](../'+NS+'/result_summary_zh.md) | '
        '只限保存的七列模型，非有限步或全局无解；163/173不变 | '
        '资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备第10方向 |')
    path.write_bytes(raw.replace(b'| E-491 |',(row+nl).encode('utf8')+b'| E-491 |',1))
    print('Published E492 exact seven-column obstruction and passed full-mouth guard')


if __name__=='__main__':main()
