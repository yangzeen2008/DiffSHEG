# -*- coding: utf-8 -*-
"""Publish exact eleven-column original-guard obstruction and native lineages."""
from pathlib import Path
from fractions import Fraction as F
import json
ROOT=Path(__file__).resolve().parents[1];NS='logs/e504_eleven_current_column_feasibility_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_result_v1.json');proof=read('exact_full_conjunction_eleven_current_columns_obstruction_v1.json')
    audit=read('independent_full_conjunction_certificate_readback_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    scope=read('next_CPU_existing_direction_preparation_scope_v1.json')
    assert result['new_solver_calls']==1 and not outcome['errors'] and outcome['resources_closed']
    assert audit['exact_column_residuals']==['0']*11 and audit['currently_passed_sides_in_proof']==[14,88,98,111,266]
    assert result['next_existing_direction_index']==16 and scope['selected_existing_direction']['direction_sign']==1
    labels={14:'0–10帧右指能量上限',19:'10–20帧嘴部能量下限',25:'10–20帧左臂能量下限',
        33:'20–30帧整体面部能量下限',60:'30–40帧右臂能量上限',88:'50–60帧左臂能量上限',
        98:'0–60帧嘴部整段能量上限',111:'0–60帧右指整段能量下限',228:'左指内部jerk误差上限',
        258:'左指内部姿态误差上限',266:'左臂接缝姿态误差上限',8627:'第27帧eyeLookDownRight原坐标下限（零基索引）'}
    report='''# E504：十一方向模型仍不可行，右指前10帧保护参与十二侧冲突

同一 E470 参数点上，十一方向 **[6,21,9,20,1,13,2,10,4,22,0]** 仍不能同时满足全部原条件。完整 CPU 分析找到十二侧精确冲突，独立整数余子式及原生指标来源复核通过。

证明包括七项当前失败条件和五项已通过保护；刚核验的右手指前10帧幅度保护也参与其中。在保存的十一列一阶模型中，若修复所列七项失败条件，所列五项已通过保护至少一项必然失败，未指定是哪一项，也不声称五项都会失败。因此暂不生成修正点。

## 完整原条件与精确证明

173原生指标的当前值、原上限和双向响应，5985物理量、11970精确保护侧、7组 OR / 13680备选全部读回。十一列逐项对回真实采集文件；没有移接未测旧列、修改原界或选择新 OR 见证。

仅执行一次预先固定的 CPU 线性规划搜索非负证明乘子，参数坐标变量为0；数值发现后在原未缩放精确分数上验收。实际计数为 **1次证明求解器调用、0个参数点、0次训练更新**。

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side=row['original_side_index']
        report+='| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side,labels[side],
            '失败' if row['failed'] else '通过',row['proof_multiplier_float'],float(F(row['current_exact_slack'])))
    report+=f'''
十二个乘子严格为正、精确和为1；十一列加权导数精确为 **[0,0,0,0,0,0,0,0,0,0,0]**，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**，与十二项仿射余量同时非负矛盾。这个原始合取条件的必要子集已排除保存的十一列模型，任何 OR 扩展也不能消除矛盾。本证明未引入人为参数系数半径。

证明乘子不是损失权重、修正系数或推荐步长。各侧单位不同，加权值不是质量分数；不同轮次的保护项数量和加权值不能用于比较质量改善。

## 五项已通过保护的原生来源

| 原保护侧 | 当前原生指标值 | 原上限 | 当前原生余量 |
|---|---:|---:|---:|
'''
    for row in audit['passed_native_lineages']:
        report+='| {} | {:.17g} | {:.17g} | {:.12g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['current_native_margin'])
    report+='''
14、88、98的能量上限精确来自原幅度上限平方，111的能量下限来自原幅度下限平方；266则直接来自左臂接缝姿态 MSE 的原上限，当前值也与原生指标相同。上述原上限均未改变。

若所列七个失败侧的仿射余量全部修复为非负，则五项已通过保护的加权仿射余量之和必须≤上述严格负值，故至少一项变负。这只针对所列七项修复和存储一阶模型，不能指定某项必然失败，也不是真实有限步退化下界。右指前10帧上界与整段下界同时保留，原动作强度条件未因求解被删除。

## 独立复核、资源与下一步

主程序以 Fraction 消元细化证明；独立程序从原界及当前值重建十二行十一列矩阵，正向清除行分母，使用整数 Bareiss 算法计算十二个11×11有符号余子式并核验每次整除，恢复缩放并归一化后，与主程序乘子、十一列零残差和负基准余量完全一致。四项幅度来源、一个直接 MSE 来源及23个旧方向的优先级均独立复核通过。

数值发现协议在执行前固定：SciPy1.13.1 / HiGHS双单纯形，20秒/10000迭代上限，原始及对偶容差1e−9，最多一次调用。数值容差只用于发现支持集，结论依靠原精确条件。
'''
    report+=f'''
CPU分析{result['CPU_seconds']:.3f}秒、守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄已独立复核关闭。本轮没有GPU、模型调用或新参数微分。

剩余12个既有方向按新证明的旧锚点绝对投影排序，**第16方向（左手指内部加速度梯度）**优先，已固定[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)。原始归一化及沿已有方向朝向均为+1，当前点响应仍未知。旧投影只用于测量排序，没有填入当前矩阵，也不保证解决冲突。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。精确性只针对保存的 Float64 十一列导数与原精确界，未认证真实导数误差，不代表真实非线性网络全局或有限步无解。未修改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[十二侧精确证明](exact_full_conjunction_eleven_current_columns_obstruction_v1.json)、[独立整数余子式及五项原生来源](independent_full_conjunction_certificate_readback_v1.json)、[固定CPU协议](CPU_plan_v1.json)、[唯一数值发现](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一测量排序](remaining12_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E504十一方向完整原保护CPU分析完成**：全11970侧的一次证明乘子LP、独立整数余子式和五项原生来源复核，'
        '得到十二侧精确冲突；十一列导数加权全0、余量−6.205850e−6。修复所列七失败侧，五项已通过保护至少一项在存储一阶模型内失败，含右指前10帧幅度上界；未指定单项，非全局或有限步无解。'
        'CPU3.110秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备第16方向（左指内部加速度梯度）。'
        '见[十二侧证明与五项已通过保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E504十一方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-504 |' not in raw and raw.count(b'| E-503 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-504 | E470当前十一列完整原界CPU分析 | 一次全11970侧证明乘子LP、独立整数余子式和四幅度/一MSE来源 | '
        '十二侧精确冲突：修复七失败侧，五项已通过保护至少一项在存储模型内失败，含右指前10帧上界 | '
        '[十二侧证明与五项原保护](../'+NS+'/result_summary_zh.md) | '
        '非真实网络全局或有限步无解，163/173不变 | 资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备第16方向 |')
    path.write_bytes(raw.replace(b'| E-503 |',(row+nl).encode('utf8')+b'| E-503 |',1))
    print('Published E504 exact eleven-column obstruction and five original passed guards')


if __name__=='__main__':main()
