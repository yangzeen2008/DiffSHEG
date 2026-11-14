# -*- coding: utf-8 -*-
"""Publish exact ten-column obstruction, three passed guards and next priority."""
from pathlib import Path
from fractions import Fraction as F
import json
ROOT=Path(__file__).resolve().parents[1];NS='logs/e501_ten_current_column_feasibility_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_result_v1.json');proof=read('exact_full_conjunction_ten_current_columns_obstruction_v1.json')
    audit=read('independent_full_conjunction_certificate_readback_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    scope=read('next_CPU_existing_direction_preparation_scope_v1.json')
    assert result['new_solver_calls']==1 and not outcome['errors'] and outcome['resources_closed']
    assert audit['exact_column_residuals']==['0']*10 and audit['currently_passed_sides_in_proof']==[88,98,111]
    assert result['next_existing_direction_index']==0 and scope['selected_existing_direction']['direction_sign']==1
    labels={19:'10–20帧嘴部能量下限',25:'10–20帧左臂能量下限',33:'20–30帧整体面部能量下限',
        60:'30–40帧右臂能量上限',88:'50–60帧左臂能量上限',98:'0–60帧嘴部整段能量上限',
        111:'0–60帧右指整段能量下限',228:'左指内部jerk误差上限',258:'左指内部姿态误差上限',
        262:'右指内部姿态误差上限',8627:'第27帧eyeLookDownRight原坐标下限（零基索引）'}
    report='''# E501：十方向模型仍不可行，三项已通过保护参与十一侧冲突

同一 E470 参数点上，已实测的十方向 **[6,21,9,20,1,13,2,10,4,22]** 仍不能同时满足全部原条件。完整 CPU 分析找到十一侧精确冲突，独立整数余子式和原生指标来源复核通过。

证明包含八项当前失败条件和三项已通过保护：末段左臂能量上限、嘴部整段能量上限、右手指整段能量下限。在保存的十列一阶模型中，若修复所列八项失败条件，三项已通过保护至少一项必然失败；未指定是哪一项，也不代表三项都会失败。因此暂不生成修正点。

第22方向打破上轮特定证明的结果保留；新冲突说明旧证明失效仍不足以推出全系统可行。两轮证明涉及的条件和乘子不同，保护项数量及加权值不能用来比较质量。

## 完整原界及十一侧证明

173原生指标的当前值、原上限与双向响应，5985物理量、11970精确合取保护侧、7组 OR / 13680备选均完整读回。十列逐项对回各自的真实采集文件，不混入未实测的旧锚点响应，不改变原界或选择新 OR 见证。

本轮只执行一次预先固定的 CPU 线性规划发现非负证明乘子，随后在原始未缩放精确分数上验收。参数坐标变量为0，实际计数为 **1次证明求解器调用、0个参数点、0次训练更新**。

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side=row['original_side_index']
        report+='| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side,labels[side],
            '失败' if row['failed'] else '通过',row['proof_multiplier_float'],float(F(row['current_exact_slack'])))
    report+=f'''
十一个乘子严格为正、精确和为1；十列加权导数精确为 **[0,0,0,0,0,0,0,0,0,0]**，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**，与十一项仿射余量同时非负矛盾。因此原始合取条件的这个必要子集已排除保存的十列模型，任何 OR 扩展都不能消除该矛盾。本证明未引入人为参数系数半径。

证明乘子不是损失权重、修正系数或推荐步长；各侧单位不同，加权值不是质量分数。

## 三项已通过保护的原生来源

| 原保护侧 | 当前原生幅度误差 | 原上限 | 当前原生余量 |
|---|---:|---:|---:|
'''
    for row in audit['passed_native_lineages']:
        report+='| {} | {:.17g} | {:.17g} | {:.12g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['current_native_margin'])
    report+='''
原侧88和98的能量上限精确来自原幅度上限平方，111的能量下限来自原幅度下限平方。三项目前均通过，原生指标上限未改变。

若所列八项失败侧的仿射余量全部修复为非负，则三项已通过保护的加权仿射余量之和必须≤上述严格负值，因此至少一项变负。这是存储一阶模型的条件性结论，不是任一单项修复必然伤害某个区域，也不能指定某项原生误差的有限步违反下界。

## 独立复核、资源和下一步

主程序以 Fraction 消元细化证明。独立程序从原界和当前值重新构造十一行十列矩阵，正向清除行分母，使用整数 Bareiss 算法计算十一个10×10有符号余子式并核对每次整除，精确恢复缩放和归一化后，与主程序的乘子、十列零残差和负余量完全一致。三项原生指标来源和23个旧方向的优先级也独立重算通过。

独立复核入口首启时模块名接线有误，已修正后完成复核；没有重跑数值发现或启动GPU。数值发现协议在执行前固定为 SciPy1.13.1 / HiGHS双单纯形，20秒/10000迭代上限，原始及对偶容差1e−9，最多一次调用；最终结论依据原精确条件。
'''
    report+=f'''
CPU分析{result['CPU_seconds']:.3f}秒、守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄已独立核验关闭。本轮没有GPU、模型调用或新参数微分。

剩余13个既有方向按新证明的旧锚点绝对投影排序，**0号方向（右手指前10帧能量梯度）**优先，已固定[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)。原始归一化与已有方向朝向均为+1，当前点响应仍未知。旧投影仅用于测量排序，没有填入当前矩阵，也不保证消除冲突。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。证明精确性只针对保存的 Float64 十列导数和原精确界，未认证真实导数误差，不代表真实非线性网络全局或有限步无解。未修改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[十一侧精确证明](exact_full_conjunction_ten_current_columns_obstruction_v1.json)、[独立整数余子式及三项原生来源](independent_full_conjunction_certificate_readback_v1.json)、[固定CPU协议](CPU_plan_v1.json)、[唯一数值发现](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一方向排序](remaining13_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E501十方向完整原保护CPU分析完成**：全11970侧的一次证明乘子LP、独立整数余子式及三项原生来源复核，'
        '得到十一侧精确冲突；十列导数加权全0、余量−7.903303e−6。修复所列八失败侧，三项已通过保护至少一项在存储一阶模型内失败，未指定单项，非全局或有限步无解。'
        'CPU2.875秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备0号方向（右指前10帧能量梯度）。'
        '见[十一侧证明与三项已通过保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E501十方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-501 |' not in raw and raw.count(b'| E-500 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-501 | E470当前十列完整原界CPU分析 | 一次全11970侧证明乘子LP、独立整数余子式及三项原生来源 | '
        '十一侧精确冲突：修复八失败侧，三项已通过保护至少一项在存储模型内失败 | '
        '[十一侧证明与三项原保护](../'+NS+'/result_summary_zh.md) | '
        '非真实网络全局或有限步无解，163/173不变 | 资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备0号方向 |')
    path.write_bytes(raw.replace(b'| E-500 |',(row+nl).encode('utf8')+b'| E-500 |',1))
    print('Published E501 exact ten-column obstruction and three original passed guards')


if __name__=='__main__':main()
