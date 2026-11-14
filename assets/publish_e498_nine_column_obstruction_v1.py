# -*- coding: utf-8 -*-
"""Publish exact nine-column obstruction and five passed native guard lineages."""
from pathlib import Path
from fractions import Fraction as F
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e498_nine_current_column_feasibility_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_result_v1.json');proof=read('exact_full_conjunction_nine_current_columns_obstruction_v1.json')
    audit=read('independent_full_conjunction_certificate_readback_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    scope=read('next_CPU_existing_direction_preparation_scope_v1.json')
    assert result['new_solver_calls']==1 and not outcome['errors'] and outcome['resources_closed']
    assert audit['exact_column_residuals']==['0']*9 and audit['currently_passed_sides_in_proof']==[66,88,98,111,266]
    assert result['next_existing_direction_index']==22 and scope['selected_existing_direction']['direction_sign']==-1
    labels={25:'10–20帧左臂能量下限',33:'20–30帧整体面部能量下限',66:'40–50帧嘴部能量上限',
        88:'50–60帧左臂能量上限',98:'0–60帧嘴部整段能量上限',111:'0–60帧右指整段能量下限',
        228:'左指内部jerk误差上限',258:'左指内部姿态误差上限',262:'右指内部姿态误差上限',266:'左臂接缝姿态误差上限'}
    report='''# E498：九方向模型仍不可行，证明定位五项已通过保护

同一 E470 参数点上，已实测的九方向 **[6,21,9,20,1,13,2,10,4]** 仍不能同时满足全部原条件。完整原界 CPU 分析找到十侧精确冲突，独立整数余子式及原生指标来源复核通过。

这次证明包含五项当前失败条件和五项已通过保护。新增进入证明的保护包括40–50帧嘴部幅度和左臂接缝姿态。在保存的九列一阶模型中，若修复所列五项失败条件，所列五项已通过保护至少一项必然失败；未确定是哪一项，也不声称五项都会失败。因此暂不生成修正点。

## 全部原条件及十侧证明

173原生指标当前值、原上限及双向响应，5985物理量、11970精确合取保护侧、7组 OR / 13680备选均完整读回。九列分别核对各自的真实响应文件，同一参数点、原界和当前基准值均保持一致，未填入未测旧列。

本轮只执行一次 CPU 线性规划发现非负证明乘子支持集，然后在原未缩放精确分数上验收。参数坐标变量为0；实际计为 **1次证明求解器调用、0个参数点、0次训练更新**。

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side=row['original_side_index']
        report+='| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side,labels[side],
            '失败' if row['failed'] else '通过',row['proof_multiplier_float'],float(F(row['current_exact_slack'])))
    report+=f'''
十个乘子严格为正、精确和为1；九列加权导数精确为 **[0,0,0,0,0,0,0,0,0]**，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**。这与十项仿射余量同时非负矛盾，因此原始合取条件的这个必要子集已排除保存的九列模型。任意 OR 扩展或参数系数半径不能消除该矛盾。

证明乘子不是损失权重、修正系数或推荐步长；各侧单位不同，不能把加权值大小当作质量分数或据此比较前后质量。

## 五项已通过保护的原生来源

| 原保护侧 | 当前原生指标值 | 原上限 | 当前原生余量 |
|---|---:|---:|---:|
'''
    for row in audit['passed_native_lineages']:
        report+='| {} | {:.17g} | {:.17g} | {:.12g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['current_native_margin'])
    report+='''
前四项是原幅度误差指标对应的能量界：原侧66、88、98来自上幅度界平方，111来自下幅度界平方。原侧266则直接来自左臂接缝姿态 MSE 的原上限，不是能量或幅度界；其当前值及上限都与原生指标精确相同。

若所列五个失败侧的仿射余量均修复为非负，五项已通过保护的加权仿射余量之和必须≤上述严格负基准余量，故至少有一项变负。这个条件性结论不能指定某项必然失败，也不能换算成某项原生误差的统一违反下界。右指整段能量下限仍保护动作强度，未因求解而删除或放宽。

## 复核、资源与下一步

主程序以 Fraction 消元细化证明。独立程序从原上下界及当前值重建十行九列矩阵，正向清除各行分母，以整数 Bareiss 算法独立计算十个9×9有符号余子式、核验每次整除，再精确恢复缩放和归一化。得到相同乘子、九列零残差和严格负基准余量，并复核四个幅度来源和一个直接 MSE 来源。

数值发现协议在执行前固定：SciPy1.13.1 / HiGHS双单纯形，20秒/10000迭代上限，原始及对偶容差1e−9、最多一次调用。数值容差只用于发现支持集，最终结论依靠原精确条件。
'''
    report+=f'''
CPU分析{result['CPU_seconds']:.3f}秒、守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄已独立核验关闭。本轮没有GPU、模型调用或新参数微分。

剩余14个既有方向按新证明的旧锚点绝对投影排序，第22方向（已有负组合梯度方向）优先，已固定[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)。它来自已保存的组合梯度材料，当前点响应仍未知，未新增梯度。旧投影只用于排序，没有移入当前矩阵，也不保证解决冲突。

第22方向的原始归一化符号为 **−1**，即 `Float64(-raw/normalizer)`；沿既有方向的正朝向仍为 **+1**。下一准备阶段必须分别核对这两种符号，不能复用第4方向的原始正符号。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。精确性只针对保存的 Float64 九列导数与原精确界，未认证真实导数误差，不代表真实非线性网络全局或有限步无解。未修改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[十侧精确证明](exact_full_conjunction_nine_current_columns_obstruction_v1.json)、[独立整数余子式及五项原生来源](independent_full_conjunction_certificate_readback_v1.json)、[固定CPU协议](CPU_plan_v1.json)、[唯一数值发现](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一方向排序](remaining14_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E498九方向完整原保护CPU分析完成**：全11970侧的一次证明乘子LP、独立整数Bareiss余子式及五项原生来源复核，'
        '得到十侧精确冲突；九列导数加权全0、余量−1.018931e−5。修复所列五失败侧，五项已通过保护至少一项在存储一阶模型内必失败，未指定单项，非全局或有限步无解。'
        'CPU2.656秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备既有第22组合方向，原归一化−1/已有朝向+1分别绑定。'
        '见[十侧证明与五项已通过保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E498九方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-498 |' not in raw and raw.count(b'| E-497 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-498 | E470当前九列完整原界CPU分析 | 一次全11970侧证明乘子LP、独立整数余子式及四幅度/一MSE来源 | '
        '十侧精确冲突：修复五失败侧，五项已通过保护至少一项在存储模型内失败 | '
        '[十侧证明与五项原保护](../'+NS+'/result_summary_zh.md) | '
        '非真实网络全局或有限步无解，163/173不变 | 资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备既有第22组合方向，原归一化−1 |')
    path.write_bytes(raw.replace(b'| E-497 |',(row+nl).encode('utf8')+b'| E-497 |',1))
    print('Published E498 exact nine-column obstruction and five original passed guards')


if __name__=='__main__':main()
