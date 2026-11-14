# -*- coding: utf-8 -*-
"""Publish the exact eight-column obstruction involving three passed guards."""
from pathlib import Path
from fractions import Fraction as F
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e495_eight_current_column_feasibility_20261020'


def main():
    read=lambda name:json.loads((ROOT/NS/name).read_bytes())
    result=read('CPU_result_v1.json');proof=read('exact_full_conjunction_eight_current_columns_obstruction_v1.json')
    audit=read('independent_full_conjunction_certificate_readback_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    assert result['new_solver_calls']==1 and outcome['resources_closed'] and not outcome['errors']
    assert audit['exact_column_residuals']==['0']*8 and audit['currently_passed_sides_in_proof']==[88,98,111]
    assert result['next_existing_direction_index']==4
    labels={25:'10–20帧左臂能量下限',33:'20–30帧整体面部能量下限',60:'30–40帧右臂能量上限',
        88:'50–60帧左臂能量上限',98:'0–60帧嘴部整段能量上限',111:'0–60帧右指整段能量下限',
        228:'左指内部jerk误差上限',258:'左指内部姿态误差上限',8627:'第27帧eyeLookDownRight原坐标下限（零基索引）'}
    report='''# E495：八方向模型仍不可行，冲突涉及三项已通过保护

同一 E470 参数点上的八方向 **[6,21,9,20,1,13,2,10]** 仍不能同时满足全部原条件。对完整原保护的 CPU 分析找到九侧精确冲突，独立整数及分数核验均通过。

这次证明含六项当前失败条件和三项已通过保护：末段左臂能量上限、嘴部整段能量上限、右手指整段能量下限。在保存的八列一阶模型中，若修复所列六项失败条件，三项已通过保护中至少一项必然失败。证明没有确定其中哪一项必然失败，也没有证明三项都会失败。

因此，第10方向打破上轮嘴部证明后，仍不足以据此生成可接纳的修正点。本轮没有GPU、模型调用、参数微分、修正参数点或训练。

## 全部原界及九侧精确证明

八列当前响应逐项对回各自的真实采集文件；原173指标的当前值、原上限及双向响应，5985物理量、11970精确保护侧、7组 OR / 13680备选全部保留。未混入旧锚点响应，未改原界，未选择新 OR 见证。

只执行一次预先固定的 CPU 线性规划寻找非负证明乘子，参数坐标变量为0。随后在原始未缩放精确分数上细化并验收，数值容差不用于接受结论。实际计数为 **1次证明求解器调用、0个参数点、0次训练更新**。

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side=row['original_side_index']
        report+='| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side,labels[side],
            '失败' if row['failed'] else '通过',row['proof_multiplier_float'],float(F(row['current_exact_slack'])))
    report+=f'''
九个乘子严格为正、精确和为1；八列的加权导数精确为 **[0,0,0,0,0,0,0,0]**，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**。九项仿射余量不可能同时非负，因此必要的合取条件子集已经排除保存的八列模型，任意 OR 扩展也无法消除矛盾。本证明没有使用人为参数系数半径。

乘子是证明系数，不是损失权重、修正系数或推荐步长。各侧物理单位不同，加权值大小不能当作质量分数，也不能据此与前轮比较质量改善。

## 三项已通过保护及原生指标来源

| 原保护侧 | 原生幅度误差当前值 | 原上限 | 当前原生余量 |
|---|---:|---:|---:|
'''
    for row in audit['passed_native_lineages']:
        report+='| {} | {:.17g} | {:.17g} | {:.12g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['current_native_margin'])
    report+='''
三项原能量界均独立追溯到原生幅度误差上限：原侧88和98来自上幅度界的平方，111来自下幅度界的平方。右指整段能量下限保护动作强度，不能通过把动作压得过小来绕开原条件。这三项目前仍通过；本轮没有采取实际修正步。

设六项失败侧的仿射余量修复为非负。九侧加权和恒等于严格负的基准余量，因此三项已通过保护的加权仿射余量之和必须更小或相等，至少有一项变为负值。这个条件性结论只适用于所列六项修复和保存的一阶模型；不将加权量解释为某项原生幅度误差的违反下界。

## 独立复核、资源与下一步

主程序以 Fraction 消元细化证明。独立程序从原界和当前值重建矩阵，对各行作正的分母消除，使用整数 Bareiss 算法计算九个8×8有符号余子式，每次整除均核验，再精确还原缩放并归一化。结果与主程序的九个乘子、八列零残差、严格负余量完全相同，无需再次调用数值求解器。

同时核对三项保护的原生指标来源、原始输入未变、原CPU资源关闭及23个旧方向的优先级投影。数值发现协议在执行前固定：SciPy1.13.1 / HiGHS双单纯形、20秒和10000迭代上限、原始及对偶容差1e−9、最多一次调用；最终结论由原精确条件决定。
'''
    report+=f'''
CPU分析{result['CPU_seconds']:.3f}秒、守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄均已独立复核关闭。

暂不构造修正点。剩余15个既有方向按新证明的旧锚点绝对投影排序，第4方向（左手指接缝姿态梯度）优先，已固定[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)。旧投影仅用于排序；当前点响应仍未知，没有作为新列移入当前矩阵，也不保证解决冲突。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。精确性只针对保存的 Float64 八列导数和原精确界，未认证真实导数误差界，不代表真实非线性网络全局或有限步无解。未修改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[九侧精确证明](exact_full_conjunction_eight_current_columns_obstruction_v1.json)、[独立整数余子式及三项原生来源复核](independent_full_conjunction_certificate_readback_v1.json)、[固定CPU协议](CPU_plan_v1.json)、[唯一数值发现](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一测量排序](remaining15_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E495八方向完整原保护CPU分析完成**：全11970侧的一次证明乘子LP与独立整数Bareiss余子式复核，'
        '得到九侧精确冲突；八列导数加权全0、余量−1.396132e−5。修复所列六项失败侧，已通过的末段左臂/嘴部整段上界及右指整段能量下界中至少一项在存储一阶模型内必失败，未确定单项、非全局或有限步无解。'
        'CPU2.453秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备第4方向。'
        '见[九侧证明与三项已通过保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E495八方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-495 |' not in raw and raw.count(b'| E-494 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-495 | E470当前八列完整原界CPU分析 | 一次全11970侧证明乘子LP、独立整数Bareiss余子式及三项原生来源 | '
        '九侧精确冲突：修复六失败侧，三项已通过保护至少一项必在存储一阶模型内失败 | '
        '[九侧证明与三项原保护](../'+NS+'/result_summary_zh.md) | '
        '非真实网络全局或有限步无解，163/173不变 | 资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备第4方向 |')
    path.write_bytes(raw.replace(b'| E-494 |',(row+nl).encode('utf8')+b'| E-494 |',1))
    print('Published E495 exact eight-column obstruction with three passed protections')


if __name__=='__main__':main()
