# -*- coding: utf-8 -*-
"""Publish the independently verified six-column full-system obstruction."""
from pathlib import Path
from fractions import Fraction
import json

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e489_six_current_column_feasibility_20261020'


def main():
    read = lambda name: json.loads((ROOT / NS / name).read_bytes())
    result = read('CPU_result_v1.json')
    audit = read('independent_full_conjunction_certificate_readback_v1.json')
    outcome = read('CPU_owned_outcome_v1.json')
    proof = read('exact_full_conjunction_six_current_columns_obstruction_v1.json')
    discovery = read('one_full_conjunction_dual_discovery_v1.json')
    assert result['new_solver_calls'] == 1 and outcome['resources_closed']
    assert audit['exact_column_residuals'] == ['0'] * 6
    assert proof['currently_passed_sides_in_proof'] == [56]
    assert discovery['parameter_coordinate_variables'] == 0
    labels = {
        25: '10–20帧左臂能量下限', 33: '20–30帧整体面部能量下限',
        56: '30–40帧左臂能量上限', 60: '30–40帧右臂能量上限',
        258: '左指内部姿态误差上限', 302: '右指接缝速度误差上限',
        8627: '第27帧eyeLookDownRight原坐标下限（零基索引）',
    }
    report = '''# E489：六方向联合模型仍不可行，定位到已通过的左臂保护

同一 E470 参数点上，已实测的第6、21、9、20、1、13六方向仍不足以同时满足全部原保护条件。本轮找到并独立核验了一个包含七项原保护的精确冲突证明，其中一项是目前已经通过的30–40帧左臂能量上限。

具体含义是：在保存的六列一阶仿射模型内，如果修复证明中另外六项失败条件，就必然突破这项左臂能量上限。第13方向对右臂和眼部的有利局部响应，因此仍不能作为构造可接纳修正点的依据。

## 从失败项搜索扩展到全部原保护

先枚举11项当前失败侧的全部330个七侧组合，未找到满秩精确证书。没有把“没找到证明”解释为可行。

随后在启动前固定全部11970项合取保护、六列当前响应和数值协议，只执行一次 CPU 线性规划来搜索非负证明乘子。没有修正参数坐标变量，没有选择参数系数、步长或新 OR 见证。此调用准确计为 **1次求解器调用**；它求的是证明乘子，不是训练损失权重或参数修正系数。

数值搜索使用已安装的 SciPy 1.13.1 / HiGHS 双单纯形，时间上限20秒、迭代上限10000，原始及对偶容差均为1e−9。正的行列缩放、目标和约束、运行库及输入摘要均在执行前固定；数值容差仅用于发现支持集，不用于科学结论验收。

从全部原保护中找到以下七侧后，使用原始未缩放的精确分数重新计算证明：

| 原侧编号 | 原保护项 | 当前状态 | 非负证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side = row['original_side_index']
        report += '| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(
            side, labels[side], '失败' if row['failed'] else '通过',
            row['proof_multiplier_float'], float(Fraction(row['current_exact_slack'])))
    report += f'''
七个乘子精确相加为1，对六列的加权导数精确为 **[0,0,0,0,0,0]**，当前加权基准余量为 **{proof['weighted_base_slack_float']:.15g} < 0**。若七项仿射余量都非负，其非负加权和也应非负，与该恒定负值矛盾。

这七项是原始合取条件的子集，因此已足以排除保存的六列模型；增加其余保护或任意7组 OR / 13680个备选也无法消除该矛盾。证明没有使用人为参数系数半径。表内余量来自不同物理量，不能把加权值大小当作质量分数或与前轮证明比较改善幅度。

## 新定位：修复失败项会碰到一项已通过保护

原侧56追溯到原生指标 `amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/left_arm`：

| 原生指标当前值 | 原上限 | 当前余量 |
|---:|---:|---:|
| {audit['current_native_value']:.17g} | {audit['original_native_cap']:.17g} | {audit['current_native_margin']:.12g} |

当前该项确实通过。其能量上限与原幅度上限平方的精确关系已独立复核，未添加或收紧保护。

记七侧仿射余量为 s_i、非负证明乘子为 w_i，加权基准余量为 b。由于六列响应全部被消去，恒有 Σw_i s_i=b。若其余选定六项失败侧均修复为非负，则 s_56≤b/w_56<0，即左臂能量上限的仿射违反量至少为 **{audit['minimum_side56_affine_energy_upper_violation_if_other_six_repaired']:.15g}**。

该数值的单位是能量侧余量，不能当作原生幅度误差的超量。这是对“修复这六项”的条件性一阶结论，不是任何单项修复都会伤害左臂，也不是真实网络有限步的违反下界。

## 独立复核及资源

主程序以精确分数消元细化证明；独立程序重新读取原上下界和当前值，对七个6×6行列式各作720项排列展开，得到完全相同的精确乘子、六列零残差和严格负基准余量。同时核验已通过保护的原生指标来源及下一方向排序。

原173项指标上限、5985物理量、11970原保护侧和13680 OR备选均完整读回。CPU分析{result['CPU_seconds']:.3f}秒，守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB；原进程、Job及物理句柄均已复核关闭。本轮没有 GPU、模型调用、参数微分、参数点或训练更新。

## 决策与下一步

暂不在六列模型上生成修正点。剩余17个既有方向中，按新证明的旧锚点绝对投影排序，第2方向（左手指内部姿态梯度）优先。已固定[下一 CPU 准备范围](next_CPU_existing_direction_preparation_scope_v1.json)；其当前点响应尚未知，旧投影只用于决定测量顺序，没有填入当前矩阵，也不保证下一方向能解决冲突。

结论只针对保存的 Float64 六列导数和原精确界；尚未认证真实导数误差界，不代表真实非线性网络全局或有限步无解。真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及原有增益和退化保留。未修改默认推理、检查点或论文正文，未读取 sealed holdout。

证据：[精确七侧证明](exact_full_conjunction_six_current_columns_obstruction_v1.json)、[独立720项展开及原保护追溯](independent_full_conjunction_certificate_readback_v1.json)、[固定数值协议](CPU_plan_v1.json)、[唯一数值搜索](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一方向排序](remaining17_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT / NS / 'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as f:
        f.write(report)
    notice = (
        '> **2026-10-20 E489六方向完整原保护CPU分析完成**：失败侧330组合无满秩证书后，'
        '一次全11970侧证明乘子LP及原分数/独立720项行列式复核，得到七侧精确冲突；'
        '六列加权导数全0、基准余量−3.430344e−5。包含当前已通过的左臂30–40帧能量上限：'
        '若修复另六项失败侧，该一阶模型必破坏此保护。只限存储模型，非真实网络全局无解。'
        'CPU2.859秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。'
        '下一CPU准备既有第2方向。见[完整证明与已通过左臂保护]({link})。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT / file
        raw = path.read_bytes()
        assert 'E489六方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl = '\r\n' if b'\r\n' in raw else '\n'
        link = ('../' if file.startswith('paper-workbench/') else '') + NS + '/result_summary_zh.md'
        addition = (notice.format(link=link) + nl + nl).encode('utf8')
        if file == 'PROGRESS.md':
            raw = addition + raw
        else:
            i = raw.index(b'\n') + 1
            raw = raw[:i] + nl.encode() + addition + raw[i:]
        path.write_bytes(raw)
    path = ROOT / 'paper-workbench/experiments.md'
    raw = path.read_bytes()
    assert b'| E-489 |' not in raw and raw.count(b'| E-488 |') == 1
    nl = '\r\n' if b'\r\n' in raw else '\n'
    row = ('| E-489 | E470当前六列[6,21,9,20,1,13]完整原界CPU分析 | '
           '330失败侧组合后，一次全11970侧证明乘子LP、原分数及独立720项展开 | '
           '七侧精确冲突含已通过左臂能量上限；修复另六失败侧必违反该一阶保护 | '
           '[完整证明与已通过保护](../' + NS + '/result_summary_zh.md) | '
           '只限存储六列一阶模型，非有限步或全局无解；163/173不变 | '
           '资源闭；1次证明求解，无GPU/新点/训练；下一CPU准备第2方向 |')
    path.write_bytes(raw.replace(b'| E-488 |', (row + nl).encode('utf8') + b'| E-488 |', 1))
    print('Published E489 full six-column proof and original passed-guard conflict')


if __name__ == '__main__':
    main()
