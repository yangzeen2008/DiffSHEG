# -*- coding: utf-8 -*-
"""Record four-current-column feasibility evidence and the concrete native bottleneck."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e483_four_current_column_feasibility_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_result_v1.json');audit=read('independent_exact_obstruction_readback_v1.json')
    outcome=read('CPU_owned_outcome_v1.json');cert=read('exact_five_failed_sides_four_current_columns_obstruction_v1.json')
    face=read('shared_native_face_minimum_lineage_readback_v1.json');selection=read('remaining19_old_projection_measurement_selection_v1.json')
    assert not outcome['errors'] and audit['claim_limited_to_stored_four_column_affine_model']
    selected=cert['selected_certificate']
    labels={19:'10–20帧嘴部能量下限',25:'10–20帧左臂能量下限',60:'30–40帧右臂能量上限',
            258:'左指内部姿态误差上限',8627:'raw_face/27/11眼部坐标下限'}
    report=f'''# E483：四方向联合分析完成，定位眼部最小值保护冲突

当前第6、21、9、20四方向的一阶仿射模型仍不能同时满足全部原保护条件。第20方向确实打破了此前54组证书，但本轮在更大的必要子集中发现了新的精确冲突。

本轮仅用已保存的数据做 CPU 分析，没有运行 GPU、模型、参数微分、求解器或训练，也没有生成参数点。

## 已完成的分析

- 保留并核对173项指标原上限、5985项物理量当前值及四列响应，重建11970条原始物理侧，逐项复核13680个 OR 备选，未改变边界或选见证。
- 对11个当前失败侧枚举全部462个五侧组合，发现33组精确非负冲突证书。按固定字典序选择第一组，不按余量大小挑选。
- 独立程序从原上下界及当前矩阵重建失败侧，用24项行列式展开重新计算全部462组，并核对33组乘子、四列零残差及负余量。
- CPU计算{result['CPU_seconds']:.3f}秒，守护全程{outcome['owner_seconds']:.3f}秒，峰值{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB。原进程出生时间、退出状态、Job与物理句柄均已确认关闭。

## 为什么暂不构造修正点

选择的五侧如下，乘子只用于证明，不是修正系数或损失权重：

| 原侧编号 | 保护条件 | 非负证明乘子（近似） |
|---|---|---:|
'''
    for side,w in zip(selected['original_side_indices'],selected['multiplier_floats']):
        report+=f'| {side} | {labels[side]} | {w:.12g} |\n'
    report+=f'''
乘子精确相加为1；对四列的加权导数精确为 **[0,0,0,0]**，而当前加权基准余量为 **{selected['weighted_base_slack_float']:.15g} < 0**。任何让这五项线性余量都非负的四方向修正，都应使它们的非负加权和非负，产生矛盾。

因此，原模型的必要子集已经不一致，添加其他原界、任何 OR 选择或系数半径都不能使这个子集可行。无需调用数值优化器就能排除保存的四列仿射模型。

这不是说第20方向无效，也不是说真实网络无解：它补足了旧四项冲突所缺的信息，而完整约束暴露出新的五项冲突。

## 卡点具体落在哪里

本次枚举出的33组证书都包含原侧8627，即 `raw_face/27/11`，通道为 **eyeLookDownRight**。坐标索引按原数据从0开始记录。

- 当前原始坐标值：`{face['current_raw_value']:.17g}`；原下界：`{face['original_raw_lower_bound']:.17g}`。
- 它是当前 `other_face` 组的唯一最小值活动坐标，对应原指标 `{face['native_metric']}`。
- 当前原指标值 `{face['current_native_value']:.17g}` 超过原上限 `{face['original_native_cap']:.17g}`，超量约 `{face['native_excess']:.12g}`。
- 已从原上下界来源追溯到该原指标及既有物理下限；这不是本轮为了阻止执行而新加的条件。
- 四列原指标导数均与该活动原始坐标导数的负值一致，已独立读回。

“33组都含同一侧”只描述本轮枚举的失败侧证据，不证明它是全模型唯一障碍，也不证明移除它就可行。本轮没有放松或删除任何原条件。

## 下一步

暂不在四列模型上选择修正系数或构造候选点。根据新证书的旧锚点投影，剩余19个既有方向中，第1方向（嘴部内部重建梯度）的绝对投影最大，约 `{selection['selected_old_projection']['old_anchor_weighted_slack_slope']:.15g}`。它只是下一项测量的优先级，不代表该方向在当前点能修复眼部或全部指标。

已保存[第1方向CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)，下一阶段先核对绑定、符号及真实历史数据回放；本轮没有启动后续 GPU 采集，既有时间授权保留。

## 结论边界

精确不可行结论只限已保存 Float64 系数构成的四列一阶模型；未认证真实导数误差界，不代表真实非线性网络的全局或有限步无解。33组证据来自同一当前点，不是33次独立实验。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11失败侧及原有增益/退化记录保留。没有新的质量提升，没有改默认推理、检查点或论文正文，未读 sealed holdout。

证据：[精确五侧证书及全部33组](exact_five_failed_sides_four_current_columns_obstruction_v1.json)、[独立462组重算](independent_exact_obstruction_readback_v1.json)、[眼部坐标与原生指标追溯](shared_native_face_minimum_lineage_readback_v1.json)、[CPU结果](CPU_result_v1.json)、[旧方向优先级](remaining19_old_projection_measurement_selection_v1.json)、[CPU原生资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E483当前四方向联合保护CPU分析完成**：原173/5985/11970侧/13680 OR读回；462个五侧组合中33组精确冲突，独立重算通过。'
        '四列加权导数[0,0,0,0]、基准余量−4.947888e−5，存储的四列仿射模型仍不可行。33组都含eyeLookDownRight原坐标下界，已追溯到当前other_face/min原指标失败。'
        '仅CPU约1.453秒、资源闭，非真实网络全局无解；163/173不变，无新点/求解/训练。下一CPU准备既有第1方向。见[精确冲突与眼部指标定位]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E483当前四方向联合保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-483 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    row='| E-483 | E470当前四列[6,21,9,20]原保护联合可行性CPU分析 | 全部原界及462个五侧组合精确检查 | 33组四列零残差/负余量证书；共享眼部坐标侧追溯到原other_face/min失败；独立复核、资源闭 | [四列精确冲突与眼部定位](../'+NS+'/result_summary_zh.md) | 只限存储的一阶模型，不是全局非线性无解；163/173不变 | 暂不构造点；下一CPU准备已有第1方向，无GPU/求解/训练 |'
    raw=raw.replace(b'| E-482 |',(row+nl).encode('utf8')+b'| E-482 |',1);path.write_bytes(raw)
    print('Published E483 exact four-column obstruction and native eye minimum lineage')


if __name__=='__main__':main()
