# -*- coding: utf-8 -*-
"""Publish exact five-column feasibility evidence and the arm-eye conflict trace."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e486_five_current_column_feasibility_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_result_v1.json');audit=read('independent_exact_obstruction_readback_v1.json')
    outcome=read('CPU_owned_outcome_v1.json');cert=read('exact_six_failed_sides_five_current_columns_obstruction_v1.json')
    pair=read('shared_right_arm_and_eye_native_lineage_readback_v1.json');selection=read('remaining18_old_projection_measurement_selection_v1.json')
    assert not outcome['errors'] and audit['claim_limited_to_stored_five_column_affine_model']
    selected=cert['selected_certificate'];arm=pair['right_arm'];eye=pair['eye']
    labels={19:'10–20帧嘴部能量下限',33:'20–30帧整体面部能量下限',60:'30–40帧右臂能量上限',
            252:'右指整段姿态误差上限',258:'左指内部姿态误差上限',8627:'raw_face/27/11眼部坐标下限'}
    report=f'''# E486：五方向联合分析完成，定位右臂与眼部保护耦合

当前第6、21、9、20、1五方向的一阶仿射模型仍不能同时满足全部原保护条件。第1方向补足了上一轮五项冲突所缺的信息，但新的六项必要条件形成了精确冲突。

本轮仅用已有数据做 CPU 分析，没有启动 GPU、模型、参数微分、数值求解器或训练，没有生成修正参数点。

## 联合分析及精确证明

原173项指标上限、5985物理量当前值和五列响应、11970原始物理侧及13680 OR备选均已保留并核对，未选新见证、未改变原界。

在11个当前失败侧中枚举全部462个六侧组合，找到22组精确非负冲突证书。按固定字典序选第一组：

| 原侧编号 | 当前失败保护项 | 非负证明乘子（近似） |
|---|---|---:|
'''
    for side,w in zip(selected['original_side_indices'],selected['multiplier_floats']):
        report+=f'| {side} | {labels[side]} | {w:.12g} |\n'
    report+=f'''
六个乘子精确相加为1；对当前五列的加权导数精确为 **[0,0,0,0,0]**，而当前加权基准余量为 **{selected['weighted_base_slack_float']:.15g} < 0**。任何让这六项仿射余量同时非负的修正，都会使其非负加权和非负，与该精确负值矛盾。

因此，仅这六项必要条件已排除保存的五列仿射模型。加入其他保护项、任意 OR 选择或系数半径不能使这个必要子集可行。这里没有使用“求解器失败”代替数学证明，也没有选择修正系数或步长。

## 比上一轮更具体的卡点

本次22组证书全部同时包含原侧60和8627：

| 原生指标 | 当前值 | 原上限 | 当前超量 |
|---|---:|---:|---:|
| 30–40帧右臂幅度绝对误差 | {arm['current_native_value']:.15g} | {arm['original_native_cap']:.15g} | {arm['native_excess']:.12g} |
| other_face组最小值绝对误差 | {eye['current_native_value']:.15g} | {eye['original_native_cap']:.15g} | {eye['native_excess']:.12g} |

眼部原侧对应 `eyeLookDownRight`、当前唯一活动坐标 `raw_face/27/11`。右臂能量上界已精确追溯到原幅度指标的上限平方；眼部下界已追溯到原最小值指标。两项都是原有指标，未添加新限制。

沿既有第1方向的正朝向，右臂原指标导数为 `{pair['direction01_positive_arm_native_derivative']:.15g}`，眼部原指标导数为 `{pair['direction01_positive_eye_native_derivative']:.15g}`。也就是说，这一朝向的一阶响应有利于右臂，却不利于眼部；反向则相反。这是方向响应，不是实际有限步已经改善或恶化质量。

已对全部五方向核对右臂能量到原生幅度误差的链式导数，以及眼部活动坐标到原生最小值误差的符号关系，使用原数值标准。

“两侧出现在全部22组中”只描述本轮枚举的失败侧证据，不代表它们是全系统唯一障碍，也不证明删除任何一侧后模型可行。本轮未删除或放宽任何保护。

## 验证及资源

- 主程序使用精确分数消元计算余子式和非负零空间证明；独立程序从原始上下界及当前矩阵重新计算全部462组，以120项行列式展开复核22组精确证书、五列零残差和负基准余量。
- CPU计算{result['CPU_seconds']:.3f}秒，守护全程{outcome['owner_seconds']:.3f}秒，峰值{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB。原CPU进程出生时间、退出状态、Job及物理句柄均复核关闭。
- 22组证据来自同一个参数点和同一组当前导数，不是22次独立实验。

## 决策和下一步

暂不在五列模型上生成修正点。剩余18个既有方向按新证书的旧锚点投影排序，第13方向（右臂内部姿态梯度）的绝对投影最大，约 `{selection['selected_old_projection']['old_anchor_weighted_slack_slope']:.15g}`。该旧值只用于选择下一项未知的当前点测量，不能当作当前效果或成功保证。

已固定[第13方向CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)，下一阶段先核对绑定、符号及真实历史 JVP 回放；本轮不启动后续 GPU 采集，既有时间授权保留。

精确无解结论只针对保存的 Float64 五列一阶模型，未认证真实导数误差界，不代表真实非线性网络全局或有限步无解。真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11失败侧及原有增益和退化保留；未改变默认推理、检查点或论文正文，未读 sealed holdout。

证据：[精确六侧及全部22组证书](exact_six_failed_sides_five_current_columns_obstruction_v1.json)、[独立462组重算](independent_exact_obstruction_readback_v1.json)、[右臂和眼部原生指标追溯](shared_right_arm_and_eye_native_lineage_readback_v1.json)、[CPU结果](CPU_result_v1.json)、[原生资源清理](CPU_owned_outcome_v1.json)、[下一测量优先级](remaining18_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E486当前五方向联合保护CPU分析完成**：原173/5985/11970侧/13680 OR读回；462个六侧组合中22组精确冲突，独立120项行列式重算通过。'
        '五列加权导数精确[0,0,0,0,0]、基准余量−7.791145e−5，保存的五列仿射模型不可行；22组均含右臂能量上界及眼部下界，原生指标追溯通过。'
        '仅CPU约1.954秒、资源闭，真实163/173不变，无新点/求解/训练，非真实网络全局无解；下一CPU准备第13方向。见[精确证明及右臂眼部耦合]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E486当前五方向联合保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-486 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    row='| E-486 | E470当前五列[6,21,9,20,1]联合原保护可行性CPU分析 | 原界全量读回及462个六侧组合 | 22组精确五列零残差/负余量证书；全部共享右臂/眼部两原侧，独立复核、资源闭 | [五列精确冲突与原生指标耦合](../'+NS+'/result_summary_zh.md) | 只限保存的一阶模型，非全局非线性无解；163/173不变 | 暂不构造点，下一CPU准备第13方向，无GPU/求解/训练 |'
    raw=raw.replace(b'| E-485 |',(row+nl).encode('utf8')+b'| E-485 |',1);path.write_bytes(raw)
    print('Published E486 exact five-column obstruction and original arm-eye gate lineage')


if __name__=='__main__':main()
