# -*- coding: utf-8 -*-
"""Publish real existing00 same-point JVP and eleven measured current columns."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e503_same_point_direction00_20261020';PREP='logs/e502_existing_direction00_preparation_20261020'


def main():
    read=lambda p:json.loads((ROOT/p).read_bytes())
    result=read(NS+'/eleven_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_eleven_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json');cpu=read(NS+'/CPU_review_v1.json')
    replay=read(PREP+'/CPU_real_analytic_replay_v1.json');token=read(NS+'/run_consumed_v1.json')
    inventory=read(token['resource_inventory_binding']['path']);preflight=read(PREP+'/independent_direction00_preflight_readback_v1.json')
    assert not actual['errors'] and inventory['ready'] and audit['raw_normalization_sign']==audit['existing_orientation']==1
    assert preflight['unchanged_shared_numeric_binding']['sha256']=='84e0f65ce462af85db2ba43fd6d7d969fc30707d78ede42ad95f9e2ce215edb3'
    projection=audit['current_direction00_weighted_slack_slope'];rank=result['selected_eleven_row_rank']
    still=result['old_certificate_still_proves_eleven_column_infeasibility']
    meaning=('新增0号方向对旧十一侧证明的精确加权响应非零，原十列证明不再同时消去全部十一列。'
             if not still else '旧十一侧证明仍同时消去全部十一列，其原保护冲突在新增方向后仍成立。')
    report=f'''# E503：0号方向真实同点验证完成，当前已实测十一列

0号既有方向（右手指前10帧能量梯度）在同一 E470 参数点上的真实 JVP、全部原界 CPU 复核及独立读回完成。当前实测方向为 **[6,21,9,20,1,13,2,10,4,22,0]**。

{meaning}选定十一行的精确秩为 **{rank}**。尚未检查全部十一列与所有原保护的联合可行性，真实质量仍为 **163/173**；本轮没有参数修正点或训练更新。

## 较早归档协议及方向材料

0号方向较早的历史协议没有后来新增的 `protection_numeric_plan` 材料角色，首次元数据检查因此停止，GPU尚未启动。当前设计改为显式绑定现行 E383 数值复核计划，摘要与前次真实执行完全相同；原界和验收容差未改。独立读回确认这一绑定，并对真实历史输出完整回放173指标及5985物理量，{replay['seconds']:.3f}秒通过，CPU准备资源已关闭。

原始归一化规则为 `Float64(raw/normalizer)`、符号+1，沿既有方向的采集朝向+1分别绑定。三处目录材料索引及三处历史响应索引独立核验为0，原始图 SHA、552个命名参数和归一化摘要完整核验。本轮复用已有梯度，没有重新生成梯度或改变 E470 的23个构造系数。

历史响应只用于预检，没有作为当前导数移接；本次结论来自新采集的当前点 JVP。

## 真实采集与完整原条件

- 启动前设备及空闲显存：`{inventory['nvidia_stdout'].strip()}`，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，原10240 MiB显存和16 GiB主存门槛达标。
- 13个当前原始数组与 E470 逐字节相同；9个切向量、3处历史递推和唯一60帧拼接通过；每网络800次场求值。
- 当前173指标及5985物理量响应、11970精确保护侧、7组 OR / 13680备选完成主复核及独立读回；前十列逐项保留，剩余12个旧方向仍不是当前响应。
- 原模型状态、临时点及源状态恢复核验通过，参数未更新。当前参数 VJP 伴随一致性仍未验证，也没有完整23列当前矩阵。

## 对上轮三项已通过保护冲突的影响

E501的十一侧证明包含八项失败条件和三项已通过保护：末段左臂能量上限、嘴部整段能量上限、右指整段能量下限。保留原证明乘子，本次0号方向的加权原侧余量导数为 **{projection:.15g}**，前十列的精确加权响应仍全部为0。

选定十一行精确秩为 **{rank}**，独立行分母消除及整数 Bareiss 行列式核验一致。旧证明是否仍覆盖十一列：**{still}**。这只检查旧证明对新增空间是否有效，未重新选择修正系数、步长或 OR 见证。

以下均为沿已有0号方向正朝向的原生误差导数；负值表示局部一阶误差下降，正值表示上升，不是有限参数步的实际质量变化：

| 原生指标 | 当前状态 | 当前值 | 原上限 | 0号方向误差导数 |
|---|---|---:|---:|---:|
'''
    selected=audit['selected_right_finger0_10_native']
    report+='| 右指0–10帧幅度误差 | {} | {:.17g} | {:.17g} | {:.15g} |\n'.format(
        '通过' if selected['current_passed'] else '失败',selected['current_native_value'],selected['original_native_cap'],selected['direction00_native_error_derivative'])
    labels={88:'左臂50–60帧幅度误差',98:'嘴部整段幅度误差',111:'右指整段幅度误差（含能量下界）'}
    for row in audit['passed_native_lineages']:
        report+='| {} | 通过 | {:.17g} | {:.17g} | {:.15g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['direction00_native_error_derivative'])
    report+=f'''
三项原保护目前仍通过，原上限均保留。独立程序核对十一列的右指0–10帧原生幅度导数链式关系、三项已通过保护的有符号导数，以及眼部唯一活动坐标的符号关系。没有因某一目标响应有利或旧证明失效而声称全系统可行。

## 资源与下一步

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒，GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒，实际执行器总计{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB；原GPU及CPU进程、Job及物理句柄已独立核验关闭。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。本轮没有新梯度、参数点、数值求解器调用或训练，未更改默认推理、推广检查点或读取 sealed holdout。

下一阶段仅用 CPU 检查十一列模型能否同时满足全部原条件。旧证明的新列响应或选定行满秩不代表全系统可行，也不代表真实非线性有限步安全。

证据：[实际结果](actual_outcome_v1.json)、[当前原始点及全部导数独立读回](independent_actual_current_point_response_readback_v1.json)、[当前十一列矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_00_v1.json)、[旧十一侧证明的新列响应](original_eleven_side_certificate_direction00_extension_v1.json)、[独立整数行列式及原生来源](independent_eleven_column_extension_readback_v1.json)、[下一CPU范围](next_CPU_eleven_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep=f'''# E502：0号方向CPU准备完成

原始归一化+1和已有方向朝向+1分别绑定，三处目录索引及三处历史响应索引均独立读回为0。较早协议没有数值计划角色，当前显式绑定未改变摘要的 E383 现行复核计划，独立检查通过；没有改原界或容差。

真实历史 JVP 的173/5985解析回放通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及句柄关闭。历史响应没有移接到当前点。

资源达标后的独立 E503 单例已完成。见[0号方向真实结果与十一列响应](../e503_same_point_direction00_20261020/result_summary_zh.md)。

证据：[历史真实回放](CPU_real_analytic_replay_v1.json)、[索引符号及同一数值标准独立读回](independent_direction00_preflight_readback_v1.json)、[CPU资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep)
    notice=(f'> **2026-10-20 E503零号方向真实同点JVP与当前十一列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '旧协议显式绑定同一E383数值标准，归一化+1/朝向+1；13原始数组逐字节不变，173/5985及全部原保护复核、资源闭。'
        f'当前列[6,21,9,20,1,13,2,10,4,22,0]，旧十一侧证明新列响应{projection:.9g}、十一行秩{rank}，旧证明仍覆盖十一列={still}。'
        '整体可行性未判，真实163/173不变，无新梯度/参数点/求解/训练。下一仅CPU联合分析。'
        '见[0号方向实测与三项原保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E503零号方向真实同点JVP与当前十一列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-503 |' not in raw and raw.count(b'| E-501 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-503 | E470同点/已有0号方向真实JVP与当前十一列 | 归一化+1/朝向+1、原始/切向量及全部原界 | 实测{actual["owner_seconds"]:.3f}秒、资源闭；十一行秩{rank}，旧证明仍覆盖十一列={still} | [0号方向与十一列响应](../'+NS+'/result_summary_zh.md) | 163/173不变，旧证明新列响应非全系统可行或有限步安全 | 已完成，无新点/梯度/求解/训练；下一CPU联合分析十一列 |',
        f'| E-502 | 0号方向CPU准备及旧协议数值计划接线 | 显式绑定同一E383标准，三处目录/响应索引0，历史真实回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒、资源闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | 旧协议缺字段，原界和容差未改；回放非当前导数 | 已完成，E503已实测 |']
    path.write_bytes(raw.replace(b'| E-501 |',(nl.join(rows)+nl).encode('utf8')+b'| E-501 |',1))
    print('Published E502/E503 real current eleventh column')


if __name__=='__main__':main()
