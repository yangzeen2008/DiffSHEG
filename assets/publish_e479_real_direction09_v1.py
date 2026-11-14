# -*- coding: utf-8 -*-
"""Publish only completed, independently read back E479 measurements."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e479_same_point_direction09_20261020'


def read(name):return json.loads((ROOT/NS/name).read_bytes())


def main():
    outcome=read('actual_outcome_v1.json');admitted=read('independent_actual_current_point_response_readback_v1.json')
    comparison=read('three_current_columns_comparison_result_v1.json')
    extension=read('old_two_column_certificate_direction09_extension_v1.json')
    gpu=read('GPU_worker_result_v1.json');cpu=read('CPU_review_v1.json')
    assert not outcome['errors'] and admitted['current_direction_admitted'] and not admitted['actual_point_passed']
    seconds=outcome['owner_seconds'];projection=extension['current_direction09_weighted_slack_slope']
    old_projection=extension['old_anchor_direction09_weighted_slack_slope'];rank3=comparison['selected_three_rows_rank3']
    inventory=json.loads((ROOT/read('run_consumed_v1.json')['resource_inventory_binding']['path']).read_bytes())
    free=inventory['nvidia_stdout'].strip().split(',')[-1].strip()
    interpretation=('第9列使这三行在三列模型中达到秩3，原两列证书不再同时消去新增列。'
                    if rank3 else '新增列未使选定三行达到秩3；请保留原证书的适用边界。')
    report=f'''# E479：已有第9方向的真实同点 JVP 与当前指标复核

本次资源重新检查达标后直接执行：启动快照空闲显存{free} MiB、可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB。一次真实 JVP 和 CPU 复核完成，总耗时 **{seconds:.3f}秒**，原 GPU/CPU 进程、Job 和物理句柄已确认关闭。

## 实际获得了什么

- 固定使用同一 E470 参数构造和已有第9方向，未改变原23个系数。第9方向是左手指内部 jerk 的既有方向，原始归一化及方向朝向均为+1；完整原始文件、命名及归一化摘要通过。
- 13个实际原始数组与 E470 逐字节一致；9个切向量、3处生成历史递推和唯一60帧拼接通过。joint/audio/expression/gesture各800次场求值，未重复求起点。
- 完成当前173项指标导数、5985项物理量导数、11970条原始物理侧及13680个 OR 备选的 CPU 复核与独立读回。原数值标准保留，参数 VJP 伴随一致性未测。
- 现在真正来自当前点的列为 **[6,21,9]**；其余20列仍属于旧锚点，不混成当前23列。

## 与前两方向相比的新信息

原证书针对嘴部能量下限、右指内部姿态上限和左指内部 jerk 上限三侧。对相同的精确非负证明乘子，三列加权余量导数现在为：

`[0, 0, {projection:.15g}]`

同一证明乘子的当前基准加权余量仍为 `{extension['weighted_base_slack_float']:.15g}`。{interpretation}

第9方向旧锚点对应加权导数为 `{old_projection:.15g}`，当前实测为 `{projection:.15g}`；旧投影只用于选方向，当前结论来自本次 JVP。精确 Fraction 计算检查了行列式与加权新列响应之间的恒等式。

| 当前失败保护侧 | 第6方向余量导数 | 第21方向余量导数 | 第9方向余量导数 |
|---|---:|---:|---:|
'''
    labels={19:'嘴部能量下限',262:'右指内部姿态上限',228:'左指内部jerk上限'}
    for row in extension['rows']:
        ds=row['plus_slack_by_existing_indices_06_21_09']
        report+=f"| {labels[row['original_side_index']]} | {ds[0]:.12g} | {ds[1]:.12g} | {ds[2]:.12g} |\n"
    report+=f'''
余量导数为正仅表示沿相应已有方向的正朝向，一阶余量增加；这张表没有选择修正系数或步长。选定三行的秩也不能证明所有11970侧及7组 OR 同时可行，更不能证明有限参数步有效。

## 耗时、资源与结论边界

- 实际 JVP及其末尾核验：{gpu['actual_JVP_seconds']:.3f}秒；GPU worker全程：{gpu['GPU_worker_seconds']:.3f}秒；CPU复核：{cpu['CPU_seconds']:.3f}秒。
- CUDA峰值分配：{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB。来源模型状态、原参数对象、缓冲、选项及随机状态恢复，临时点保持不变。
- 真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11条物理侧失败保留。没有新的质量提升结论。
- 本次无修正参数点、梯度新方向、参数回传、优化器求解或更新、训练、默认推理或 checkpoint 晋级；未读取 sealed holdout。

下一步可用这三列的真实当前响应，在 CPU 上分析全部原保护条件与局部步长限制，再决定是否值得构造新的候选点。本次没有自动启动该后续阶段。

证据：[实际执行](actual_outcome_v1.json)、[独立读回](independent_actual_current_point_response_readback_v1.json)、[三列当前矩阵](admitted_same_E470_current_columns06_21_09_v1.json)、[全部173项增益及退化方向](all173_current_columns06_21_09_v1.json)、[全部11失败侧](all11_failed_sides_current_columns06_21_09_v1.json)、[原证书新列响应](old_two_column_certificate_direction09_extension_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=(f'> **2026-10-20 E479第9方向真实同点JVP及当前三列复核完成**：资源达标后实测{seconds:.3f}秒，原13数组逐字节不变，173/5985及全部原始保护核验、资源闭。'
        f'当前列[6,21,9]，原三侧证书的新列加权响应{projection:.9g}。{interpretation}'
        '尚未检查所有原界的联合可行性；真实163/173不变，无新点/求解/训练。见[真实第9方向与三列响应]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E479第9方向真实同点JVP及当前三列复核完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();text=raw.decode('utf8')
    rows=text.splitlines(keepends=True);found=0
    for i,row in enumerate(rows):
        if row.startswith('| E-478 |'):
            rows[i]=row.replace('已完成，E479因空闲显存未达原门槛尚未启动', '已完成；重新检查资源达标后，E479独立实测已完成')
        if row.startswith('| E-479 |'):
            nl='\r\n' if row.endswith('\r\n') else '\n'
            rows[i]=(f'| E-479 | 同一E470点/已有第9方向真实JVP与当前三列比较 | 原方向符号、13原始/9切向量、173/5985及全部原界 | 实测{seconds:.3f}秒、资源闭；三列证书响应{projection:.9g}，三行秩3={rank3} | [实际第9方向与三列证据](../'+NS+'/result_summary_zh.md) | 真实163/173不变；三行秩不代表全部原界可行或有限步安全 | 已完成，无新点/求解/训练；下一可CPU分析当前三列 |'+nl)
            found+=1
    assert found==1;path.write_bytes(''.join(rows).encode('utf8'))
    print('Published completed E479 real JVP and three-column readback')


if __name__=='__main__':main()
