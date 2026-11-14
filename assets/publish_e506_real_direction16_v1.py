# -*- coding: utf-8 -*-
"""Publish existing16 real JVP, twelve current columns and old-proof extension."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e506_same_point_direction16_20261020';PREP='logs/e505_existing_direction16_preparation_20261020'


def main():
    read=lambda p:json.loads((ROOT/p).read_bytes())
    result=read(NS+'/twelve_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_twelve_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json');cpu=read(NS+'/CPU_review_v1.json')
    replay=read(PREP+'/CPU_real_analytic_replay_v1.json');token=read(NS+'/run_consumed_v1.json')
    inventory=read(token['resource_inventory_binding']['path'])
    assert not actual['errors'] and inventory['ready'] and audit['raw_normalization_sign']==audit['existing_orientation']==1
    projection=audit['current_direction16_weighted_slack_slope'];rank=result['selected_twelve_row_rank']
    still=result['old_certificate_still_proves_twelve_column_infeasibility']
    meaning=('新增第16方向对旧十二侧证明的精确加权响应非零，原十一列证明不再同时消去全部十二列。'
             if not still else '旧十二侧证明仍同时消去全部十二列，其原保护冲突在新增方向后仍成立。')
    report=f'''# E506：第16方向真实同点验证完成，当前已实测十二列

第16既有方向（左手指内部加速度梯度）在同一 E470 参数点上的真实 JVP、全部原界 CPU 复核与独立读回完成。当前实测方向为 **[6,21,9,20,1,13,2,10,4,22,0,16]**。

{meaning}选定十二行的精确秩为 **{rank}**。尚未检查全部十二列与所有原保护的联合可行性，真实质量仍为 **163/173**；没有新参数点或训练更新。

## 方向准备和完整采集

原始归一化规则为 `Float64(raw/normalizer)`，原始符号+1与已有方向正朝向+1分别绑定。三处目录索引及三处历史响应索引独立核验为16，原始参数图 SHA、552个命名参数及归一化摘要完整核验。复用已有梯度，没有新参数回传，也没有改变 E470 的23个构造系数。

E505先对历史真实 JVP 回放173指标及5985物理量，{replay['seconds']:.3f}秒通过，原CPU准备进程已退出。历史响应只用于预检，没有移接到当前矩阵。

- 启动前设备及空闲显存：`{inventory['nvidia_stdout'].strip()}`，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，原10240 MiB显存及16 GiB主存门槛达标。
- 13个当前原始数组与 E470 逐字节相同；9个切向量、3处历史递推和唯一60帧拼接通过；每网络800次场求值。
- 当前173指标及5985物理量响应、11970精确保护侧、7组 OR / 13680备选完成主复核及独立读回；前十一列逐项保留。剩余11个旧方向仍不是当前响应，没有完整23列当前矩阵。
- 原模型及临时参数点、源状态恢复核验通过，没有参数更新。当前参数 VJP 伴随一致性仍未验证。

## 对上轮保护冲突补了什么信息

E504的十二侧证明包含七项失败条件和五项已通过保护：右指0–10帧能量上限、左臂50–60帧能量上限、嘴部整段能量上限、右指整段能量下限，以及左臂接缝姿态误差上限。

保留原证明乘子，本次第16方向的加权原侧余量导数为 **{projection:.15g}**，前十一列精确响应仍全部为0。选定十二行精确秩为 **{rank}**，独立行分母消除与整数 Bareiss 行列式读回一致。旧证明是否仍覆盖十二列：**{still}**。

以下为沿已有第16方向正朝向的原生误差导数，负值表示局部一阶误差下降，正值表示上升，不是实际有限步质量变化：

| 原生指标 | 当前状态 | 当前值 | 原上限 | 第16方向误差导数 |
|---|---|---:|---:|---:|
'''
    selected=audit['selected_left_finger_interior_acceleration_native']
    report+='| 左指内部加速度MSE | {} | {:.17g} | {:.17g} | {:.15g} |\n'.format(
        '通过' if selected['current_passed'] else '失败',selected['current_native_value'],selected['original_native_cap'],selected['direction16_native_error_derivative'])
    labels={14:'右指0–10帧幅度误差',88:'左臂50–60帧幅度误差',98:'嘴部整段幅度误差',111:'右指整段幅度误差（含能量下界）',266:'左臂接缝姿态MSE'}
    for row in audit['passed_native_lineages']:
        report+='| {} | 通过 | {:.17g} | {:.17g} | {:.15g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['direction16_native_error_derivative'])
    report+=f'''
五项原保护目前仍通过，原上限未改。独立程序核对十二列的所选加速度 MSE 原生恒等关系、四项幅度保护的有符号能量链式关系、直接姿态 MSE 的原生导数，以及眼部唯一活动坐标的符号关系。没有根据旧证明新列响应或单项目标导数选择修正系数、步长或新 OR 见证。

## 资源与下一步

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒，GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒，实际执行器总计{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB，原GPU及CPU进程、Job和物理句柄已独立核验关闭。

真实质量保持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化保留。本轮没有新增梯度、参数点、数值求解器调用或训练，没有修改默认推理、推广检查点或读取 sealed holdout。

下一阶段仅用 CPU 检查十二列模型能否同时满足全部原条件。旧证明失效或选定行满秩不代表全系统可行，也不代表真实非线性有限步安全。

证据：[实际结果](actual_outcome_v1.json)、[当前原始点与全部导数独立读回](independent_actual_current_point_response_readback_v1.json)、[十二列当前矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_00_16_v1.json)、[旧十二侧证明的新列响应](original_twelve_side_certificate_direction16_extension_v1.json)、[独立整数行列式与原生来源](independent_twelve_column_extension_readback_v1.json)、[下一CPU范围](next_CPU_twelve_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep=f'''# E505：第16方向CPU准备完成

原始归一化+1与沿已有方向朝向+1分别绑定，三处目录索引、三处历史响应索引均独立读回为16。原历史协议已包含现行数值计划角色，无需更改原界或容差。

真实历史JVP的173/5985解析回放通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job和句柄关闭，未移接历史导数。

资源达标后的独立 E506 单例已完成。见[第16方向真实结果与十二列响应](../e506_same_point_direction16_20261020/result_summary_zh.md)。

证据：[历史真实回放](CPU_real_analytic_replay_v1.json)、[索引符号独立读回](independent_direction16_preflight_readback_v1.json)、[CPU资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep)
    notice=(f'> **2026-10-20 E506第16方向真实同点JVP与当前十二列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '归一化+1/朝向+1分别绑定，13原始数组逐字节不变，173/5985及全部原保护复核、资源闭。'
        f'当前列[6,21,9,20,1,13,2,10,4,22,0,16]，旧十二侧证明新列响应{projection:.9g}、十二行秩{rank}，旧证明仍覆盖十二列={still}。'
        '整体可行性未判，真实163/173不变，无新梯度/参数点/求解/训练。下一仅CPU联合分析。'
        '见[第16方向实测与五项原保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E506第16方向真实同点JVP与当前十二列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-506 |' not in raw and raw.count(b'| E-504 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-506 | E470同点/已有第16方向真实JVP与当前十二列 | 原归一化+1/朝向+1、原始/切向量及全部原界 | 实测{actual["owner_seconds"]:.3f}秒、资源闭；十二行秩{rank}，旧证明仍覆盖十二列={still} | [第16方向与十二列响应](../'+NS+'/result_summary_zh.md) | 163/173不变，旧证明新列响应非完整可行性或有限步安全 | 已完成，无新点/梯度/求解/训练；下一CPU联合分析十二列 |',
        f'| E-505 | 第16方向CPU准备 | 原符号+1/朝向+1，三处目录/响应索引16，历史真实回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒、资源闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | 回放非当前导数，原界和容差未改 | 已完成，E506已实测 |']
    path.write_bytes(raw.replace(b'| E-504 |',(nl.join(rows)+nl).encode('utf8')+b'| E-504 |',1))
    print('Published E505/E506 actual current twelfth column')


if __name__=='__main__':main()
