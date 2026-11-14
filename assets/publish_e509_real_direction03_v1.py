# -*- coding: utf-8 -*-
"""Publish actual existing3 JVP and thirteen independently reviewed current columns."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
NS='logs/e509_same_point_direction03_20261020'
PREP='logs/e508_existing_direction03_preparation_20261020'


def main():
    read=lambda path:json.loads((ROOT/path).read_bytes())
    result=read(NS+'/thirteen_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_thirteen_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json')
    gpu=read(NS+'/GPU_worker_result_v1.json');cpu=read(NS+'/CPU_review_v1.json')
    replay=read(PREP+'/CPU_real_analytic_replay_v1.json')
    inventory=read(read(NS+'/run_consumed_v1.json')['resource_inventory_binding']['path'])
    assert not actual['errors'] and inventory['ready'] and audit['raw_normalization_sign']==audit['existing_orientation']==1
    assert audit['original_six_selected_passed_guards_still_passed']==[14,29,72,98,111,156]
    projection=audit['current_direction03_weighted_slack_slope'];rank=result['selected_thirteen_row_rank']
    still=result['old_certificate_still_proves_thirteen_column_infeasibility']
    meaning=('新增第3方向的加权原侧余量导数非零，E507的十三侧证明不再消去全部十三列。'
             if not still else 'E507的十三侧证明仍消去全部十三列，其原保护冲突在新增方向后仍成立。')
    report=f'''# E509：嘴部接缝重建方向真实测量完成，当前十三列

既有第3方向（嘴部接缝面部重建梯度）在同一 E470 参数点上的真实 JVP、全部原界 CPU 复核和独立读回完成。当前实测方向为 **[6,21,9,20,1,13,2,10,4,22,0,16,3]**。

{meaning}选定十三行的精确秩为 **{rank}**。这只检验旧证明能否延伸，尚未判断全部十三列与所有原条件是否联合可行。实际质量仍为 **163/173**，没有新参数点或训练更新。

## 采集与同点核验

复用原有嘴部接缝面部重建梯度：`component_mse/face_reconstruction/seam/mouth_jaw`。原始归一化规则 `Float64(raw/normalizer)`、符号+1、已有方向朝向+1、归一化常数0.21668186070791912分别绑定。三处目录索引和三处历史响应索引独立读回为3，原始参数图完整 SHA、命名参数与归一化摘要核验通过。未增加参数回传或改变 E470 的23个构造系数。

E508 CPU准备先使用历史真实 JVP 重放173指标及5985物理量，耗时{replay['seconds']:.3f}秒，最大导数误差{replay['maximum_native_derivative_error']:.12g}，满足未改动的原数值规则；历史响应只用于预检。

- 实际启动时空闲显存：`{inventory['nvidia_stdout'].strip()}`，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB；达到原10240 MiB显存、16 GiB主存门槛。
- 13个原始输出数组与固定 E470 逐字节一致；9个切向量、3处历史切向递推、唯一60帧拼接及每网络800次场求值通过独立核验。
- 173项原生指标、5985物理量、11970精确保护侧、7组 OR / 13680备选完成主复核与独立读回；此前十二列每个数值保留。
- 原模型源状态和临时参数未改变，源状态恢复核验通过；没有生成修正参数点或新的梯度方向。当前参数 VJP 伴随一致性仍未测量。

## 对十三侧冲突增加了什么信息

E507证明包含七项失败条件和六项当前通过保护，其中包括嘴部内部重建精度。此次测量第3方向不是修正点，而是补齐这一既有方向在当前点上的真实导数。

保持原十三个证明乘子，加权基准余量保持负值、前十二列的加权导数精确全为0。第3方向的加权余量导数为 **{projection:.15g}**，选定十三行精确秩 **{rank}**；独立整数 Bareiss 行列式与主程序秩结论一致。旧证明是否仍覆盖全部十三列：**{still}**。

下表是沿原第3方向正朝向的原生误差导数。负值表示该误差局部一阶下降，正值表示上升，均不代表已经发生的有限步质量变化：

| 原生指标 | 当前状态 | 当前值 | 原上限 | 第3方向误差导数 |
|---|---|---:|---:|---:|
'''
    selected=audit['selected_mouth_seam_reconstruction_native']
    report+='| 嘴部接缝面部重建MSE（方向来源） | {} | {:.17g} | {:.17g} | {:.15g} |\n'.format(
        '通过' if selected['current_passed'] else '失败',selected['current_native_value'],selected['original_native_cap'],selected['direction03_native_error_derivative'])
    labels={14:'右指0–10帧幅度误差',29:'右臂10–20帧幅度误差（含能量下界）',72:'左臂40–50帧幅度误差',
        98:'嘴部整段幅度误差',111:'右指整段幅度误差（含能量下界）',156:'嘴部内部面部重建MSE'}
    for row in audit['passed_native_lineages']:
        report+='| {} | 通过 | {:.17g} | {:.17g} | {:.15g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['direction03_native_error_derivative'])
    report+=f'''
六项原保护在同一参数点仍通过，上限未改。五项幅度的有符号能量链式关系、嘴部内部重建 MSE 以及方向来源的接缝重建 MSE 恒等关系，均检查全部十三列；眼部唯一活动坐标的原生符号关系同样通过。没有用单项目标导数或旧证明新列响应选择步长、修正系数或新 OR 见证。

## 资源与下一阶段

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒，GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒，执行器总计{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB。准备、GPU及CPU原进程、Job与物理句柄均已核验关闭。本次只执行一次，没有自动重试。

真实质量保持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益、退化完整保留。本轮无新增参数点、梯度方向、求解器调用或训练，未改变默认推理、推广检查点、读取 sealed holdout 或编辑论文正文。

下一步仅用 CPU 联合分析全部十三个实测方向与原保护条件。旧证明失效或所选十三行满秩不代表整体可行，也不代表真实非线性有限步安全。剩余10个旧锚点方向仍非当前响应，没有完整23列当前矩阵。

证据：[实际执行](actual_outcome_v1.json)、[原始点与响应独立读回](independent_actual_current_point_response_readback_v1.json)、[十三列当前矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_00_16_03_v1.json)、[旧十三侧证明延伸](original_thirteen_side_certificate_direction03_extension_v1.json)、[独立整数行列式与六项来源](independent_thirteen_column_extension_readback_v1.json)、[下一CPU分析范围](next_CPU_thirteen_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep=f'''# E508：第3方向CPU准备完成

既有嘴部接缝面部重建方向的索引3、归一化+1、朝向+1及原始输入绑定独立核验通过；历史173/5985真实输出解析重放{replay['seconds']:.3f}秒，峰值主存{replay['peak_RSS_bytes']/(1<<20):.2f} MiB。原CPU进程、Job和句柄已关闭。历史导数未填入当前矩阵，原界和数值容差未改。

本轮随后资源达标，独立 E509 单例已完成，见[第3方向实测和十三列响应](../e509_same_point_direction03_20261020/result_summary_zh.md)。

证据：[真实历史重放](CPU_real_analytic_replay_v1.json)、[索引与符号独立核验](independent_direction03_preflight_readback_v1.json)、[CPU清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep)
    notice=(f'> **2026-10-20 E509第3方向真实同点JVP与当前十三列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '原归一化+1/朝向+1、13原始数组逐字节不变，全部173/5985及原保护复核通过，资源闭。'
        f'第3方向为嘴部接缝重建梯度，旧十三侧证明加权新列响应{projection:.9g}、十三行秩{rank}，旧证明仍覆盖十三列={still}。'
        '六项原保护含嘴部内部重建仍通过；整体可行性未判，真实163/173不变，无新点/梯度/求解/训练。下一仅CPU十三列联合分析。'
        '见[第3方向实测与原保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E509第3方向真实同点JVP与当前十三列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes()
    assert b'| E-509 |' not in raw and b'| E-508 |' not in raw and raw.count(b'| E-507 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-509 | E470同点/既有第3方向真实JVP | 嘴部接缝重建方向、13原始数组、全部原界及六项原生来源 | 实测{actual["owner_seconds"]:.3f}秒，十三行秩{rank}，旧证明仍覆盖十三列={still}，资源闭 | [实测与十三列](../'+NS+'/result_summary_zh.md) | 163/173不变，旧证明延伸非完整可行性或有限步安全 | 无新点/梯度/求解/训练；下一CPU十三列联合分析 |',
        f'| E-508 | 第3方向CPU准备 | 索引3、原归一化+1/朝向+1、历史真实输出重放 | 173/5985通过，{replay["seconds"]:.3f}秒，资源闭 | [准备及重放](../'+PREP+'/result_summary_zh.md) | 历史响应非当前导数 | E509已实测 |']
    path.write_bytes(raw.replace(b'| E-507 |',(nl.join(rows)+nl).encode('utf8')+b'| E-507 |',1))
    print('Published E508 preparation and E509 real existing3 JVP with thirteen current columns')


if __name__=='__main__':main()
