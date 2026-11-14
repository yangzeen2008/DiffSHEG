# -*- coding: utf-8 -*-
"""Publish real existing22 same-point JVP and ten measured current columns."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e500_same_point_direction22_20261020';PREP='logs/e499_existing_direction22_preparation_20261020'


def main():
    read=lambda p:json.loads((ROOT/p).read_bytes())
    result=read(NS+'/ten_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_ten_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json');cpu=read(NS+'/CPU_review_v1.json')
    replay=read(PREP+'/CPU_real_analytic_replay_v1.json');token=read(NS+'/run_consumed_v1.json')
    inventory=read(token['resource_inventory_binding']['path'])
    assert not actual['errors'] and inventory['ready'] and audit['raw_normalization_sign']==-1 and audit['existing_orientation']==1
    projection=audit['current_direction22_weighted_slack_slope'];rank=result['selected_ten_row_rank']
    still=result['old_certificate_still_proves_ten_column_infeasibility']
    meaning=('第22方向对旧十侧证明的精确加权响应非零，原九列证明不再同时消去全部十列。'
             if not still else '旧十侧证明仍同时消去全部十列，其原保护冲突在新增列后仍成立。')
    report=f'''# E500：第22组合方向真实同点验证完成，当前已实测十列

已有第22组合梯度方向在同一 E470 参数点上的真实 JVP、全部原保护 CPU 复核及独立读回完成。当前实测方向为 **[6,21,9,20,1,13,2,10,4,22]**。

{meaning}选定十行的精确秩为 **{rank}**。尚未检查全部十列与所有原保护的联合可行性，真实质量仍为 **163/173**；本次没有修正参数点或训练更新。

## 负归一化与已有朝向分别核对

该方向来自已保存的 `negative_admitted23_term_composite_gradient` 材料，不是本轮重新回传生成的梯度。原材料的归一化规则是 **Float64(-raw/normalizer)**，原始符号 **−1**；沿这一既有方向采集 JVP 的朝向是 **+1**。两种符号分别核验，没有把它改成原始梯度的正方向。

原始参数图 SHA、552个命名参数及归一化摘要完整核验。固定 E470 参数点的23个构造系数均保持原值，没有选择新系数、步长或 OR 见证。

E499先回放历史真实 JVP，173指标及5985物理量的解析回放通过，耗时{replay['seconds']:.3f}秒，原CPU准备进程已退出；历史响应仅用于预检，没有作为当前导数移接。

## 当前真实采集及完整原界

- 启动前设备及空闲显存：`{inventory['nvidia_stdout'].strip()}`，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，满足原10240 MiB显存及16 GiB主存门槛。
- 13个当前原始数组与 E470 逐字节相同，9个切向量、3处历史递推及唯一60帧拼接通过；每网络800次场求值。
- 当前173指标及5985物理量响应、11970精确保护侧、7组 OR / 13680备选完成主复核及独立读回；原九列逐项保留，剩余13个旧方向仍不是当前响应。
- 模型状态、临时点、BN/RNG及原对象状态恢复核验通过，原始模型没有参数更新。当前参数 VJP 伴随一致性仍未验证，也没有完整23列当前矩阵。

## 对上轮五项已通过保护冲突的影响

E498的十侧证明包含五项失败条件与五项已通过保护：40–50帧嘴部能量上限、50–60帧左臂能量上限、嘴部整段能量上限、右指整段能量下限和左臂接缝姿态误差上限。

保留原证明乘子，本次第22方向的加权原侧余量导数为 **{projection:.15g}**，原九列精确响应仍全部为0。选定十行精确秩 **{rank}**，独立行分母消除及整数 Bareiss 行列式读回一致。旧证明是否仍覆盖十列：**{still}**。

以下是沿已有第22方向正朝向的原生误差导数；数值为局部一阶响应，负值表示该误差一阶下降，正值表示上升，并非有限参数步的质量变化：

| 当前已通过保护 | 当前原生指标值 | 原上限 | 第22方向原生误差导数 |
|---|---:|---:|---:|
'''
    labels={66:'40–50帧嘴部幅度',88:'50–60帧左臂幅度',98:'嘴部整段幅度',111:'右指整段动作幅度（含下界）',266:'左臂接缝姿态MSE'}
    for row in audit['passed_native_lineages']:
        report+='| {} | {:.17g} | {:.17g} | {:.15g} |\n'.format(labels[row['original_side_index']],
            row['current_native_value'],row['original_native_cap'],row['direction22_native_error_derivative'])
    report+=f'''
五项目前仍通过，原上限均保留。独立程序核验十列中四项幅度保护的有符号能量链式关系，以及直接 MSE 保护的原生导数恒等关系，并保留眼部唯一活动坐标的符号关系。没有因旧证明的新列响应而声称全部原界已可行。

## 资源与下一步

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒，GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒，实际执行器总计{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB；原GPU及CPU进程、Job及物理句柄已独立核验关闭。

真实质量保持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧和既有增益、退化均保留。本轮没有新增梯度方向、参数点、数值求解器调用或训练，没有更改默认推理、推广检查点或读取 sealed holdout。

下一阶段仅用 CPU 检查十列模型与全部原条件的联合可行性。旧证明失效或选定行满秩，只说明这一特定证明不能继续排除新增空间，不代表全系统可行或真实非线性有限步安全。

证据：[真实结果](actual_outcome_v1.json)、[原始点及全部当前导数独立读回](independent_actual_current_point_response_readback_v1.json)、[当前十列矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_v1.json)、[旧十侧证明的新列响应](original_ten_side_certificate_direction22_extension_v1.json)、[独立整数行列式及五项原生来源](independent_ten_column_extension_readback_v1.json)、[下一CPU范围](next_CPU_ten_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep=f'''# E499：已有第22组合方向CPU准备完成

适配器、实际执行器与当前响应复核模块已固定，三处材料目录索引和三处历史响应索引均独立读回为22。原始归一化符号−1、沿已有方向朝向+1分别核对，完整命名归一化摘要绑定原材料。

历史真实JVP的173/5985解析回放通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及句柄关闭，未把历史切向量移接到当前点。

资源达标后的独立E500单例已完成。见[第22方向真实结果与十列响应](../e500_same_point_direction22_20261020/result_summary_zh.md)。

证据：[历史真实回放](CPU_real_analytic_replay_v1.json)、[符号及索引独立读回](independent_direction22_preflight_readback_v1.json)、[CPU资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep)
    notice=(f'> **2026-10-20 E500第22组合方向真实同点JVP与当前十列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '原归一化−1/既有朝向+1分别绑定；13原始数组逐字节不变，173/5985及全部原保护复核、资源闭。'
        f'当前列[6,21,9,20,1,13,2,10,4,22]，旧十侧证明新列响应{projection:.9g}、十行秩{rank}，旧证明仍覆盖十列={still}。'
        '整体十列原界可行性未判，真实163/173不变；无新梯度/参数点/求解/训练。下一仅CPU联合分析。'
        '见[第22方向实测与五项原保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E500第22组合方向真实同点JVP与当前十列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-500 |' not in raw and raw.count(b'| E-498 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-500 | E470同点/已有第22负组合方向真实JVP与当前十列 | 原归一化−1/既有朝向+1、原始/切向量及全部原界 | 实测{actual["owner_seconds"]:.3f}秒、资源闭；十行秩{rank}，旧证明仍覆盖十列={still} | [第22方向与十列响应](../'+NS+'/result_summary_zh.md) | 163/173不变，旧证明新列响应非全系统可行或有限步安全 | 已完成，无新点/梯度/求解/训练；下一CPU联合分析十列 |',
        f'| E-499 | 第22负组合方向CPU准备 | 原归一化−1/朝向+1，三处目录及三处响应索引22、历史真实回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒、资源闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | 历史回放不是当前导数 | 已完成，E500已实测 |']
    path.write_bytes(raw.replace(b'| E-498 |',(nl.join(rows)+nl).encode('utf8')+b'| E-498 |',1))
    print('Published completed E499/E500 real current tenth column')


if __name__=='__main__':main()
